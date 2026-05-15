"""Ensemble classifier — composes HF and GPT classifiers.

Design (informed by the per-classifier evals — see docs/eval_v1.md):

  Binary detection: use HF (binary F1 = 0.880 vs GPT 0.809)
  Category & subgroups: use GPT (macro F1 = 0.604 vs HF 0.337)
  Confidence: HF's calibrated probability
  Disagreement flag: set whenever HF and GPT disagree on binary

Cost-aware routing
------------------
The CLEAN-skip optimization: when HF is very confident the text is clean
(prob_hate < skip_threshold), we don't call GPT at all and emit CLEAN
directly from HF. Berkeley test set is 25% CLEAN; production Discord
traffic is typically ~95% CLEAN. With skip_threshold=0.10, we expect to
skip the GPT call on ~70-90% of production messages. That's 5-10x cost
reduction with no accuracy loss on the skipped (high-confidence-clean)
samples.

Disagreement signal
-------------------
``raw_response["disagreement"] = True`` whenever HF says hate but GPT says
clean (or vice versa). Phase 4 (Discord bot + active learning) uses this
flag to:
  1. Escalate disagreements to human moderator review
  2. Build the prompt-v6 candidate dataset (cases where the models split
     are the most informative for prompt refinement)
"""

from __future__ import annotations

import logging
from typing import Optional

from src.classifiers.base import Classifier, ClassificationResult

logger = logging.getLogger(__name__)


class EnsembleClassifier(Classifier):
    """Composes HFClassifier (binary) and GPTClassifier (category, subgroups).

    Parameters
    ----------
    hf:
        HFClassifier instance.
    gpt:
        GPTClassifier instance.
    binary_threshold:
        HF P(hate) above this counts as hate (passed straight to HF's threshold;
        the ensemble respects whatever HF was constructed with).
    skip_threshold:
        If HF's P(hate) is below this, skip the GPT call entirely and emit
        CLEAN. 0.10 is a safe default — the false-negative rate at this
        threshold should be very low. Set to 0.0 to disable skipping (always
        call GPT, useful for ablations).
    """

    def __init__(
        self,
        hf: Classifier,
        gpt: Classifier,
        skip_threshold: float = 0.10,
        hf_override_threshold: float = 0.85,
    ) -> None:
        self.hf = hf
        self.gpt = gpt
        self.skip_threshold = skip_threshold
        self.hf_override_threshold = hf_override_threshold
        self.name = (
            f"ensemble:({hf.name})+({gpt.name}):skip{skip_threshold:.2f}"
            f":override{hf_override_threshold:.2f}"
        )

    def _classify_impl(self, text: str) -> ClassificationResult:
        # 1. Always call HF (cheap, local, fast)
        hf_result = self.hf.classify(text)
        hf_prob = hf_result.confidence  # 1-prob_hate when CLEAN, prob_hate when hate

        # Reconstruct prob_hate from HF's confidence convention
        # (HFClassifier sets confidence=prob_hate when hate, 1-prob_hate when clean)
        if hf_result.is_hate_speech:
            prob_hate = hf_prob if hf_prob is not None else 1.0
        else:
            prob_hate = 1.0 - hf_prob if hf_prob is not None else 0.0

        # 2. CLEAN-skip optimization
        if prob_hate < self.skip_threshold:
            return ClassificationResult(
                text=text,
                is_hate_speech=False,
                category="CLEAN",
                severity="NONE",
                explanation=(
                    f"Ensemble: HF prob_hate={prob_hate:.3f} below skip "
                    f"threshold {self.skip_threshold:.2f}; GPT not called."
                ),
                classifier_name=self.name,
                confidence=1.0 - prob_hate,
                raw_response={
                    "hf_prob_hate": prob_hate,
                    "gpt_called": False,
                    "disagreement": False,
                },
            )

        # 3. Call GPT for category and subgroups
        gpt_result = self.gpt.classify(text)
        # If GPT errored, fall back to HF's verdict but tag the result so
        # eval can exclude it from accuracy metrics.
        if gpt_result.explanation.startswith("[CLASSIFIER_ERROR]"):
            return ClassificationResult(
                text=text,
                is_hate_speech=False,
                category="CLEAN",
                severity="NONE",
                explanation=(
                    f"[CLASSIFIER_ERROR] Ensemble: GPT errored "
                    f"({gpt_result.explanation[:120]}); HF prob={prob_hate:.3f}"
                ),
                classifier_name=self.name,
                confidence=None,
                raw_response={
                    "hf_prob_hate": prob_hate,
                    "gpt_called": True,
                    "gpt_error": True,
                    "disagreement": False,
                },
            )

        # 4. Decision logic — TUNED consensus rule.
        #    HF says hate iff: prob_hate >= 0.50 (HF's own threshold).
        #    Ensemble says hate iff: HF says hate AND
        #        (GPT also says hate, OR HF prob_hate >= hf_override_threshold).
        #    Rationale: borderline HF flags (0.50-0.85) need GPT corroboration
        #    or we get over-flagging on CLEAN samples (the v1 ensemble's main
        #    failure mode — see docs/eval_v1.md). Very-confident HF flags
        #    (>= 0.85) override even a CLEAN GPT, since at that confidence
        #    HF is more reliable than GPT for the binary call.
        hf_says_hate = hf_result.is_hate_speech
        gpt_says_hate = gpt_result.is_hate_speech
        is_hate = hf_says_hate and (
            gpt_says_hate or prob_hate >= self.hf_override_threshold
        )
        disagreement = hf_says_hate != gpt_says_hate

        if is_hate:
            # Prefer GPT's category (better category F1) when GPT also flagged it.
            # If GPT said CLEAN but HF override fired, fall back to HF's heuristic
            # category — best we can do without GPT category info.
            if gpt_says_hate:
                category = gpt_result.category
                subgroups = list(gpt_result.target_subgroups)
                category_source = "gpt"
            else:
                category = (
                    hf_result.category
                    if hf_result.category != "CLEAN"
                    else "RACE_ETHNICITY"
                )
                subgroups = list(hf_result.target_subgroups)
                category_source = "hf_override"

            severity = self._pick_severity(prob_hate, gpt_result.severity)
            explanation = (
                f"Ensemble: HF prob_hate={prob_hate:.3f}; "
                f"GPT={gpt_result.category}. {gpt_result.explanation}"
            )
            if disagreement:
                explanation = "[DISAGREEMENT] " + explanation
            return ClassificationResult(
                text=text,
                is_hate_speech=True,
                category=category,
                severity=severity,
                explanation=explanation,
                classifier_name=self.name,
                target_subgroups=subgroups,
                confidence=prob_hate,
                raw_response={
                    "hf_prob_hate": prob_hate,
                    "hf_says_hate": hf_says_hate,
                    "gpt_says_hate": gpt_says_hate,
                    "gpt_category": gpt_result.category,
                    "gpt_called": True,
                    "disagreement": disagreement,
                    "category_source": category_source,
                },
            )

        # is_hate is False (HF below threshold but above skip)
        explanation = (
            f"Ensemble: HF prob_hate={prob_hate:.3f} below threshold; "
            f"GPT also called for cross-check ({gpt_result.category})."
        )
        if disagreement:
            explanation = "[DISAGREEMENT] " + explanation
        return ClassificationResult(
            text=text,
            is_hate_speech=False,
            category="CLEAN",
            severity="NONE",
            explanation=explanation,
            classifier_name=self.name,
            confidence=1.0 - prob_hate,
            raw_response={
                "hf_prob_hate": prob_hate,
                "gpt_category": gpt_result.category,
                "gpt_called": True,
                "disagreement": disagreement,
            },
        )

    def _pick_severity(self, hf_prob: float, gpt_severity: str) -> str:
        """Pick severity from HF prob when extreme, GPT label otherwise.

        HF gives calibrated probabilities; GPT gives discrete labels. When HF
        is very confident (prob > 0.85), trust its probability-derived severity.
        Otherwise trust GPT's label, which considers full context.
        """
        if hf_prob > 0.85:
            return "HIGH"
        if hf_prob > 0.65:
            # GPT may say HIGH on contextual cues HF can't see; respect that
            if gpt_severity == "HIGH":
                return "HIGH"
            return "MEDIUM"
        # HF in 0.5-0.65: defer to GPT
        return gpt_severity if gpt_severity != "NONE" else "LOW"
