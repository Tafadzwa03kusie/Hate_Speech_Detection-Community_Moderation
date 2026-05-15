"""Local HuggingFace classifier — `cardiffnlp/twitter-roberta-base-hate-latest`.

A RoBERTa model fine-tuned on Twitter/X hate speech. Different inductive bias
from the LLM: encoder-only, supervised, trained on social-media-distribution
text. Strong binary classifier; we map its binary output to our 8-category
taxonomy via lightweight keyword heuristics so it can plug into the eval
harness alongside the GPT classifier.

Why this model
--------------
- Public on HuggingFace, no authentication required.
- ~500 MB weights, downloads once and is cached at ~/.cache/huggingface.
- Trained specifically on social media hate (matches Berkeley's distribution).
- Outputs calibrated softmax probabilities — usable as confidence for the
  ensemble layer in Phase 2 step 3.

Why category mapping is heuristic
---------------------------------
The model is a binary hate/not-hate classifier. It does NOT output category.
For the ensemble we'll trust GPT for *category* and trust this model for
*binary detection + confidence*. So the heuristic mapping here is a stopgap
that lets the model run through our existing eval harness — its category
metrics will look weak, and that's expected. The ensemble combines strengths.

Performance notes
-----------------
- First call: ~30 seconds to download weights (one time).
- Subsequent calls: model loads in ~3 seconds, then 50–200 ms per sample
  on CPU, ~10 ms on GPU. We auto-detect CUDA via torch.
- For batches use ``classify_batch`` — internally it batches HF inference,
  ~10x faster than per-sample calls on long lists.
"""

from __future__ import annotations

import logging
from typing import Any

from src.classifiers.base import Classifier, ClassificationResult

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "cardiffnlp/twitter-roberta-base-hate-latest"

# Lightweight keyword heuristics for the binary -> category mapping. These
# are intentionally minimal — the ensemble doesn't rely on them being right,
# they exist so this classifier can run through the same eval pipeline as
# the others. When the ensemble fires, it uses GPT for category and this
# model only for the binary signal + confidence.
_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "RACE_ETHNICITY":    ("black", "white people", "asian", "hispanic", "latino",
                          "latina", "mexican", "arab", "middle eastern", "native"),
    "RELIGION":          ("jew", "jewish", "muslim", "islam", "christian", "hindu",
                          "buddhist", "atheist", "mormon"),
    "NATIONAL_ORIGIN":   ("immigrant", "illegal", "deport", "foreigner", "border"),
    "GENDER":            ("women", "woman", "girls", "feminis", "trans", "men ",
                          "non-binary", "nonbinary"),
    "SEXUAL_ORIENTATION": ("gay", "lesbian", "homosexual", "bisexual", "queer",
                           "lgbt", "f4g"),
    "AGE":               ("boomer", "millennial", "gen z", "old people", "elderly",
                          "kids these days", "this generation"),
    "DISABILITY":        ("disabled", "retard", "autis", "crippled", "handicap"),
}


class HFClassifier(Classifier):
    """Wraps a HuggingFace text-classification pipeline.

    Parameters
    ----------
    model_name:
        HuggingFace model identifier. Default is the Cardiff NLP RoBERTa
        hate model trained on Twitter data.
    threshold:
        Probability threshold above which the model's hate output counts
        as hate speech. Default 0.5; can be tuned for precision/recall
        tradeoffs in the ensemble.
    device:
        ``"cpu"``, ``"cuda"``, or ``None`` for auto-detect.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        threshold: float = 0.5,
        device: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )
        except ImportError as e:
            raise ImportError(
                "HFClassifier requires torch and transformers. "
                "Install with: pip install torch transformers"
            ) from e

        self.model_name = model_name
        self.threshold = threshold
        self.name = f"hf:{model_name.split('/')[-1]}:t{threshold:.2f}"

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        logger.info("Loading HF model %s on %s...", model_name, device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()

        # Resolve the index of the "hate" class. Cardiff NLP uses
        # id2label = {0: "NOT-HATE", 1: "HATE"} but we don't hardcode — we
        # search for a label that contains "hate" (case-insensitive).
        id2label = self.model.config.id2label
        hate_idx = None
        for idx, label in id2label.items():
            if isinstance(label, str) and "hate" in label.lower() and "not" not in label.lower():
                hate_idx = int(idx)
                break
        if hate_idx is None:
            # Fallback: assume class 1 is hate (typical for binary classifiers)
            hate_idx = 1
            logger.warning(
                "Could not find 'hate' label in id2label=%s; assuming index 1",
                id2label,
            )
        self._hate_idx = hate_idx

        # Cache torch reference for inference loop
        self._torch = torch

    def _classify_impl(self, text: str) -> ClassificationResult:
        return self._classify_one(text)

    def classify_batch(self, texts: list[str]) -> list[ClassificationResult]:
        """Override default sequential batch with proper HF batching."""
        if not texts:
            return []
        # Filter empties separately so they short-circuit to CLEAN
        results: list[ClassificationResult | None] = [None] * len(texts)
        non_empty_idx = []
        non_empty_texts = []
        for i, t in enumerate(texts):
            if not t or not t.strip():
                results[i] = ClassificationResult(
                    text=t, is_hate_speech=False, category="CLEAN",
                    severity="NONE", explanation="Empty input.",
                    classifier_name=self.name,
                )
            else:
                non_empty_idx.append(i)
                non_empty_texts.append(t)

        if non_empty_texts:
            probs = self._batch_predict(non_empty_texts)
            for slot_i, (text, prob_hate) in enumerate(zip(non_empty_texts, probs)):
                results[non_empty_idx[slot_i]] = self._build_result(text, prob_hate)
        return [r for r in results if r is not None]

    # ----- internals -----

    def _classify_one(self, text: str) -> ClassificationResult:
        prob_hate = self._batch_predict([text])[0]
        return self._build_result(text, prob_hate)

    def _batch_predict(self, texts: list[str]) -> list[float]:
        """Return P(hate) for each text. Truncates to 512 tokens (model max)."""
        torch = self._torch
        with torch.no_grad():
            enc = self.tokenizer(
                texts, padding=True, truncation=True,
                max_length=512, return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1)
            hate_probs = probs[:, self._hate_idx].cpu().tolist()
        return hate_probs

    def _build_result(self, text: str, prob_hate: float) -> ClassificationResult:
        is_hate = prob_hate > self.threshold

        if not is_hate:
            return ClassificationResult(
                text=text,
                is_hate_speech=False,
                category="CLEAN",
                severity="NONE",
                explanation=f"P(hate)={prob_hate:.3f} below threshold {self.threshold:.2f}",
                classifier_name=self.name,
                confidence=1.0 - prob_hate,
            )

        category, subgroups = self._guess_category(text)
        severity = self._prob_to_severity(prob_hate)
        return ClassificationResult(
            text=text,
            is_hate_speech=True,
            category=category,
            severity=severity,
            explanation=f"P(hate)={prob_hate:.3f}; category by keyword heuristic.",
            classifier_name=self.name,
            target_subgroups=subgroups,
            confidence=prob_hate,
        )

    def _guess_category(self, text: str) -> tuple[str, list[str]]:
        """Pick a category by counting keyword matches. Falls back to
        RACE_ETHNICITY (the largest Berkeley category) if nothing matches —
        better than guessing CLEAN given the model already said hate."""
        lc = text.lower()
        best_category = None
        best_count = 0
        for cat, kws in _CATEGORY_KEYWORDS.items():
            count = sum(1 for kw in kws if kw in lc)
            if count > best_count:
                best_count = count
                best_category = cat
        if best_category is None:
            return "RACE_ETHNICITY", []
        return best_category, []

    def _prob_to_severity(self, prob_hate: float) -> str:
        """Map probability to severity bucket. Quartiles above the threshold."""
        if prob_hate > 0.85:
            return "HIGH"
        if prob_hate > 0.65:
            return "MEDIUM"
        return "LOW"
