"""OpenAI GPT-based hate speech classifier.

v4 schema: parses ``target_subgroups`` field from model output, with case
normalization and lenient handling (unknown subgroups are dropped rather
than rejected, so a single weird model output doesn't poison the run).
"""

from __future__ import annotations

import json
import logging
import os

from openai import OpenAI, OpenAIError

from src.classifiers.base import Classifier, ClassificationResult
from src.prompts import ACTIVE_PROMPT, ACTIVE_PROMPT_VERSION, VALID_SUBGROUPS

logger = logging.getLogger(__name__)


class GPTClassifier(Classifier):
    """OpenAI chat-completion-based classifier.

    Parameters
    ----------
    model:
        OpenAI model name. Default from ``DEFAULT_OPENAI_MODEL`` env var
        (falling back to ``gpt-4o-mini``).
    system_prompt:
        Override the active prompt for ablations. Defaults to ACTIVE_PROMPT.
    prompt_version:
        Tag stored on every result for traceability.
    client:
        Inject a pre-built ``OpenAI`` client (for testing). If None, one is
        constructed from ``OPENAI_API_KEY``.
    """

    def __init__(
        self,
        model: str | None = None,
        system_prompt: str | None = None,
        prompt_version: str | None = None,
        client: OpenAI | None = None,
        preprocessor: "object | None" = None,
    ) -> None:
        self.model = model or os.getenv("DEFAULT_OPENAI_MODEL", "gpt-4o-mini")
        self.system_prompt = system_prompt or ACTIVE_PROMPT
        self.prompt_version = prompt_version or ACTIVE_PROMPT_VERSION
        self.preprocessor = preprocessor
        # Name reflects whether a preprocessor is wrapped — keeps eval cache
        # entries cleanly separate between preprocessed and raw runs.
        suffix = "+pp" if preprocessor is not None else ""
        self.name = f"gpt:{self.model}:{self.prompt_version}{suffix}"

        if client is None:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY not found. Copy .env.example to .env and set it."
                )
            client = OpenAI(api_key=api_key)
        self.client = client

    def _classify_impl(self, text: str) -> ClassificationResult:
        # Preprocess if a preprocessor is wired in. We classify the *normalized*
        # text but report the *original* in the result, so downstream consumers
        # (Discord bot, dashboard) see what the user wrote, not what we
        # decoded it as.
        text_for_model = (
            self.preprocessor(text) if self.preprocessor is not None else text
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": f"Classify this text:\n\n{text_for_model}"},
                ],
            )
            raw = response.choices[0].message.content or ""
        except OpenAIError as e:
            logger.exception("OpenAI API error during classification")
            return self._error_result(text, f"API error: {type(e).__name__}: {e}")

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as e:
            logger.warning("Model returned non-JSON output: %r", raw[:200])
            return self._error_result(
                text, f"Model output was not valid JSON: {e}"
            )

        return self._payload_to_result(text, payload)

    def _payload_to_result(self, text: str, payload: dict) -> ClassificationResult:
        try:
            category = str(payload["category"]).upper()
            severity = str(payload["severity"]).upper()

            # Normalize and filter subgroups: case-insensitive match against
            # the canonical vocabulary, drop unknowns rather than rejecting
            # the whole result.
            raw_subgroups = payload.get("target_subgroups", []) or []
            if not isinstance(raw_subgroups, list):
                raw_subgroups = []
            canonical_lookup = {s.lower(): s for s in VALID_SUBGROUPS}
            subgroups: list[str] = []
            dropped: list[str] = []
            for s in raw_subgroups:
                canonical = canonical_lookup.get(str(s).lower())
                if canonical is not None:
                    subgroups.append(canonical)
                else:
                    dropped.append(str(s))
            if dropped:
                logger.debug(
                    "Dropped non-canonical subgroups from model output: %s", dropped
                )

            # CLEAN consistency: model occasionally produces inconsistent payloads
            # for CLEAN — trust the category, force the rest into alignment.
            # This is the single most common malformed-output mode (~4% of v4 runs).
            if category == "CLEAN":
                subgroups = []
                severity = "NONE"
                is_hate = False
            else:
                is_hate = bool(payload["is_hate_speech"])

            return ClassificationResult(
                text=text,
                is_hate_speech=is_hate,
                category=category,
                severity=severity,
                explanation=str(payload.get("explanation", "")),
                classifier_name=self.name,
                prompt_version=self.prompt_version,
                target_subgroups=subgroups,
                raw_response=payload,
            )
        except (KeyError, ValueError) as e:
            logger.warning(
                "Model payload missing/invalid field: %s -- %r", e, payload
            )
            return self._error_result(
                text,
                f"Model output had invalid schema: {e}",
                raw=payload,
            )

    def _error_result(
        self, text: str, explanation: str, raw: dict | None = None
    ) -> ClassificationResult:
        """Conservative fallback: errors return CLEAN with [CLASSIFIER_ERROR]
        marker. Eval treats these separately and excludes from accuracy."""
        return ClassificationResult(
            text=text,
            is_hate_speech=False,
            category="CLEAN",
            severity="NONE",
            explanation=f"[CLASSIFIER_ERROR] {explanation}",
            classifier_name=self.name,
            prompt_version=self.prompt_version,
            target_subgroups=[],
            raw_response=raw,
        )
