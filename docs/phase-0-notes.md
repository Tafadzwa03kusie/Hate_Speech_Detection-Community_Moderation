# Phase 0 — What got done and what didn't

## Done

- Repo restructured into `src/`, `apps/`, `eval/`, `tests/`, `docs/`
- Abstract `Classifier` interface introduced (`src/classifiers/base.py`)
- `ClassificationResult` dataclass with cross-field validation
- `GPTClassifier` implementing the interface, with:
  - dotenv-based key management (no more `api_key.txt` fallback)
  - JSON mode enforced via `response_format`
  - defensive parsing (malformed JSON → conservative CLEAN result with marker)
  - logged exceptions instead of crashes
  - case-insensitive category/severity normalization
- Versioned prompt module (`src/prompts.py`) — every result records the prompt
  version that produced it
- 17 unit tests, all passing, covering result validation, error paths,
  empty-input short-circuit, and parsing edge cases
- Refactored Gradio app (`apps/gradio_app.py`):
  - clear-session button is wired correctly inside Blocks (was broken)
  - error results render as their own visual state (was crashing)
  - Gradio 6.x API (CSS via launch, no `show_copy_button`)
- pinned requirements with all phases' deps included

## Not done — and intentionally so

- `_error_result` returns CLEAN. This is debatable. The argument for: a
  moderation API hiccup should not get an innocent user banned. The argument
  against: in adversarial settings, an attacker who can trigger errors can
  bypass moderation. We should reconsider this in Phase 4 once we have the
  policy engine — at that point, errors should probably mean "escalate to
  human", not "auto-clear".
- Async batch processing — Phase 1 will replace the `time.sleep(0.3)` loop
  with `asyncio.gather` over the AsyncOpenAI client.
- Caching — same-text-same-classifier should hit a cache, not the API. Phase 1.
- Logging configuration — the module loggers are wired but there's no
  `dictConfig` setting them up. Phase 1.

## What to look at first when you read this code

1. `src/classifiers/base.py` — the seam everything else hangs off.
2. `src/classifiers/gpt_classifier.py` — concrete implementation.
3. `tests/test_gpt_classifier.py` — read this before changing the classifier.
   The error-path tests are the ones that catch real production bugs.
4. `apps/gradio_app.py` — the UI is mostly cosmetic; the only interesting
   piece is how it consumes `Classifier` (one line) and how it renders error
   results.
