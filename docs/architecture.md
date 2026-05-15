# Architecture

## Layers

The platform separates four concerns that production moderation systems usually
conflate. Keeping them apart is what makes the system auditable and the
contributions in each phase clearly attributable.

### 1. Detection — does this contain hate speech?

Lives in `src/classifiers/`. Every classifier implements the abstract
`Classifier.classify(text) -> ClassificationResult` interface. This is the
single seam that lets us swap GPT-4o-mini for an ensemble (Phase 2), evaluate
many classifiers against the same dataset (Phase 1), or add a Claude classifier
later without touching anything else.

Current implementations:
- `GPTClassifier` — OpenAI chat completion, prompt v3, JSON mode

Coming in Phase 2:
- `GPT4oClassifier` — second opinion only invoked under disagreement
- `HFClassifier` — local `cardiffnlp/twitter-roberta-base-hate-latest`
- `KeywordClassifier` — transparent rule-based baseline
- `EnsembleClassifier` — composes the above with confidence calibration

### 2. Pre-processing — make the text fair to evaluate

Lives in `src/preprocessing/` (Phase 2). Two modules:
- `adversarial.py` — Unicode normalization, leetspeak decoding, emoji-to-text,
  homoglyph detection. Run *before* classification.
- `context.py` — pulls the last N messages from the same conversation thread
  to disambiguate sarcasm and reclaimed language.

### 3. Decision — what action does this warrant?

Lives in `src/policy/` (Phase 4). The policy engine maps
`(category, severity, confidence, user_history) -> Action`. Configurable per
deployment, never hard-coded. This is the layer that makes the system actually
deployable in different communities with different norms.

### 4. Action and learning

Lives in `src/storage/` and `apps/discord_bot.py` (Phase 4). Actions
(warn / mute / delete / escalate) execute and write an event to Firestore.
Moderator overrides write back as labeled examples that feed the active
learning loop.

## Why this shape?

Most LLM-based moderators are monoliths: one prompt, one model, one decision.
That's fine for a demo, but it has three problems any reviewer will spot:

1. **You can't tell where the system is wrong.** Was the detection wrong, or
   was the policy too aggressive? In a monolith, you can't separate them.
2. **You can't iterate independently.** Improving the prompt drags every
   downstream behavior with it.
3. **You can't audit.** A trust & safety team needs to answer "why did the
   bot mute this user?" with a chain of (detection → decision → action), not
   a vibes-based "the LLM said so."

This shape mirrors how Discord, Reddit, Bluesky, and Roblox actually structure
moderation — detection is one team, policy is another, action is another. The
project is a proof of concept that it can be done at small scale by one student
team.

## What is *not* here on purpose

- **Multi-modal (image / video).** Out of scope. Discord images would be the
  natural next step but are >2x the project work.
- **Multilingual.** English only. The Berkeley dataset is English, the prompt
  is English, the eval is English. A bilingual or multilingual extension is
  good future work.
- **Real-time streaming for the dashboard.** Firestore handles this for free.
  No need for our own websocket layer.
