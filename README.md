# Hate Speech Detection & Moderation Platform

Johns Hopkins University — Gen AI Capstone — 2026

An audit-ready, continuously-learning content moderation platform with adversarial
robustness and fairness guarantees, deployed live on Discord as the proof-of-concept connector.

## Project status

This repository tracks five phases of work. Each phase is independently demonstrable.

| Phase | Goal | Status |
|-------|------|--------|
| 0 | Repair and harden the foundation | in progress |
| 1 | Real evaluation methodology | not started |
| 2 | Adversarial robustness, context, ensemble | not started |
| 3 | Bias and fairness audit | not started |
| 4 | Live deployment + active learning | not started |

## Structure

```
hate-speech-platform/
├── src/
│   ├── classifiers/      # Pluggable classifier interface + implementations
│   ├── preprocessing/    # Adversarial de-obfuscation, context extraction
│   ├── policy/           # Severity to action mapping
│   ├── storage/          # Firestore client (Phase 4)
│   └── prompts.py        # Versioned system prompts
├── apps/
│   ├── gradio_app.py     # Web UI (existing, refactored)
│   └── discord_bot.py    # Live Discord bot (Phase 4)
├── eval/
│   ├── harness.py        # Evaluation framework (Phase 1)
│   ├── metrics.py        # Per-class F1, calibration, etc
│   ├── bias_audit.py     # Fairness test suite (Phase 3)
│   └── datasets/         # Berkeley dataset, custom test sets
├── tests/                # Unit tests
├── docs/                 # Architecture, methodology, eval reports
└── scripts/              # CLI utilities
```

## Quickstart (Windows)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set up your environment file
copy .env.example .env
# Then edit .env and paste your OpenAI key

# 4. Run the smoke test to verify everything works
pytest tests/ -v

# 5. Launch the Gradio UI
python apps/gradio_app.py
```

## Architecture

The platform separates four concerns that production moderation systems usually
conflate:

1. **Detection** — does this text contain hate speech, what kind, how severe.
   Multiple classifiers vote; an ensemble layer reconciles them.
2. **Decision** — given detection output, what action should be taken.
   Configurable policy engine, not hard-coded.
3. **Action** — execute the decision (warn user, mute, delete) with an appeal path.
4. **Learning** — moderator overrides flow back to improve detection over time.

This separation is what every Trust & Safety team at scale actually does. Building
it this way — rather than as one monolithic classifier — is the architectural
contribution of the project.

## Why this is more than a class project

- Reproducible eval methodology (1000+ samples, per-class metrics, calibration)
- Adversarial robustness layer (de-obfuscation, perturbation testing)
- Built-in fairness audit across AAVE, queer in-group speech, religious discussion
- Active learning loop where moderator overrides improve the system
- Clean control-plane architecture that maps to real Trust & Safety practice

## License

MIT
