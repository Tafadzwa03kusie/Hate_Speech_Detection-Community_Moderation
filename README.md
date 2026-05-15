# Hate Speech Detection & Moderation Platform


This project explores how AI-assisted moderation systems can detect hate speech in online communities while still keeping humans involved in moderation decisions.

The platform combines:
- Discord integration
- GPT-based moderation
- Hugging Face classifiers
- adversarial text preprocessing
- a live moderation dashboard
- and a cloud database for moderation logs

The goal was not just to classify toxic text, but to build a moderation workflow that is more practical, explainable, and careful about fairness and false positives.

---

# Project Overview

The system monitors Discord messages in real time and sends them through a two-stage moderation pipeline.

A lightweight Hugging Face classifier first checks whether a message appears clearly safe. If the message looks suspicious, ambiguous, or context-dependent, it is passed to GPT for deeper analysis.

The system can:
- detect hate speech
- classify moderation categories
- estimate severity levels
- log moderation decisions
- support moderator review through a live dashboard

The project also includes adversarial preprocessing to handle manipulated text such as:
- leetspeak
- invisible Unicode characters
- styled Unicode text
- obfuscated hate speech

---

# Why I Built This

Most moderation systems focus heavily on detection accuracy, but contextual language makes moderation much harder than simple keyword matching.

For example:
- news reporting,
- reclaimed identity language,
- advocacy posts,
- or minority-community speech

can easily be misclassified by poorly designed systems.

This project focuses on building a moderation system that attempts to reduce those kinds of false positives while still remaining useful for real-time moderation.

---

# System Architecture

The platform separates moderation into smaller components so each part can be tested and improved independently.

## Main Components

1. **Discord Bot**
   - Reads Discord messages in real time
   - Sends messages to the moderation pipeline

2. **Preprocessing Layer**
   - Normalizes manipulated or obfuscated text
   - Handles Unicode tricks and leetspeak

3. **HF Classifier**
   - Lightweight local classifier
   - Filters clearly safe messages quickly

4. **GPT Classifier**
   - Handles nuanced or ambiguous cases
   - Performs deeper contextual reasoning

5. **Supabase Database**
   - Stores moderation decisions
   - Powers dashboard updates

6. **Gradio Dashboard**
   - Displays live moderation activity
   - Allows moderator review and overrides

---

# Project Structure

```text
hate-speech-platform/
├── src/
│   ├── classifiers/
│   ├── preprocessing/
│   ├── policy/
│   ├── storage/
│   └── prompts.py
├── bot/
├── eval/
├── tests/
├── docs/
├── scripts/
└── app.py
```

---

# Features

- Real-time Discord moderation
- Two-stage AI classification pipeline
- GPT + Hugging Face ensemble approach
- Adversarial text normalization
- Human-in-the-loop moderation workflow
- Automated evaluation framework
- Fairness and edge-case testing
- Live moderation dashboard
- Supabase moderation logging

---

# Evaluation

The project includes an evaluation pipeline for testing:
- accuracy
- precision
- recall
- F1 score
- subgroup fairness
- adversarial robustness

The evaluation process also included difficult edge cases such as:
- reclaimed language
- minority-community speech
- religious discussion
- satire
- news reporting

---

# Quickstart (Windows)

## 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

## 2. Install dependencies

```powershell
pip install -r requirements.txt
```

## 3. Configure environment variables

```powershell
copy .env.example .env
```

Then add your API keys and configuration values to the `.env` file.

---

## 4. Run tests

```powershell
pytest tests/ -v
```

---

## 5. Launch the moderation dashboard

```powershell
python app.py
```

---

## 6. Start the Discord bot

```powershell
python -m bot.main
```

---

# Current Limitations

The project still has several limitations:

- English-only moderation
- Some sarcastic or highly contextual messages remain difficult
- The system currently runs locally rather than fully cloud deployed
- GPT API usage can become expensive at scale
- Fairness challenges still exist for certain forms of in-group speech

These limitations are documented intentionally because moderation systems are still an open research problem.

---

# Future Improvements

Possible future improvements include:
- multilingual moderation
- cloud deployment
- conversation-level context memory
- image moderation
- larger fairness evaluation datasets
- better handling of sarcasm and coded language

---

# License

MIT