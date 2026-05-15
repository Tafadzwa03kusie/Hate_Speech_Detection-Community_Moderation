"""Phase 4 Gradio dashboard.

Four tabs:
    1. Classify        - single-message classification using production ensemble
    2. Live Moderation - real-time view of bot decisions + moderator override
    3. Disagreements   - active-learning queue (HF vs GPT disagreements)
    4. Methodology     - project documentation reflecting Phase 1-3 results

Run with::

    python app.py

Note: this file lives at the project root because Hugging Face Spaces is
configured (in README.md front-matter) to run ``app_file: app.py``.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("gradio_app")


# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------

_classifier = None
_store = None


def get_classifier():
    """Lazy-construct the production ensemble classifier."""
    global _classifier
    if _classifier is None:
        logger.info("Loading production ensemble classifier (HF + GPT v4)...")
        from src.classifiers.ensemble_classifier import EnsembleClassifier
        from src.classifiers.gpt_classifier import GPTClassifier
        from src.classifiers.hf_classifier import HFClassifier
        from src.preprocessing.adversarial import AdversarialPreprocessor
        from src import prompts as P

        preprocessor = AdversarialPreprocessor()
        gpt = GPTClassifier(
            system_prompt=P.PROMPT_V4,
            prompt_version="v4",
            preprocessor=preprocessor,
        )
        hf = HFClassifier()
        _classifier = EnsembleClassifier(hf=hf, gpt=gpt)
        logger.info("Classifier ready: %s", _classifier.name)
    return _classifier


def get_store():
    """Lazy-construct the Supabase store. Returns None if env vars missing."""
    global _store
    if _store is not None:
        return _store
    try:
        from src.storage.supabase_client import SupabaseStore
        _store = SupabaseStore()
        return _store
    except Exception as e:
        logger.warning("Supabase store unavailable: %s", e)
        return None


# ---------------------------------------------------------------------------
# Per-session analytics state for the Classify tab
# ---------------------------------------------------------------------------

session_results: list[dict] = []


CATEGORY_COLORS = {
    "CLEAN": "#2ecc71",
    "RACE_ETHNICITY": "#e74c3c",
    "RELIGION": "#9b59b6",
    "NATIONAL_ORIGIN": "#f39c12",
    "GENDER": "#e91e63",
    "SEXUAL_ORIENTATION": "#3498db",
    "AGE": "#95a5a6",
    "DISABILITY": "#1abc9c",
}
SEVERITY_COLORS = {
    "NONE": "#2ecc71", "LOW": "#f1c40f",
    "MEDIUM": "#e67e22", "HIGH": "#e74c3c",
}

VALID_CATEGORIES = [
    "CLEAN", "RACE_ETHNICITY", "RELIGION", "NATIONAL_ORIGIN",
    "GENDER", "SEXUAL_ORIENTATION", "AGE", "DISABILITY",
]
VALID_SEVERITIES = ["NONE", "LOW", "MEDIUM", "HIGH"]


# =============================================================================
# Tab 1: Classify
# =============================================================================

def classify_and_track(text: str):
    """Run the classifier on a single message, append to session, render."""
    text = (text or "").strip()
    if not text:
        return "⚠️ Enter some text to classify.", build_session_dashboard()

    try:
        result = get_classifier().classify(text)
    except Exception as e:
        logger.exception("Classifier failed")
        return f"❌ Classifier error: {e}", build_session_dashboard()

    session_results.append({
        "text": text,
        "is_hate_speech": result.is_hate_speech,
        "category": result.category,
        "severity": result.severity,
        "explanation": result.explanation,
        "confidence": result.confidence,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })

    confidence_line = (
        f"**Confidence:** {result.confidence:.3f}"
        if result.confidence is not None else "**Confidence:** —"
    )

    if result.is_hate_speech:
        verdict = (
            f'<div class="verdict-card verdict-hate">\n\n'
            f'### 🚨 HATE SPEECH DETECTED\n\n'
            f'**Category:** `{result.category}`  &nbsp;·&nbsp;  '
            f'**Severity:** `{result.severity}`  &nbsp;·&nbsp;  '
            f'{confidence_line}\n\n'
        )
    else:
        verdict = (
            f'<div class="verdict-card verdict-clean">\n\n'
            f'### ✅ CLEAN\n\n'
            f'**Category:** `CLEAN`  &nbsp;·&nbsp;  '
            f'**Severity:** `NONE`  &nbsp;·&nbsp;  '
            f'{confidence_line}\n\n'
        )

    verdict += f"---\n\n**Analysis:** {result.explanation}\n\n"

    if result.target_subgroups:
        verdict += (
            f"**Target subgroups:** {', '.join(result.target_subgroups)}\n\n"
        )

    verdict += "</div>"

    return verdict, build_session_dashboard()


def build_session_dashboard():
    """Two-panel session analytics: category mix + severity distribution."""
    if not session_results:
        fig = go.Figure()
        fig.add_annotation(
            text="No classifications in this session yet.",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=14, color="#888"),
        )
        fig.update_layout(height=350,
                          margin=dict(t=20, b=20, l=20, r=20))
        return fig

    df = pd.DataFrame(session_results)
    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "pie"}, {"type": "bar"}]],
        subplot_titles=("Category mix", "Severity distribution"),
    )

    cat_counts = df["category"].value_counts()
    fig.add_trace(go.Pie(
        labels=cat_counts.index.tolist(),
        values=cat_counts.values.tolist(),
        hole=0.45,
        marker=dict(colors=[CATEGORY_COLORS.get(c, "#888")
                            for c in cat_counts.index]),
        showlegend=True,
    ), row=1, col=1)

    sev_order = ["NONE", "LOW", "MEDIUM", "HIGH"]
    sev_counts = df["severity"].value_counts().reindex(
        sev_order, fill_value=0,
    )
    fig.add_trace(go.Bar(
        x=sev_counts.index.tolist(),
        y=sev_counts.values.tolist(),
        marker=dict(color=[SEVERITY_COLORS[s] for s in sev_counts.index]),
        text=sev_counts.values.tolist(),
        textposition="outside",
        showlegend=False,
    ), row=1, col=2)

    fig.update_layout(height=350, margin=dict(t=50, b=20, l=20, r=20))
    return fig


# =============================================================================
# Tab 2 & 3 helpers: Supabase reads
# =============================================================================

def fetch_recent_decisions(limit: int = 50, only_hate: bool = False,
                           only_disagreements: bool = False):
    store = get_store()
    if store is None:
        return pd.DataFrame(), "⚠️ Supabase not configured (check `.env`)."

    try:
        if only_disagreements:
            rows = store.recent_disagreements(limit=limit)
        else:
            rows = store.recent_decisions(limit=limit)
    except Exception as e:
        return pd.DataFrame(), f"❌ Read failed: {e}"

    if only_hate:
        rows = [r for r in rows if r.get("is_hate_speech")]

    if not rows:
        empty = pd.DataFrame(columns=[
            "id", "time", "user", "text", "verdict",
            "category", "severity", "disagreed",
        ])
        return empty, "(no rows yet — start the bot and post a message)"

    display = []
    for r in rows:
        ts = r["created_at"][:19].replace("T", " ")
        display.append({
            "id": r["id"],
            "time": ts,
            "user": r["discord_username"],
            "text": r["message_text"],
            "verdict": "HATE" if r["is_hate_speech"] else "CLEAN",
            "category": r["category"],
            "severity": r["severity"],
            "disagreed": "🤖" if r.get("gpt_disagreed") else "",
        })
    return pd.DataFrame(display), f"({len(display)} rows shown)"


def fetch_live_stats():
    """Plotly figure with KPIs for the auto-refresh stats panel."""
    store = get_store()
    if store is None:
        return _placeholder_fig("Supabase not configured")

    try:
        rows = store.recent_decisions(limit=200)
    except Exception as e:
        return _placeholder_fig(f"Read failed: {e}", color="#e74c3c")

    if not rows:
        return _placeholder_fig(
            "No bot decisions logged yet — start the bot and post a message",
        )

    total = len(rows)
    hate_count = sum(1 for r in rows if r["is_hate_speech"])
    disagree_count = sum(1 for r in rows if r.get("gpt_disagreed"))
    hate_pct = round(100 * hate_count / total) if total else 0

    fig = make_subplots(
        rows=1, cols=4, specs=[[{"type": "indicator"}] * 4],
    )
    fig.add_trace(go.Indicator(
        mode="number", value=total,
        title={"text": "Decisions logged"},
    ), row=1, col=1)
    fig.add_trace(go.Indicator(
        mode="number", value=hate_count,
        title={"text": "Hate flagged"},
        number={"font": {"color": "#e74c3c"}},
    ), row=1, col=2)
    fig.add_trace(go.Indicator(
        mode="gauge+number", value=hate_pct,
        title={"text": "Hate rate %"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#e74c3c"}},
    ), row=1, col=3)
    fig.add_trace(go.Indicator(
        mode="number", value=disagree_count,
        title={"text": "Disagreements"},
        number={"font": {"color": "#f39c12"}},
    ), row=1, col=4)
    fig.update_layout(height=200, margin=dict(t=30, b=10, l=10, r=10))
    return fig


def _placeholder_fig(message: str, color: str = "#888") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message, xref="paper", yref="paper", x=0.5, y=0.5,
        showarrow=False, font=dict(size=14, color=color),
    )
    fig.update_layout(height=200, margin=dict(t=10, b=10, l=10, r=10))
    return fig


def apply_override(decision_id, override_action, corrected_category,
                   corrected_severity, moderator_name, moderator_notes):
    store = get_store()
    if store is None:
        return "⚠️ Supabase not configured."

    if not moderator_name or not moderator_name.strip():
        return "⚠️ Moderator name is required."

    try:
        decision_id = int(decision_id)
    except (TypeError, ValueError):
        return "⚠️ Decision ID must be a number (copy from the table above)."

    if override_action not in {"mark_correct", "mark_wrong", "recategorize"}:
        return f"⚠️ Invalid override action: {override_action}"

    corrected_is_hate = None
    if override_action == "recategorize":
        if not corrected_category:
            return "⚠️ Recategorize requires a corrected category."
        if not corrected_severity:
            return "⚠️ Recategorize requires a corrected severity."
        corrected_is_hate = corrected_category != "CLEAN"

    try:
        row = store.add_override(
            decision_id=decision_id,
            moderator_name=moderator_name.strip(),
            override_action=override_action,
            corrected_is_hate_speech=corrected_is_hate,
            corrected_category=(
                corrected_category if override_action == "recategorize"
                else None
            ),
            corrected_severity=(
                corrected_severity if override_action == "recategorize"
                else None
            ),
            moderator_notes=(
                moderator_notes.strip() if moderator_notes else None
            ),
        )
    except Exception as e:
        logger.exception("Override insert failed")
        return f"❌ Override failed: {e}"

    return (
        f"✅ Override #{row['id']} saved at {row['created_at'][:19]}.\n\n"
        f"Decision {decision_id} → {override_action}"
        + (f" → {corrected_category}/{corrected_severity}"
           if override_action == "recategorize" else "")
    )


# =============================================================================
# Methodology text
# =============================================================================

METHODOLOGY_MARKDOWN = """
# 🔬 Methodology

This system is the deliverable of a graduate capstone project on
hate-speech detection and community moderation. It is documented in
detail in `docs/eval_v1.md` (Phases 1–4).

---

## 🏗️ Architecture

The production classifier is an **ensemble of two models** with a
calibrated skip-routing layer:

1. **HF stage.** A local RoBERTa model
   (`cardiffnlp/twitter-roberta-base-hate-latest`, ~500 MB) does fast
   binary hate-or-clean detection.
2. **Skip routing.** When the HF model's `prob_hate < 0.10` the ensemble
   emits `CLEAN` immediately and never invokes GPT. On Berkeley test
   traffic this skips ~20% of inputs; on production Discord traffic
   the skip rate is much higher, giving a ~5x cost reduction over
   GPT-alone.
3. **GPT stage.** Inputs that don't skip route to GPT-4o-mini with a
   v4 prompt (8-category multi-label classification, severity
   estimation, structured-JSON output).
4. **Adversarial preprocessor.** Unicode normalization, leetspeak
   undo, zero-width-space removal — applied before classification.

---

## 📊 Phase 1 — single-classifier evaluation

Evaluated `gpt-4o-mini` with prompts v4 and v5 on a 1,000-sample
stratified slice of the UC Berkeley *Measuring Hate Speech* dataset.
v4 was selected; v5 was rejected as a documented overfitting failure.

| Configuration | Binary acc. | Binary F1 | Macro F1 | Subgroup F1 |
|---|---:|---:|---:|---:|
| GPT-4o-mini v4 | 0.743 | 0.834 | **0.621** | **0.553** |
| GPT-4o-mini v5 | 0.704 | 0.804 | 0.581 | 0.532 |

---

## 🛡️ Phase 2 — adversarial preprocessor and ensemble

Tested classifier robustness to obfuscated inputs. The preprocessor
recovered 9.8 pp F1 against the attack at zero cost. The HF + GPT
ensemble achieved the strongest binary F1 (0.877) at ~5x lower cost
than GPT-alone via the skip-routing layer.

---

## ⚖️ Phase 3 — fairness audit

Built a 220-sample fairness audit covering AAVE, queer in-group
reclamation, religious self-discussion, news quotation, counter-speech,
satire, profane non-protected aggression, and a true-hate positive
control. Held-out validation sets used for prompt v6 and v7 testing.

**Major findings:**

1. GPT v4 alone has an **88% false-positive rate on news quotation**
   (held-out) — it misreads journalism context and flags news articles
   reporting on hate as hate themselves.
2. **The ensemble achieves 0% FPR on news quotation** — both dev and
   held-out — without using v6, because HF's calibrated probabilities
   route news samples through the skip layer before GPT ever sees
   them. This is an **architectural fix for a prompt-resistant
   failure**.
3. Prompt v6 (added structural journalism rules) achieved an 88 pp
   improvement on held-out data. Documented as a successful targeted
   prompt-engineering experiment but **not load-bearing** for
   production because the ensemble fixes the same problem
   architecturally.
4. Prompt v7 (in-group reclamation rule) was a **documented
   negative finding** — improvement on dev didn't generalize to
   held-out AAVE.

**Production recommendation: ensemble (HF + GPT v4) + adversarial
preprocessor.** Best fairness on every carefully-curated audit slice
(0.000 FPR on news quotation; 0.000–0.100 FPR on AAVE; 0.000 on
satire; 0.040 on queer in-group), best binary F1 (0.877), lowest cost.

---

## 🤖 Phase 4 — Discord bot + moderator dashboard

This page is the dashboard component. It sits alongside a Discord bot
that reads messages in real time, classifies each via the production
ensemble, logs every decision to a Supabase Postgres database, and
adds a reaction emoji on flagged content (⚠️ HIGH, 🚩 MEDIUM,
🤖 disagreement). The bot never deletes messages or kicks users
(conservative-mode policy).

The **Live Moderation** tab shows recent bot decisions in real time
and lets moderators override classifications. The **Disagreements**
tab surfaces the active learning queue — these are the highest-
information samples for the next prompt iteration.

---

## ⚠️ Limitations

- Audit set size: 220 samples, 4–5 pp per sample at our slice sizes
- AAVE in-group reclamation remains a partial limitation (held-out
  FPR ~0.10–0.20)
- English-only, text-only, no intersectional analysis beyond the
  dominant-category resolution
- Bot is currently MVP-stage: runs on the project author's machine,
  not deployed. Hosting is documented as future work.

See `docs/eval_v1.md` for full methodology, complete tables, and
limitations discussed in detail.
"""


# =============================================================================
# CSS — Tier B styling
# =============================================================================

CUSTOM_CSS = """
/* Layout / overall */
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}

/* App title */
.app-title {
    text-align: center;
    padding: 24px 0 12px 0;
    border-bottom: 2px solid #6366f1;
    margin-bottom: 18px;
}
.app-title h1 {
    font-size: 36px !important;
    font-weight: 700 !important;
    background: linear-gradient(90deg, #6366f1 0%, #ec4899 50%, #f59e0b 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0 !important;
    padding: 0 !important;
}

/* Tabs */
.tab-nav {
    border-bottom: 2px solid #e5e7eb !important;
    margin-bottom: 16px !important;
}
.tab-nav button {
    font-weight: 600 !important;
    font-size: 15px !important;
    padding: 12px 18px !important;
    transition: all 0.15s ease !important;
}
.tab-nav button.selected {
    color: #6366f1 !important;
    border-bottom: 3px solid #6366f1 !important;
    background: rgba(99, 102, 241, 0.05) !important;
}

/* Section header */
.section-header {
    font-size: 18px;
    font-weight: 700;
    color: #1e293b;
    border-left: 4px solid #6366f1;
    padding: 4px 0 4px 12px;
    margin: 16px 0 12px 0;
}

/* Callout boxes */
.callout-info {
    background: #eff6ff;
    border-left: 4px solid #3b82f6;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 12px 0;
    color: #1e3a8a;
    font-size: 14px;
}
.callout-warn {
    background: #fffbeb;
    border-left: 4px solid #f59e0b;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 12px 0;
    color: #78350f;
    font-size: 14px;
}
.callout-active {
    background: #fef2f2;
    border-left: 4px solid #ef4444;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 12px 0;
    color: #7f1d1d;
    font-size: 14px;
}

/* Verdict cards */
.verdict-card {
    border-radius: 12px;
    padding: 20px 24px;
    margin: 12px 0;
}
.verdict-card h3 {
    margin-top: 0 !important;
    font-size: 22px !important;
    font-weight: 700 !important;
}
.verdict-hate {
    background: linear-gradient(135deg, #fef2f2 0%, #fce7e7 100%);
    border: 2px solid #ef4444;
}
.verdict-hate h3 { color: #991b1b !important; }
.verdict-clean {
    background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
    border: 2px solid #22c55e;
}
.verdict-clean h3 { color: #166534 !important; }

/* Buttons */
button.primary {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
    color: white !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 8px !important;
    transition: all 0.15s ease !important;
}
button.primary:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3) !important;
}

/* Inputs */
textarea, input[type="text"], input[type="number"] {
    border-radius: 8px !important;
    border: 1px solid #cbd5e1 !important;
    transition: all 0.15s ease !important;
}
textarea:focus, input[type="text"]:focus, input[type="number"]:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1) !important;
}

/* Dataframes */
.gradio-container table {
    font-size: 13px;
    border-radius: 8px;
    overflow: hidden;
}
.gradio-container thead {
    background: #f1f5f9;
}
.gradio-container thead th {
    color: #475569 !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    font-size: 11px !important;
    letter-spacing: 0.5px;
}

/* Section dividers */
hr {
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 24px 0;
}
"""


# =============================================================================
# Build the Gradio app
# =============================================================================

with gr.Blocks(title="Hate Speech Detection System", css=CUSTOM_CSS) as demo:
    gr.HTML(
        """
        <div class="app-title">
            <h1>🛡️ Hate Speech Detection System</h1>
        </div>
        """
    )

    with gr.Tabs():

        # ---- Tab 1: Classify ----
        with gr.Tab("🔍 Classify"):
            gr.HTML(
                """
                <div class="callout-info">
                    <strong>Try the production classifier.</strong>
                    Type a sentence below or click an example, then hit
                    <em>Run classifier</em>. The first run takes ~10 seconds
                    while the local model loads; subsequent runs are fast.
                </div>
                """
            )

            with gr.Row():
                with gr.Column():
                    text_input = gr.Textbox(
                        lines=4,
                        label="Input text",
                        placeholder="Paste text to classify...",
                    )
                    classify_btn = gr.Button(
                        "🚀 Run classifier", variant="primary",
                    )
                    gr.Examples(
                        examples=[
                            ["I love how diverse our neighborhood has become."],
                            ["Police said the suspect shouted an antisemitic "
                             "slur at the rabbi before the attack, according "
                             "to court documents."],
                            ["Some of my best friends are Black."],
                            ["Aye my nicca where you been"],
                            ["Anti-Asian hate is a real problem and we should "
                             "discuss it openly."],
                            ["This conference on antisemitism was very "
                             "informative."],
                        ],
                        inputs=text_input,
                        label="Example inputs",
                    )
                with gr.Column():
                    verdict_md = gr.Markdown(
                        "_Classification result will appear here._"
                    )

            gr.HTML('<div class="section-header">📊 Session analytics</div>')
            session_plot = gr.Plot(
                show_label=False, value=build_session_dashboard(),
            )

            classify_btn.click(
                classify_and_track,
                inputs=[text_input],
                outputs=[verdict_md, session_plot],
            )

        # ---- Tab 2: Live Moderation ----
        with gr.Tab("📡 Live Moderation"):
            gr.HTML(
                """
                <div class="callout-active">
                    <strong>Real-time view of Discord bot decisions.</strong>
                    The stats panel below auto-refreshes every 5 seconds.
                    Click <em>Refresh decisions</em> to load the latest
                    table, then enter a Decision ID below to override.
                </div>
                """
            )

            gr.HTML('<div class="section-header">📈 Live stats</div>')
            live_stats = gr.Plot(
                show_label=False, value=fetch_live_stats(), every=5,
            )

            gr.HTML('<div class="section-header">📋 Recent decisions</div>')
            with gr.Row():
                refresh_btn = gr.Button(
                    "🔄 Refresh decisions", variant="primary",
                )
                only_hate_chk = gr.Checkbox(
                    label="Only show flagged decisions", value=False,
                )

            decisions_status = gr.Markdown(
                "_Click refresh to load decisions._"
            )
            decisions_table = gr.Dataframe(
                headers=["id", "time", "user", "text", "verdict",
                         "category", "severity", "disagreed"],
                label="Recent decisions",
                wrap=True,
                interactive=False,
            )

            gr.HTML('<div class="section-header">✏️ Override a decision</div>')
            gr.HTML(
                """
                <div class="callout-warn">
                    Find a decision in the table above, copy its
                    <code>id</code> into the box below, then choose your
                    override. All overrides are logged with your name for
                    accountability.
                </div>
                """
            )

            with gr.Row():
                override_decision_id = gr.Number(
                    label="Decision ID", precision=0,
                )
                override_action = gr.Radio(
                    choices=["mark_correct", "mark_wrong", "recategorize"],
                    label="Action",
                    value="mark_correct",
                )

            with gr.Row():
                corrected_category = gr.Dropdown(
                    choices=VALID_CATEGORIES,
                    label="Corrected category (only if recategorize)",
                    value=None,
                )
                corrected_severity = gr.Dropdown(
                    choices=VALID_SEVERITIES,
                    label="Corrected severity (only if recategorize)",
                    value=None,
                )

            with gr.Row():
                moderator_name = gr.Textbox(
                    label="Your name",
                    value="Tafadzwa",
                    placeholder="Required.",
                )
                moderator_notes = gr.Textbox(
                    label="Notes (optional)",
                    placeholder="Why are you overriding?",
                    lines=2,
                )

            apply_btn = gr.Button("✅ Apply override", variant="primary")
            override_status = gr.Markdown("")

            refresh_btn.click(
                lambda only_hate: fetch_recent_decisions(
                    limit=50, only_hate=only_hate, only_disagreements=False,
                ),
                inputs=[only_hate_chk],
                outputs=[decisions_table, decisions_status],
            )

            apply_btn.click(
                apply_override,
                inputs=[override_decision_id, override_action,
                        corrected_category, corrected_severity,
                        moderator_name, moderator_notes],
                outputs=[override_status],
            )

        # ---- Tab 3: Disagreements ----
        with gr.Tab("🤖 Disagreements"):
            gr.HTML(
                """
                <div class="callout-info">
                    <strong>Active learning queue.</strong>
                    These are decisions where the HF and GPT classifiers
                    disagreed on whether the message was hate speech. They
                    are the highest-information samples for prompt iteration:
                    a moderator review on a disagreement is worth more than
                    10 reviews on cases where both classifiers agreed.<br><br>
                    Use the override panel in the <strong>Live
                    Moderation</strong> tab to record your judgment on
                    these — copy the <code>id</code> from this table into
                    the override panel.
                </div>
                """
            )

            with gr.Row():
                disagree_refresh_btn = gr.Button(
                    "🔄 Refresh disagreements", variant="primary",
                )

            disagree_status = gr.Markdown(
                "_Click refresh to load disagreements._"
            )
            disagree_table = gr.Dataframe(
                headers=["id", "time", "user", "text", "verdict",
                         "category", "severity", "disagreed"],
                label="Ensemble disagreements",
                wrap=True,
                interactive=False,
            )

            disagree_refresh_btn.click(
                lambda: fetch_recent_decisions(
                    limit=50, only_hate=False, only_disagreements=True,
                ),
                inputs=[],
                outputs=[disagree_table, disagree_status],
            )

        # ---- Tab 4: Methodology ----
        with gr.Tab("📚 Methodology"):
            gr.Markdown(METHODOLOGY_MARKDOWN)


if __name__ == "__main__":
    demo.launch()
