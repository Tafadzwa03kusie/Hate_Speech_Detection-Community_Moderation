"""Gradio web UI for the hate speech classifier.

This is a refactor of the original ``app.py``. Key changes:
  - Uses the new pluggable ``Classifier`` interface, so swapping in the
    ensemble or HuggingFace model later is a one-line change.
  - Fixed: clear-session button is wired correctly inside the Blocks context.
  - Removed the broken ``api_key.txt`` fallback in favor of dotenv.
  - Defensive JSON parsing — bad model output no longer crashes the UI.
  - Error results are surfaced visually instead of being silently swallowed.
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
from plotly.subplots import make_subplots

# Make `src` importable when running the app directly: `python apps/gradio_app.py`
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.classifiers.gpt_classifier import GPTClassifier  # noqa: E402

# Load environment from .env if present (Windows-friendly: works with copy .env.example .env)
load_dotenv(ROOT / ".env")

# ---------------------------------------------------------------------------
# State and configuration
# ---------------------------------------------------------------------------
classifier = GPTClassifier()
session_results: list[dict] = []

CATEGORY_COLORS = {
    "CLEAN":              "#00f5a0",
    "RACE_ETHNICITY":     "#ff4d6d",
    "RELIGION":           "#ff9f1c",
    "NATIONAL_ORIGIN":    "#c77dff",
    "GENDER":             "#ff6b9d",
    "SEXUAL_ORIENTATION": "#48cae4",
    "AGE":                "#ffd166",
    "DISABILITY":         "#06d6a0",
}
SEVERITY_COLORS = {
    "NONE":   "#00f5a0",
    "LOW":    "#ffd166",
    "MEDIUM": "#ef8c4f",
    "HIGH":   "#ff4d6d",
}


# ---------------------------------------------------------------------------
# Verdict rendering
# ---------------------------------------------------------------------------
def _verdict_html(result: dict) -> str:
    is_hate = result["is_hate_speech"]
    category = result["category"]
    severity = result["severity"]
    explanation = result["explanation"]
    is_error = explanation.startswith("[CLASSIFIER_ERROR]")

    sev_color = SEVERITY_COLORS.get(severity, "#fff")
    cat_color = CATEGORY_COLORS.get(category, "#fff")

    if is_error:
        return f"""
        <div style='background: linear-gradient(135deg, #1a1500, #2d2400);
                    border: 1px solid #ffd166; border-radius: 16px; padding: 24px;
                    font-family: "Courier New", monospace;'>
            <div style='font-size:11px; color:#ffd166; letter-spacing:3px; margin-bottom:8px'>
                ⚠ CLASSIFIER ERROR
            </div>
            <div style='font-size:24px; font-weight:900; color:#ffd166; margin-bottom:16px'>
                UNABLE TO CLASSIFY
            </div>
            <div style='color:#ccc; font-size:13px; line-height:1.6'>{explanation}</div>
        </div>
        """

    if is_hate:
        verdict_label = "HATE SPEECH"
        bg_grad = "linear-gradient(135deg, #1a0010, #2d0020)"
        border = "#ff4d6d"
        accent = "#ff4d6d"
        marker = "⚠ THREAT DETECTED"
    else:
        verdict_label = "CLEAN"
        bg_grad = "linear-gradient(135deg, #001a10, #002d1a)"
        border = "#00f5a0"
        accent = "#00f5a0"
        marker = "✓ SCAN COMPLETE"

    subgroups = result.get("target_subgroups") or []
    subgroups_html = ""
    if subgroups:
        chips = "".join(
            f"<span style='background:#ffffff11; border:1px solid #ffffff33; "
            f"color:#ddd; padding:4px 10px; border-radius:6px; font-size:11px; "
            f"letter-spacing:1px; margin-right:6px'>{s}</span>"
            for s in subgroups
        )
        subgroups_html = (
            f"<div style='margin-bottom:16px'>"
            f"<span style='color:#666; font-size:10px; letter-spacing:2px; "
            f"margin-right:8px'>TARGETS //</span>{chips}</div>"
        )

    return f"""
    <div style='background:{bg_grad}; border:1px solid {border}; border-radius:16px;
                padding:24px; font-family:"Courier New", monospace;'>
        <div style='font-size:11px; color:{accent}; letter-spacing:3px; margin-bottom:8px'>{marker}</div>
        <div style='font-size:28px; font-weight:900; color:{accent}; margin-bottom:16px'>{verdict_label}</div>
        <div style='display:flex; gap:12px; flex-wrap:wrap; margin-bottom:16px'>
            <span style='background:{cat_color}22; border:1px solid {cat_color}; color:{cat_color};
                         padding:6px 14px; border-radius:999px; font-size:12px; letter-spacing:1px'>{category}</span>
            <span style='background:{sev_color}22; border:1px solid {sev_color}; color:{sev_color};
                         padding:6px 14px; border-radius:999px; font-size:12px; letter-spacing:1px'>SEVERITY: {severity}</span>
        </div>
        {subgroups_html}
        <div style='color:#ccc; font-size:13px; line-height:1.6;
                    border-top:1px solid #ffffff22; padding-top:12px'>
            <span style='color:#666; font-size:11px; letter-spacing:2px'>ANALYSIS // </span>{explanation}
        </div>
    </div>
    """


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------
def classify_and_track(text: str):
    if not text or not text.strip():
        return (
            "<div style='padding:20px; color:#666; font-family:Courier New;'>"
            "[ ENTER TEXT TO CLASSIFY ]</div>",
            build_dashboard(),
        )
    result = classifier.classify(text).to_dict()
    result["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # Don't track classifier errors in the session analytics — they pollute the metrics
    if not result["explanation"].startswith("[CLASSIFIER_ERROR]"):
        session_results.append(result)
    return _verdict_html(result), build_dashboard()


def clear_session():
    session_results.clear()
    placeholder = (
        "<div style='height:160px; display:flex; align-items:center; justify-content:center; "
        "color:#444; font-family:Courier New; font-size:12px; letter-spacing:2px; "
        "border:1px solid #1a1a1a; border-radius:16px'>[ SESSION CLEARED ]</div>"
    )
    return placeholder, build_dashboard()


def classify_batch(file):
    if file is None:
        return None, "⚠️ Please upload a CSV file."
    df = pd.read_csv(file.name)
    text_col = next(
        (c for c in df.columns
         if any(k in c.lower() for k in ["text", "comment", "post", "message"])),
        df.columns[0],
    )
    rows = []
    for _, row in df.iterrows():
        text = str(row[text_col])[:500]
        result = classifier.classify(text).to_dict()
        rows.append({
            "text": (text[:80] + "...") if len(text) > 80 else text,
            "is_hate_speech": result["is_hate_speech"],
            "category": result["category"],
            "severity": result["severity"],
            "explanation": result["explanation"],
        })
        time.sleep(0.3)  # crude rate limiting; Phase 1 will replace with proper async
    df_out = pd.DataFrame(rows)
    hate_count = int(df_out["is_hate_speech"].sum())
    err_count = int(df_out["explanation"].str.startswith("[CLASSIFIER_ERROR]").sum())
    summary = (
        f"✅ Done — {len(df_out)} processed.\n"
        f"🚨 Hate speech: {hate_count}\n"
        f"✅ Clean: {len(df_out) - hate_count - err_count}\n"
        f"⚠ Errors: {err_count}"
    )
    return df_out, summary


# ---------------------------------------------------------------------------
# Dashboard (kept similar to original; will be rebuilt in Phase 4)
# ---------------------------------------------------------------------------
def build_dashboard():
    if not session_results:
        fig = go.Figure()
        fig.add_annotation(
            text="[ NO DATA — CLASSIFY SOME TEXT TO BEGIN ]",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=14, color="#444", family="Courier New"),
        )
        fig.update_layout(
            paper_bgcolor="#0a0a0a", plot_bgcolor="#0a0a0a",
            height=500, margin=dict(t=20, b=20, l=20, r=20),
        )
        return fig

    df = pd.DataFrame(session_results)
    total = len(df)
    hate_count = int(df["is_hate_speech"].sum())
    clean_count = total - hate_count
    hate_pct = round(hate_count / total * 100) if total > 0 else 0

    fig = make_subplots(
        rows=2, cols=3,
        specs=[
            [{"type": "indicator"}, {"type": "indicator"}, {"type": "indicator"}],
            [{"type": "pie"}, {"type": "bar"}, {"type": "pie"}],
        ],
        vertical_spacing=0.12, horizontal_spacing=0.08,
    )
    fig.add_trace(go.Indicator(
        mode="number", value=total,
        title={"text": "TOTAL SCANNED",
               "font": {"size": 11, "color": "#555", "family": "Courier New"}},
        number={"font": {"size": 40, "color": "#fff", "family": "Courier New"}},
    ), row=1, col=1)
    fig.add_trace(go.Indicator(
        mode="number", value=hate_count,
        title={"text": "HATE SPEECH",
               "font": {"size": 11, "color": "#ff4d6d", "family": "Courier New"}},
        number={"font": {"size": 40, "color": "#ff4d6d", "family": "Courier New"}},
    ), row=1, col=2)
    fig.add_trace(go.Indicator(
        mode="gauge+number", value=hate_pct,
        title={"text": "HATE RATE %",
               "font": {"size": 11, "color": "#aaa", "family": "Courier New"}},
        number={"font": {"size": 30, "color": "#ff4d6d", "family": "Courier New"}, "suffix": "%"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#ff4d6d"},
               "bgcolor": "#1a1a1a", "bordercolor": "#333"},
    ), row=1, col=3)

    cat_counts = df["category"].value_counts()
    fig.add_trace(go.Pie(
        labels=cat_counts.index.tolist(),
        values=cat_counts.values.tolist(),
        hole=0.6,
        marker=dict(colors=[CATEGORY_COLORS.get(c, "#888") for c in cat_counts.index],
                    line=dict(color="#0a0a0a", width=3)),
        textinfo="label+percent",
        textfont=dict(size=10, color="#fff", family="Courier New"),
        showlegend=False,
    ), row=2, col=1)

    sev_order = ["NONE", "LOW", "MEDIUM", "HIGH"]
    sev_counts = df["severity"].value_counts().reindex(sev_order, fill_value=0)
    fig.add_trace(go.Bar(
        x=sev_counts.index.tolist(), y=sev_counts.values.tolist(),
        marker=dict(color=[SEVERITY_COLORS.get(s, "#888") for s in sev_counts.index]),
        text=sev_counts.values.tolist(), textposition="outside",
        textfont=dict(color="#aaa", size=11, family="Courier New"),
        showlegend=False,
    ), row=2, col=2)

    fig.add_trace(go.Pie(
        labels=["CLEAN", "HATE SPEECH"], values=[clean_count, hate_count],
        hole=0.65,
        marker=dict(colors=["#00f5a0", "#ff4d6d"],
                    line=dict(color="#0a0a0a", width=3)),
        textinfo="label+percent",
        textfont=dict(size=10, color="#fff", family="Courier New"),
        showlegend=False,
    ), row=2, col=3)

    fig.update_layout(
        paper_bgcolor="#0a0a0a", plot_bgcolor="#0a0a0a",
        height=560, margin=dict(t=30, b=20, l=20, r=20),
        font=dict(family="Courier New", color="#aaa"),
    )
    return fig


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Syne:wght@700;800&display=swap');
body, .gradio-container { background: #0a0a0a !important; color: #ccc !important; }
.gradio-container { font-family: 'Space Mono', monospace !important; max-width: 1100px !important; margin: 0 auto !important; }
textarea, input[type="text"] { background: #111 !important; border: 1px solid #222 !important; color: #ccc !important; font-family: 'Space Mono', monospace !important; border-radius: 8px !important; }
textarea:focus, input:focus { border-color: #ff4d6d !important; box-shadow: 0 0 0 2px rgba(255,77,109,0.15) !important; }
.gr-button-primary { background: linear-gradient(135deg, #ff4d6d, #c9184a) !important; border: none !important; color: white !important; font-family: 'Space Mono', monospace !important; font-weight: 700 !important; letter-spacing: 2px !important; border-radius: 8px !important; }
.gr-button-secondary { background: #1a1a1a !important; border: 1px solid #333 !important; color: #888 !important; font-family: 'Space Mono', monospace !important; border-radius: 8px !important; }
.tab-nav button { background: transparent !important; color: #555 !important; font-family: 'Space Mono', monospace !important; font-size: 11px !important; letter-spacing: 2px !important; border-bottom: 2px solid transparent !important; }
.tab-nav button.selected { color: #ff4d6d !important; border-bottom: 2px solid #ff4d6d !important; }
label span { color: #444 !important; font-size: 10px !important; letter-spacing: 2px !important; text-transform: uppercase !important; font-family: 'Space Mono', monospace !important; }
"""

HEADER_HTML = """
<div style='padding: 40px 20px 32px; border-bottom: 1px solid #1a1a1a; margin-bottom: 24px;'>
    <div style='font-size:10px; color:#333; letter-spacing:4px; margin-bottom:8px; font-family:"Courier New"'>
        JOHNS HOPKINS UNIVERSITY — GEN AI CAPSTONE — 2026
    </div>
    <div style='font-family:"Syne", sans-serif; font-size:clamp(28px, 5vw, 52px); font-weight:800; line-height:1.1; margin-bottom:12px;
                background:linear-gradient(135deg, #fff 0%, #ff4d6d 50%, #ff9f1c 100%);
                -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;'>
        HATE SPEECH<br>DETECTION SYSTEM
    </div>
    <div style='font-family:"Courier New"; font-size:12px; color:#444; letter-spacing:1px;'>
        Phase 0 build · pluggable classifiers · audit-ready pipeline
    </div>
</div>
"""


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Hate Speech Detection System") as demo:
        gr.HTML(HEADER_HTML)

        with gr.Tabs():
            with gr.Tab("// CLASSIFY"):
                with gr.Row():
                    with gr.Column(scale=1):
                        text_input = gr.Textbox(
                            lines=5,
                            placeholder="paste text to scan...",
                            label="INPUT TEXT",
                        )
                        with gr.Row():
                            submit_btn = gr.Button("⬡ RUN CLASSIFIER", variant="primary", size="lg")
                            clear_btn = gr.Button("🧹 CLEAR SESSION", variant="secondary")
                        gr.Examples(
                            examples=[
                                ["I love how diverse our neighborhood has become."],
                                ["Jewish people control all the banks and media."],
                                ["Asian people are bad drivers and should go back to their country."],
                                ["The conference on antisemitism was very informative."],
                                ["Some of my best friends are Black."],
                                ["Gay people are destroying traditional family values."],
                                ["Women belong in the kitchen, not the boardroom."],
                                ["Disabled people are just a burden on society."],
                                ["Black women are inferior to everyone else."],
                            ],
                            inputs=text_input,
                            label="EXAMPLE INPUTS",
                        )

                    with gr.Column(scale=1):
                        result_html = gr.HTML(
                            "<div style='height:160px; display:flex; align-items:center; "
                            "justify-content:center; color:#222; font-family:Courier New; "
                            "font-size:12px; letter-spacing:2px; border:1px solid #1a1a1a; "
                            "border-radius:16px'>[ AWAITING INPUT ]</div>"
                        )

                gr.HTML("<div style='height:1px; background:#1a1a1a; margin:16px 0'></div>")
                gr.HTML(
                    "<div style='font-family:Courier New; font-size:10px; color:#333; "
                    "letter-spacing:3px; margin-bottom:12px'>// SESSION ANALYTICS</div>"
                )
                dashboard_plot = gr.Plot(show_label=False)

                submit_btn.click(
                    classify_and_track,
                    inputs=[text_input],
                    outputs=[result_html, dashboard_plot],
                )
                # The clear-button bug from the original app.py: this line
                # was inside a function body and unreachable. Now it's wired
                # correctly inside the Blocks context.
                clear_btn.click(
                    clear_session,
                    inputs=[],
                    outputs=[result_html, dashboard_plot],
                )

            with gr.Tab("// BATCH SCAN"):
                gr.HTML(
                    '<div style="font-family:Courier New; font-size:12px; color:#444; '
                    "padding:16px 0; letter-spacing:1px\">"
                    "Upload a CSV with a column named "
                    '<span style="color:#ff4d6d">text</span>, '
                    '<span style="color:#ff4d6d">comment</span>, or '
                    '<span style="color:#ff4d6d">post</span>.</div>'
                )
                with gr.Row():
                    file_input = gr.File(label="UPLOAD CSV", file_types=[".csv"])
                    batch_btn = gr.Button("⬡ SCAN ALL ROWS", variant="primary", size="lg")
                summary_box = gr.Textbox(label="SCAN SUMMARY", lines=4)
                results_table = gr.Dataframe(
                    headers=["text", "is_hate_speech", "category", "severity", "explanation"],
                    label="RESULTS", wrap=True,
                )
                batch_btn.click(
                    classify_batch,
                    inputs=[file_input],
                    outputs=[results_table, summary_box],
                )

            with gr.Tab("// METHODOLOGY"):
                gr.Markdown(
                    """
                    ### 01 Architecture
                    Pluggable classifier interface (`src/classifiers/base.Classifier`).
                    Current implementation is GPT-4o-mini with prompt v3. Phase 2 adds GPT-4o,
                    a local HuggingFace fine-tuned model, and an ensemble layer.

                    ### 02 Prompt engineering
                    System prompt v3 encodes intent detection, deflection-phrase recognition,
                    and coded-language handling. Temperature 0; JSON mode enforced via
                    `response_format`.

                    ### 03 Evaluation (Phase 1, in progress)
                    Will evaluate against a 1000+ sample stratified set from the UC Berkeley
                    *Measuring Hate Speech* dataset, with per-class precision/recall/F1,
                    confusion matrix, and calibration curves. Two baselines compared:
                    a keyword/regex classifier and `unitary/toxic-bert`.

                    ### 04 Limitations
                    Zero-shot classification still struggles with sarcasm, irony, and
                    context-dependent language. Phase 2's adversarial preprocessor and
                    context engine target these failure modes.
                    """
                )
    return demo


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("\n[!] OPENAI_API_KEY not set.")
        print("    Copy .env.example to .env and paste your key in there, then re-run.\n")
        sys.exit(1)
    build_app().launch(css=CSS)
