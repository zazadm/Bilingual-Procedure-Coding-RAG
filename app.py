# ============================================================
# MEDICAL PROCEDURE CODING SYSTEM
# Standalone Web Application
# ============================================================

from pathlib import Path
from datetime import datetime
import base64

import pandas as pd
import gradio as gr

from src import rag_engine

# ------------------------------------------------------------
# Project configuration
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent

ASSETS_DIR = PROJECT_ROOT / "assets"
LOGO_PATH = ASSETS_DIR / "tums.png"

HISTORY_DIR = PROJECT_ROOT / "data" / "demo"
HISTORY_PATH = HISTORY_DIR / "demo_history.csv"


# ------------------------------------------------------------
# Load validated RAG resources
# ------------------------------------------------------------

resources = rag_engine.load_rag_resources()

# ------------------------------------------------------------
# Application wrapper
# ------------------------------------------------------------

def run_system_coding(procedure_text):
    """
    Run the validated standalone RAG engine for one
    medical procedure query.
    """

    if not isinstance(procedure_text, str) or not procedure_text.strip():
        raise ValueError(
            "Please enter a non-empty medical procedure."
        )

    result = rag_engine.run_rag_coding(
        query_text=procedure_text.strip(),
        resources=resources,
        top_k=rag_engine.TOP_K
    )

    return result

# ------------------------------------------------------------
# UI output helpers
# ------------------------------------------------------------

def find_selected_rank(predicted_code, retrieval_results):
    """
    Find the best retrieval rank at which the final
    predicted code appears among the retrieved candidates.
    """

    predicted_code = str(predicted_code).strip()

    matching_ranks = [
        int(item["rank"])
        for item in retrieval_results
        if str(item["code"]).strip() == predicted_code
    ]

    return min(matching_ranks) if matching_ranks else None


def build_topk_table(retrieval_results):
    """
    Convert retrieval results into rows suitable for
    display in the Gradio Top-K tables.
    """

    return [
        [
            item["rank"],
            item["code"],
            item["english_phrase"],
            item["persian_phrase"],
            round(float(item["similarity_score"]), 6),
        ]
        for item in retrieval_results
    ]


def prepare_ui_output(result):
    """
    Prepare the standalone RAG result for the user interface.
    """

    ichi_rank = find_selected_rank(
        result["ichi_code"],
        result["ichi_results"]
    )

    icd9cm_rank = find_selected_rank(
        result["icd9cm_code"],
        result["icd9cm_results"]
    )

    return {
        "query": result["query"],

        "ichi_code": result["ichi_code"],
        "ichi_selected_rank": ichi_rank,
        "ichi_topk": build_topk_table(
            result["ichi_results"]
        ),

        "icd9cm_code": result["icd9cm_code"],
        "icd9cm_selected_rank": icd9cm_rank,
        "icd9cm_topk": build_topk_table(
            result["icd9cm_results"]
        ),
    }

# ------------------------------------------------------------
# Persistent coding history
# ------------------------------------------------------------

HISTORY_COLUMNS = [
    "Date & Time",
    "Medical Procedure",
    "Predicted ICHI Code",
    "ICHI Selected Rank",
    "Predicted ICD-9-CM Code",
    "ICD-9-CM Selected Rank",
]


def empty_history():
    return pd.DataFrame(
        columns=HISTORY_COLUMNS
    )


def load_history():
    """
    Load persistent coding history and standardize
    Date & Time for UI display as YYYY-MM-DD HH:MM.
    """

    if not HISTORY_PATH.exists():
        return empty_history()

    history = pd.read_csv(
        HISTORY_PATH,
        encoding="utf-8-sig"
    )

    for column in HISTORY_COLUMNS:
        if column not in history.columns:
            history[column] = None

    history = history[HISTORY_COLUMNS]

    history["Date & Time"] = (
        history["Date & Time"]
        .astype(str)
        .str.slice(0, 16)
    )

    return history


def save_history(history):
    """
    Save persistent coding history.
    """

    HISTORY_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    history.to_csv(
        HISTORY_PATH,
        index=False,
        encoding="utf-8-sig"
    )


def add_history_record(history, ui_output):
    """
    Add one successfully completed coding result
    to persistent history.
    """

    new_record = {
        "Date & Time": datetime.now().strftime(
            "%Y-%m-%d %H:%M"
        ),
        "Medical Procedure": ui_output["query"],
        "Predicted ICHI Code": ui_output["ichi_code"],
        "ICHI Selected Rank": ui_output["ichi_selected_rank"],
        "Predicted ICD-9-CM Code": ui_output["icd9cm_code"],
        "ICD-9-CM Selected Rank": ui_output["icd9cm_selected_rank"],
    }

    updated_history = pd.concat(
        [
            history,
            pd.DataFrame([new_record])
        ],
        ignore_index=True
    )

    save_history(updated_history)

    return updated_history


def build_history_html(history):
    """
    Convert coding history to a read-only HTML table
    for reliable display in the web application.
    """

    if history is None or history.empty:
        return """
        <div class="history-empty">
            No coding history is available.
        </div>
        """

    display_history = history.copy()

    display_history["Date & Time"] = (
        display_history["Date & Time"]
        .astype(str)
        .str.slice(0, 16)
    )

    return display_history.to_html(
        index=False,
        escape=True,
        classes="coding-history-html",
        border=0
    )


# Load existing history at application startup
coding_history = load_history()
coding_history_html = build_history_html(
    coding_history
)


# ------------------------------------------------------------
# Application controller
# ------------------------------------------------------------

def process_procedure(procedure_text):
    """
    Run the complete coding workflow for one procedure,
    prepare UI outputs, and update persistent history.
    """

    global coding_history
    global coding_history_html

    # Validate input
    if not isinstance(procedure_text, str) or not procedure_text.strip():
        raise ValueError(
            "Please enter a non-empty medical procedure."
        )

    # Run validated standalone RAG engine
    result = run_system_coding(
        procedure_text.strip()
    )

    # Prepare UI-friendly output
    ui_output = prepare_ui_output(
        result
    )

    # Update persistent history only after successful coding
    coding_history = add_history_record(
        coding_history,
        ui_output
    )

    # Rebuild HTML history
    coding_history_html = build_history_html(
        coding_history
    )

    # Return all values required by the UI
    return (
        ui_output["ichi_code"],

        str(ui_output["ichi_selected_rank"])
        if ui_output["ichi_selected_rank"] is not None
        else "",

        ui_output["icd9cm_code"],

        str(ui_output["icd9cm_selected_rank"])
        if ui_output["icd9cm_selected_rank"] is not None
        else "",

        ui_output["ichi_topk"],
        ui_output["icd9cm_topk"],

        "Coding completed successfully.",

        coding_history_html,
    )


# ------------------------------------------------------------
# Web UI configuration
# ------------------------------------------------------------

TOPK_HEADERS = [
    "Rank",
    "Code",
    "English Phrase",
    "Persian Phrase",
    "Similarity",
]


# ------------------------------------------------------------
# Static university logo
# ------------------------------------------------------------

if not LOGO_PATH.exists():
    raise FileNotFoundError(
        f"University logo was not found: {LOGO_PATH}"
    )

with open(LOGO_PATH, "rb") as logo_file:
    logo_base64 = base64.b64encode(
        logo_file.read()
    ).decode("utf-8")

LOGO_DATA_URI = (
    f"data:image/png;base64,{logo_base64}"
)


HEADER_HTML = f"""
<div class="app-header">

    <div class="app-header-logo">
        <img
            src="{LOGO_DATA_URI}"
            alt="Tehran University of Medical Sciences"
        >
    </div>

    <div class="app-header-text">

        <div class="app-header-title">
            Medical Procedure Coding System
        </div>

        <div class="app-header-subtitle">
            RAG Engine — ICHI &amp; ICD-9-CM
        </div>

    </div>

</div>
"""


# ------------------------------------------------------------
# Application CSS
# ------------------------------------------------------------

APP_CSS = """
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}

/* Header */

.app-header {
    display: flex !important;
    flex-direction: row !important;
    align-items: center !important;
    width: 100% !important;
    background: #eff6ff !important;
    border: 1px solid #bfdbfe !important;
    border-radius: 12px !important;
    padding: 14px 20px !important;
    margin-bottom: 16px !important;
    overflow: hidden !important;
}

.app-header-logo {
    flex: 0 0 105px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    margin-right: 18px !important;
}

.app-header-logo img {
    display: block !important;
    width: 92px !important;
    height: auto !important;
    max-height: 82px !important;
    object-fit: contain !important;
    margin: 0 !important;
    padding: 0 !important;
}

.app-header-text {
    flex: 1 1 auto !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    min-width: 0 !important;
}

.app-header-title {
    font-family: Arial, sans-serif !important;
    font-size: 28px !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
    margin: 0 0 6px 0 !important;
    color: #0f172a !important;
}

.app-header-subtitle {
    font-family: Arial, sans-serif !important;
    font-size: 16px !important;
    font-weight: 500 !important;
    line-height: 1.3 !important;
    margin: 0 !important;
    color: #475569 !important;
}

/* Section titles */

.section-title {
    background: #f1f5f9 !important;
    border-left: 5px solid #2563eb !important;
    border-radius: 8px !important;
    padding: 9px 14px !important;
    margin-top: 16px !important;
    margin-bottom: 10px !important;
}

.section-title h2 {
    margin: 0 !important;
}

/* Result cards */

.result-card {
    background: #f8fafc !important;
    border: 1px solid #cbd5e1 !important;
    border-radius: 10px !important;
    padding: 12px !important;
}

/* Top-5 tables */

.topk-table {
    overflow-x: auto !important;
}

.topk-table table {
    font-family: Arial, sans-serif !important;
    font-size: 13px !important;
    min-width: 850px !important;
}

.topk-table th {
    font-family: Arial, sans-serif !important;
    font-size: 12.5px !important;
    font-weight: 700 !important;
    white-space: normal !important;
}

.topk-table td {
    font-family: Arial, sans-serif !important;
    font-size: 13px !important;
    line-height: 1.4 !important;
}

/* Status */

.status-box {
    background: #f8fafc !important;
    border-radius: 8px !important;
}

/* Coding History */

.history-html-container {
    width: 100% !important;
    overflow-x: auto !important;
    background: #ffffff !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 8px !important;
    padding: 0 !important;
}

.coding-history-html {
    width: 100% !important;
    min-width: 1050px !important;
    border-collapse: collapse !important;
    font-family: Arial, sans-serif !important;
    font-size: 13px !important;
    color: #0f172a !important;
}

.coding-history-html th {
    background: #f8fafc !important;
    font-family: Arial, sans-serif !important;
    font-size: 12.5px !important;
    font-weight: 700 !important;
    text-align: left !important;
    padding: 10px 9px !important;
    border-bottom: 1px solid #cbd5e1 !important;
    border-right: 1px solid #e2e8f0 !important;
    white-space: normal !important;
}

.coding-history-html td {
    font-family: Arial, sans-serif !important;
    font-size: 13px !important;
    padding: 10px 9px !important;
    border-bottom: 1px solid #e2e8f0 !important;
    border-right: 1px solid #e2e8f0 !important;
    vertical-align: middle !important;
    overflow: visible !important;
    text-overflow: clip !important;
}

.coding-history-html tbody tr:nth-child(even) {
    background: #f8fafc !important;
}

/* Date & Time */

.coding-history-html th:nth-child(1),
.coding-history-html td:nth-child(1) {
    min-width: 155px !important;
    width: 155px !important;
    white-space: nowrap !important;
}

/* Medical Procedure */

.coding-history-html th:nth-child(2),
.coding-history-html td:nth-child(2) {
    min-width: 230px !important;
    width: 230px !important;
    white-space: normal !important;
}

/* ICHI Code */

.coding-history-html th:nth-child(3),
.coding-history-html td:nth-child(3) {
    min-width: 150px !important;
}

/* ICHI Rank */

.coding-history-html th:nth-child(4),
.coding-history-html td:nth-child(4) {
    min-width: 120px !important;
    text-align: center !important;
}

/* ICD-9-CM Code */

.coding-history-html th:nth-child(5),
.coding-history-html td:nth-child(5) {
    min-width: 175px !important;
}

/* ICD-9-CM Rank */

.coding-history-html th:nth-child(6),
.coding-history-html td:nth-child(6) {
    min-width: 140px !important;
    text-align: center !important;
}

/* Empty History */

.history-empty {
    font-family: Arial, sans-serif !important;
    font-size: 13px !important;
    color: #64748b !important;
    padding: 14px !important;
}
"""


# ------------------------------------------------------------
# Build Gradio web application
# ------------------------------------------------------------

with gr.Blocks(
    title="Medical Procedure Coding System"
) as app:

    # Header
    gr.HTML(HEADER_HTML)

    # Medical procedure input
    procedure_input = gr.Textbox(
        label="Medical Procedure",
        placeholder="Enter a medical procedure...",
        lines=2,
    )

    with gr.Row():
        run_button = gr.Button(
            "Run RAG Coding",
            variant="primary"
        )

        clear_button = gr.Button(
            "Clear"
        )

    # --------------------------------------------------------
    # Final Coding Result
    # --------------------------------------------------------

    gr.Markdown(
        "## Final Coding Result",
        elem_classes=["section-title"]
    )

    with gr.Row():

        with gr.Column(
            elem_classes=["result-card"]
        ):
            ichi_code_output = gr.Textbox(
                label="Predicted ICHI Code",
                interactive=False
            )

            ichi_rank_output = gr.Textbox(
                label="ICHI Selected Rank",
                interactive=False
            )

        with gr.Column(
            elem_classes=["result-card"]
        ):
            icd9cm_code_output = gr.Textbox(
                label="Predicted ICD-9-CM Code",
                interactive=False
            )

            icd9cm_rank_output = gr.Textbox(
                label="ICD-9-CM Selected Rank",
                interactive=False
            )

    # --------------------------------------------------------
    # ICHI Top-5 Candidates
    # --------------------------------------------------------

    gr.Markdown(
        "## ICHI Top-5 Candidates",
        elem_classes=["section-title"]
    )

    ichi_table = gr.Dataframe(
        headers=TOPK_HEADERS,
        datatype=[
            "number",
            "str",
            "str",
            "str",
            "number"
        ],
        interactive=False,
        elem_classes=["topk-table"]
    )

    # --------------------------------------------------------
    # ICD-9-CM Top-5 Candidates
    # --------------------------------------------------------

    gr.Markdown(
        "## ICD-9-CM Top-5 Candidates",
        elem_classes=["section-title"]
    )

    icd9cm_table = gr.Dataframe(
        headers=TOPK_HEADERS,
        datatype=[
            "number",
            "str",
            "str",
            "str",
            "number"
        ],
        interactive=False,
        elem_classes=["topk-table"]
    )

    # --------------------------------------------------------
    # Status
    # --------------------------------------------------------

    status_output = gr.Textbox(
        label="Status",
        interactive=False,
        elem_classes=["status-box"]
    )

    # --------------------------------------------------------
    # Coding History
    # --------------------------------------------------------

    gr.Markdown(
        "## Coding History",
        elem_classes=["section-title"]
    )

    history_output = gr.HTML(
        value=coding_history_html,
        elem_classes=["history-html-container"]
    )

    # --------------------------------------------------------
    # Run event
    # --------------------------------------------------------

    run_button.click(
        fn=process_procedure,
        inputs=[
            procedure_input
        ],
        outputs=[
            ichi_code_output,
            ichi_rank_output,
            icd9cm_code_output,
            icd9cm_rank_output,
            ichi_table,
            icd9cm_table,
            status_output,
            history_output,
        ]
    )

    # --------------------------------------------------------
    # Clear event
    #
    # Clears current query/results only.
    # Coding History remains unchanged.
    # --------------------------------------------------------

    clear_button.click(
        fn=lambda: (
            "",
            "",
            "",
            "",
            "",
            [],
            [],
            ""
        ),
        inputs=[],
        outputs=[
            procedure_input,
            ichi_code_output,
            ichi_rank_output,
            icd9cm_code_output,
            icd9cm_rank_output,
            ichi_table,
            icd9cm_table,
            status_output,
        ]
    )


# ------------------------------------------------------------
# Basic application configuration check
# ------------------------------------------------------------

def configuration_check():
    print("=" * 70)
    print("MEDICAL PROCEDURE CODING SYSTEM — CONFIGURATION CHECK")
    print("=" * 70)

    print("Project root:", PROJECT_ROOT)
    print("RAG Engine:", Path(rag_engine.__file__).resolve())

    print()
    print("University logo exists:", LOGO_PATH.exists())
    print("History file exists:", HISTORY_PATH.exists())

    print()
    print("Embedding model:", rag_engine.EMBEDDING_MODEL)
    print("Generation model:", rag_engine.GENERATION_MODEL)
    print("Top-K:", rag_engine.TOP_K)

    print()
    print("ICHI vectors:", resources["ichi_index"].ntotal)
    print("ICHI documents:", len(resources["ichi_doc_lookup"]))

    print("ICD-9-CM vectors:", resources["icd9cm_index"].ntotal)
    print("ICD-9-CM documents:", len(resources["icd9cm_doc_lookup"]))

    print()
    print(
        "Application wrapper available:",
        callable(run_system_coding)
    )

    print(
        "UI output helpers available:",
        all([
            callable(find_selected_rank),
            callable(build_topk_table),
            callable(prepare_ui_output),
        ])
    )

    print(
        "History functions available:",
        all([
            callable(load_history),
            callable(save_history),
            callable(add_history_record),
            callable(build_history_html),
        ])
    )

    print(
        "Existing history rows:",
        len(coding_history)
    )

    print(
        "History HTML available:",
        isinstance(coding_history_html, str)
    )

    print(
        "Application controller available:",
        callable(process_procedure)
    )

    print(
        "Gradio available:",
        hasattr(gr, "Blocks")
    )

    print(
        "Base64 available:",
        callable(base64.b64encode)
    )

    print(
        "UI assets prepared:",
        all([
            isinstance(LOGO_DATA_URI, str),
            isinstance(HEADER_HTML, str),
            isinstance(APP_CSS, str),
            len(LOGO_DATA_URI) > 0,
        ])
    )
    print(
        "Gradio application created:",
        app is not None
    )

    print(
        "UI controller connected:",
        process_procedure.__name__
    )

    print()
    print("NO RAG QUERY HAS BEEN EXECUTED.")
    print("NO API REQUEST HAS BEEN MADE.")
    print("STATUS: READY")
    print("=" * 70)


# ------------------------------------------------------------
# Application entry point
# ------------------------------------------------------------

if __name__ == "__main__":

    configuration_check()

    print()
    print("=" * 70)
    print("LAUNCHING MEDICAL PROCEDURE CODING SYSTEM")
    print("=" * 70)
    print("The application will run on the local machine.")
    print("A model API request is made only when")
    print('"Run RAG Coding" is clicked.')
    print("=" * 70)

    app.launch(
        share=False,
        inbrowser=True,
        css=APP_CSS
    )