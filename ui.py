import gradio as gr
import pandas as pd
import requests
import json
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
import time
import os
import html

# ========== CONFIGURATION ==========
API_URL = "http://localhost:1000"

DEFAULT_SUMMARY_HTML = (
    "<div class='empty-state'>No summary yet. Run Generate Summary to create one.</div>"
)
DEFAULT_REPORT_HTML = (
    "<div class='empty-state'>No report yet. Run Generate Report to create one.</div>"
)
DEFAULT_PLAYGROUND_PROMPT = (
    "You are a helpful assistant for practice. Use any uploaded files when relevant."
)

# Global state
state = {
    "current_model": "",
    "system_prompt": (
        "You are a Python Data Analyst. Return ONLY JSON with this structure:\n"
        "{\n"
        "\"target\": \"SUMMARY | REPORT | CHART1 | CHART2 | CHART3 | CHART4\",\n"
        "\"description\": \"Brief explanation\",\n"
        "\"python_code\": \"Executable Python code as string\"\n"
        "}\n"
        "RULES:\n"
        "For SUMMARY or REPORT: set variable \"output_html\" with HTML.\n"
        "For CHART1-4: set variable \"output_fig\" with a Plotly figure.\n"
        "Data is in DataFrame \"DATA\".\n"
        "Use pd, px, go as needed."
    ),
    "data": None,
    "logs": [],
    "charts": [None, None, None, None],
    "summary": "",
    "report": "",
    "logging_enabled": True,
    "schema_text": "",
    "schema_description": "",
    "data_description": "",
    "playground_files": [],
    "playground_chat": [],
}


# ========== HELPER FUNCTIONS ==========
def now_ts():
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def render_logs_html():
    if not state["logs"]:
        return "<div class='log-empty'>No logs yet.</div>"
    parts = ["<div class='log-list'>"]
    for entry in state["logs"][-200:]:
        level = entry["level"].lower()
        ts = html.escape(entry["ts"])
        message = html.escape(entry["message"])
        details = html.escape(entry["details"]) if entry["details"] else ""
        details_html = (
            f"<div class='log-details'>{details}</div>" if details else ""
        )
        parts.append(
            "<div class='log-entry level-{}'>"
            "<div class='log-line'>"
            "<span class='log-ts'>{}</span>"
            "<span class='log-level'>{}</span>"
            "<span class='log-msg'>{}</span>"
            "</div>"
            "{}"
            "</div>".format(level, ts, html.escape(entry["level"]), message, details_html)
        )
    parts.append("</div>")
    return "".join(parts)


def add_log(level, message, details=""):
    if not state.get("logging_enabled", True):
        return render_logs_html()
    entry = {
        "ts": now_ts(),
        "level": str(level).upper(),
        "message": str(message),
        "details": str(details) if details else "",
    }
    state["logs"].append(entry)
    if len(state["logs"]) > 200:
        state["logs"].pop(0)
    return render_logs_html()


def calculate_tokens(text):
    return int(len(str(text).split()) * 1.3)


def safe_read_text(path, max_chars=60000):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            return handle.read(max_chars)
    except Exception:
        return ""


def extract_json(text):
    cleaned = text.strip()
    if "```" in cleaned:
        if "```json" in cleaned:
            cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
        else:
            cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def call_llm(messages, max_tokens=1000, temperature=0.0):
    payload = {
        "model": state["current_model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    response = requests.post(
        f"{API_URL}/v1/chat/completions", json=payload, timeout=60
    )
    if response.status_code != 200:
        raise RuntimeError(f"API error {response.status_code}")
    result = response.json()
    content = result["choices"][0]["message"]["content"]
    usage = result.get("usage", {})
    return content, usage


def build_analysis_context():
    parts = []
    if state["schema_text"]:
        parts.append("Schema:\n" + state["schema_text"][:4000])
    if state["schema_description"]:
        parts.append("Schema description:\n" + state["schema_description"])
    if state["data_description"]:
        parts.append("Data description:\n" + state["data_description"])
    return "\n\n".join(parts).strip()


def build_playground_context():
    if not state["playground_files"]:
        return ""
    blocks = []
    for f in state["playground_files"]:
        content = f["content"] or ""
        if len(content) > 4000:
            content = content[:4000] + "\n... (truncated)"
        blocks.append(f"FILE: {f['name']}\n{content}")
    return "\n\n".join(blocks)


def render_playground_files_html():
    files = state["playground_files"]
    if not files:
        return "<div class='file-empty'>No files loaded.</div>"
    items = []
    for f in files:
        size = len(f["content"] or "")
        items.append(
            "<div class='file-item'>"
            "<span class='file-name'>{}</span>"
            "<span class='file-size'>{} chars</span>"
            "</div>".format(html.escape(f["name"]), size)
        )
    return "<div class='file-list'>{}</div>".format("".join(items))


def get_summary_html():
    return state["summary"] if state["summary"] else DEFAULT_SUMMARY_HTML


def get_report_html():
    return state["report"] if state["report"] else DEFAULT_REPORT_HTML


# ========== API FUNCTIONS ==========
def load_models():
    try:
        response = requests.get(f"{API_URL}/v1/models", timeout=5)
        if response.status_code == 200:
            models = response.json()
            model_list = [m["id"] for m in models.get("data", [])]
            logs = add_log("SYSTEM", "Models loaded", f"{len(model_list)} models")
            status = "OK: models loaded"
            return (
                gr.update(choices=model_list, value=model_list[0] if model_list else None),
                logs,
                status,
            )
        logs = add_log("ERROR", "Failed to load models", f"Status {response.status_code}")
        return gr.update(choices=[]), logs, "Error: failed to load models"
    except Exception as exc:
        logs = add_log("ERROR", "Connection failed", str(exc))
        return gr.update(choices=[]), logs, f"Error: {str(exc)}"


def set_model(model_name):
    state["current_model"] = model_name or ""
    logs = add_log("SYSTEM", "Model selected", model_name or "None")
    status = f"Model set to: {model_name}" if model_name else "Model cleared"
    return logs, status


def set_system_prompt(prompt):
    state["system_prompt"] = prompt or ""
    logs = add_log("SYSTEM", "System prompt updated", f"{len(prompt or '')} chars")
    return logs, "System prompt updated"


def upload_schema(file, description):
    if file is None:
        return "", add_log("ERROR", "No schema file"), "Error: no schema file"
    text = safe_read_text(file.name)
    state["schema_text"] = text
    state["schema_description"] = description or ""
    preview = text[:4000]
    if len(text) > 4000:
        preview += "\n... (truncated)"
    logs = add_log("SYSTEM", "Schema loaded", f"{len(text)} chars")
    return preview, logs, f"Schema loaded ({len(text)} chars)"


def upload_data(file, description):
    if file is None:
        return None, "", add_log("ERROR", "No data file"), "Error: no data file"
    try:
        state["data"] = pd.read_csv(file.name)
        state["data_description"] = description or ""
        rows, cols = state["data"].shape
        preview_df = state["data"].head(50)
        buffer_text = state["data"].head(20).to_csv(index=False)
        logs = add_log("SYSTEM", "Data loaded", f"{rows} rows x {cols} cols")
        return preview_df, buffer_text, logs, f"Loaded {rows} rows x {cols} cols"
    except Exception as exc:
        logs = add_log("ERROR", "Data load failed", str(exc))
        return None, "", logs, f"Error: {str(exc)}"


def execute_llm(command):
    if not state["current_model"]:
        logs = add_log("ERROR", "No model selected")
        return (
            state["charts"][0],
            state["charts"][1],
            state["charts"][2],
            state["charts"][3],
            get_summary_html(),
            get_report_html(),
            logs,
            "Error: select model first",
        )
    if state["data"] is None:
        logs = add_log("ERROR", "No data loaded")
        return (
            state["charts"][0],
            state["charts"][1],
            state["charts"][2],
            state["charts"][3],
            get_summary_html(),
            get_report_html(),
            logs,
            "Error: load data first",
        )

    add_log("USER", "Request", command[:200])
    start_time = time.time()

    context = build_analysis_context()
    messages = [{"role": "system", "content": state["system_prompt"]}]
    if context:
        messages.append({"role": "system", "content": "Context:\n" + context})
    messages.append({"role": "user", "content": command})

    prompt_tokens = calculate_tokens(state["system_prompt"] + command + context)
    add_log("TOKENS", "Prompt tokens", f"{prompt_tokens}")

    try:
        add_log("SYSTEM", "Sending to LLM")
        ai_response, usage = call_llm(messages, max_tokens=1000, temperature=0.0)
        add_log("TIME", "Request done", f"{time.time() - start_time:.2f}s")
        add_log("AI", "Response received", ai_response[:200])
        if usage:
            add_log("TOKENS", "Usage", f"Total: {usage.get('total_tokens', 0)}")

        parsed = extract_json(ai_response)
        add_log("SYSTEM", "Parsed", f"Target: {parsed.get('target')}")

        exec_globals = {
            "DATA": state["data"],
            "pd": pd,
            "px": px,
            "go": go,
            "output_html": None,
            "output_fig": None,
        }

        python_code = parsed.get("python_code", "")
        if not python_code:
            logs = add_log("ERROR", "No python_code returned")
            return (
                state["charts"][0],
                state["charts"][1],
                state["charts"][2],
                state["charts"][3],
                get_summary_html(),
                get_report_html(),
                logs,
                "Error: no python_code returned",
            )

        exec(python_code, exec_globals)
        add_log("TIME", "Executed", f"{time.time() - start_time:.2f}s total")

        target = str(parsed.get("target", "")).upper()
        description = parsed.get("description", "")

        if target in ["SUMMARY", "REPORT"]:
            if exec_globals["output_html"]:
                if target == "SUMMARY":
                    state["summary"] = exec_globals["output_html"]
                    add_log("SYSTEM", "Summary created", description)
                    status = f"OK: Summary - {description}"
                else:
                    state["report"] = exec_globals["output_html"]
                    add_log("SYSTEM", "Report created", description)
                    status = f"OK: Report - {description}"
            else:
                status = f"Error: no output_html for {target}"
        elif target.startswith("CHART"):
            idx = int(target[-1]) - 1
            if exec_globals["output_fig"]:
                state["charts"][idx] = exec_globals["output_fig"]
                add_log("SYSTEM", f"Chart {idx + 1} created", description)
                status = f"OK: Chart {idx + 1} - {description}"
            else:
                status = f"Error: no chart {idx + 1}"
        else:
            status = f"OK: {description}" if description else "OK"

        return (
            state["charts"][0],
            state["charts"][1],
            state["charts"][2],
            state["charts"][3],
            get_summary_html(),
            get_report_html(),
            render_logs_html(),
            status,
        )
    except Exception as exc:
        logs = add_log("ERROR", "Request failed", str(exc))
        return (
            state["charts"][0],
            state["charts"][1],
            state["charts"][2],
            state["charts"][3],
            get_summary_html(),
            get_report_html(),
            logs,
            f"Error: {str(exc)}",
        )


def reset_all():
    state["charts"] = [None, None, None, None]
    state["summary"] = ""
    state["report"] = ""
    logs = add_log("SYSTEM", "Reset analytics")
    return None, None, None, None, get_summary_html(), get_report_html(), logs, "Reset done"


def clear_logs():
    state["logs"] = []
    return render_logs_html(), "Logs cleared"


def toggle_logging(enabled):
    if enabled:
        state["logging_enabled"] = True
        logs = add_log("SYSTEM", "Logging enabled")
        return logs, "Logging enabled"
    add_log("SYSTEM", "Logging paused")
    state["logging_enabled"] = False
    return render_logs_html(), "Logging paused"


def test_ai():
    if not state["current_model"]:
        logs = add_log("ERROR", "No model selected")
        return logs, "Error: select model first"
    try:
        start_time = time.time()
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say hi in one short sentence."},
        ]
        ai_response, usage = call_llm(messages, max_tokens=60, temperature=0.0)
        add_log("AI", "Test response", ai_response[:120])
        if usage:
            add_log("TOKENS", "Usage", f"Total: {usage.get('total_tokens', 0)}")
        elapsed = time.time() - start_time
        return render_logs_html(), f"OK: Test completed in {elapsed:.2f}s"
    except Exception as exc:
        logs = add_log("ERROR", "Test failed", str(exc))
        return logs, f"Error: {str(exc)}"


def upload_playground_files(files):
    if not files:
        state["playground_files"] = []
        logs = add_log("SYSTEM", "Playground files cleared")
        return render_playground_files_html(), logs, "Playground files cleared"

    entries = []
    for f in files:
        content = safe_read_text(f.name, max_chars=60000)
        entries.append({"name": os.path.basename(f.name), "content": content})

    state["playground_files"] = entries
    logs = add_log("SYSTEM", "Playground files loaded", f"{len(entries)} files")
    return render_playground_files_html(), logs, f"{len(entries)} files loaded"


def clear_playground():
    state["playground_chat"] = []
    state["playground_files"] = []
    logs = add_log("SYSTEM", "Playground cleared")
    return [], render_playground_files_html(), None, logs, "Playground cleared"


def playground_send(message, chat_history, prompt):
    chat_history = chat_history or []
    text = (message or "").strip()
    if not text:
        return chat_history, "", render_logs_html(), "Enter a message"
    if not state["current_model"]:
        logs = add_log("ERROR", "No model selected")
        return chat_history, "", logs, "Error: select model first"

    add_log("USER", "Playground message", text[:200])
    system_prompt = (prompt or "").strip() or DEFAULT_PLAYGROUND_PROMPT
    context = build_playground_context()
    if context:
        system_prompt = system_prompt + "\n\nFILES:\n" + context

    messages = [{"role": "system", "content": system_prompt}]
    for user_msg, assistant_msg in chat_history:
        messages.append({"role": "user", "content": user_msg})
        messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({"role": "user", "content": text})

    try:
        start_time = time.time()
        ai_response, usage = call_llm(messages, max_tokens=800, temperature=0.2)
        chat_history.append((text, ai_response))
        state["playground_chat"] = chat_history
        add_log("AI", "Playground response", ai_response[:200])
        if usage:
            add_log("TOKENS", "Usage", f"Total: {usage.get('total_tokens', 0)}")
        elapsed = time.time() - start_time
        return chat_history, "", render_logs_html(), f"OK: Playground in {elapsed:.2f}s"
    except Exception as exc:
        logs = add_log("ERROR", "Playground failed", str(exc))
        return chat_history, "", logs, f"Error: {str(exc)}"


# Pre-populate logs
add_log("SYSTEM", "UI ready")


# ========== CUSTOM CSS ==========
custom_css = """
@import url("https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700&family=Source+Sans+3:wght@400;600;700&display=swap");

:root {
    --bg-1: #f4f6fb;
    --bg-2: #fdfcf9;
    --card: #ffffff;
    --text: #1f2937;
    --muted: #6b7280;
    --border: #e5e7eb;
    --accent: #2563eb;
    --shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
}

.gradio-container {
    background: radial-gradient(circle at 15% 15%, #eef6ff 0%, #f4f6fb 45%, #fdfcf9 100%) !important;
    font-family: "Manrope", "Source Sans 3", sans-serif !important;
    color: var(--text) !important;
}

body {
    background: #f4f6fb !important;
    color: var(--text) !important;
}

.page-wrap {
    max-width: 1200px;
    margin: 0 auto;
}

.hero {
    background: linear-gradient(120deg, #ffffff 0%, #f7fafc 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    box-shadow: var(--shadow);
    margin-bottom: 18px;
    animation: fadeSlide 0.4s ease;
}

.hero h1 {
    margin: 0;
    font-size: 2rem;
    font-weight: 700;
    color: var(--text);
}

.hero p {
    margin: 6px 0 0;
    color: var(--muted);
    font-size: 0.98rem;
}

.section-card {
    background: var(--card);
    border-radius: 14px;
    border: 1px solid var(--border);
    border-left-width: 6px;
    box-shadow: var(--shadow);
    margin-bottom: 18px;
    overflow: hidden;
    animation: fadeSlide 0.45s ease;
}

.section-card .label-wrap {
    list-style: none;
    padding: 14px 18px !important;
    font-weight: 700 !important;
    font-size: 1.05rem !important;
    cursor: pointer !important;
    background: #ffffff !important;
    color: var(--text) !important;
    border-radius: 12px;
}

.section-card .label-wrap.open {
    border-bottom: 1px solid var(--border) !important;
    background: #f8fafc !important;
}

.section-content {
    padding: 14px 18px 18px;
}

.section-title {
    font-size: 1.1rem;
    font-weight: 700;
    margin-bottom: 4px;
}

.section-subtitle {
    color: var(--muted);
    font-size: 0.95rem;
    margin-bottom: 12px;
}

.section-orange { border-left-color: #f59e0b; }
.section-blue { border-left-color: #3b82f6; }
.section-green { border-left-color: #22c55e; }
.section-indigo { border-left-color: #6366f1; }
.section-pink { border-left-color: #ec4899; }
.section-cyan { border-left-color: #06b6d4; }

input, textarea, select, .input-box {
    background: #ffffff !important;
    border: 1px solid #d1d5db !important;
    border-radius: 10px !important;
    color: var(--text) !important;
    padding: 10px 12px !important;
}

input:focus, textarea:focus, select:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.15) !important;
}

button[variant="primary"], .btn-primary, button.primary, .primary {
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

button[variant="secondary"], .btn-secondary, button.secondary, .secondary {
    background: #f3f4f6 !important;
    color: #111827 !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}

button:hover {
    filter: brightness(0.98);
}

.empty-state {
    background: #f8fafc;
    border: 1px dashed #e5e7eb;
    padding: 12px;
    border-radius: 10px;
    color: var(--muted);
}

.log-panel {
    background: #f8fafc;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 10px;
    max-height: 320px;
    overflow-y: auto;
    font-family: "Source Sans 3", monospace;
    font-size: 0.9rem;
}

.log-entry {
    background: #ffffff;
    border: 1px solid #eef2f7;
    border-left: 4px solid #94a3b8;
    border-radius: 8px;
    padding: 6px 10px;
    margin-bottom: 8px;
}

.log-entry.level-error { border-left-color: #ef4444; background: #fef2f2; }
.log-entry.level-system { border-left-color: #3b82f6; }
.log-entry.level-user { border-left-color: #f59e0b; }
.log-entry.level-ai { border-left-color: #22c55e; }
.log-entry.level-tokens { border-left-color: #8b5cf6; }
.log-entry.level-time { border-left-color: #14b8a6; }

.log-line {
    display: flex;
    gap: 10px;
    align-items: center;
    flex-wrap: wrap;
}

.log-ts {
    font-size: 0.8rem;
    color: #64748b;
}

.log-level {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    color: #1f2937;
    background: #e5e7eb;
    padding: 2px 6px;
    border-radius: 999px;
}

.log-msg {
    font-weight: 600;
    color: #1f2937;
}

.log-details {
    color: #475569;
    font-size: 0.88rem;
    margin-top: 4px;
}

.file-panel {
    background: #f0f9ff;
    border: 2px dashed #38bdf8;
    border-radius: 12px;
    padding: 12px;
}

.file-list {
    display: grid;
    gap: 8px;
}

.file-item {
    display: flex;
    justify-content: space-between;
    background: #ffffff;
    border: 1px solid #e0f2fe;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 0.9rem;
}

.file-name { font-weight: 600; color: #0f172a; }
.file-size { color: #64748b; font-size: 0.85rem; }

.chat-panel {
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    overflow: hidden;
}

.dataframe, .table {
    border: 1px solid #e5e7eb !important;
    border-radius: 12px !important;
    overflow: hidden !important;
}

.dataframe thead tr {
    background: #f1f5f9 !important;
}

.status-box textarea {
    background: #ecfdf3 !important;
    border: 1px solid #bbf7d0 !important;
    color: #14532d !important;
    font-weight: 600 !important;
}

@keyframes fadeSlide {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}
"""


# ========== GRADIO INTERFACE ==========
with gr.Blocks(css=custom_css, title="GenAI Analytics Console", theme=gr.themes.Base()) as demo:
    gr.HTML(
        """
        <div class="hero">
            <h1>GenAI Analytics Console</h1>
            <p>Lightweight dashboard for models, datasets, analytics, reports, and practice.</p>
        </div>
        """
    )

    with gr.Column(elem_classes="page-wrap"):
        # 1. AI Backend
        with gr.Accordion(
            "1. AI Backend",
            open=False,
            elem_classes=["section-card", "section-orange"],
        ):
            with gr.Column(elem_classes="section-content"):
                gr.Markdown("Models, prompts, and connection checks.")
                with gr.Row():
                    model_dropdown = gr.Dropdown(
                        label="Select Model",
                        choices=[],
                        interactive=True,
                    )
                    load_model_btn = gr.Button("Load Models", variant="primary")
                    test_model_btn = gr.Button("Test AI", variant="secondary")

                system_prompt_box = gr.Textbox(
                    label="System Prompt",
                    value=state["system_prompt"],
                    lines=8,
                    max_lines=16,
                )
                set_prompt_btn = gr.Button("Update System Prompt", variant="secondary")
                status_box = gr.Textbox(
                    label="Status",
                    interactive=False,
                    elem_classes="status-box",
                )

        # 2. Data and Schema
        with gr.Accordion(
            "2. Data & Schema",
            open=False,
            elem_classes=["section-card", "section-blue"],
        ):
            with gr.Column(elem_classes="section-content"):
                gr.Markdown("Upload schema and data with short descriptions.")
                with gr.Row():
                    with gr.Column():
                        schema_file = gr.File(
                            label="Schema File (.sql, .txt)",
                            file_types=[".sql", ".txt"],
                        )
                        schema_desc = gr.Textbox(
                            label="Schema Description",
                            lines=2,
                            placeholder="Describe what this schema represents.",
                        )
                        schema_box = gr.Textbox(
                            label="Schema Context",
                            lines=8,
                            interactive=False,
                        )
                        schema_load_btn = gr.Button("Load Schema", variant="secondary")
                    with gr.Column():
                        data_file = gr.File(
                            label="CSV Data File",
                            file_types=[".csv"],
                        )
                        data_desc = gr.Textbox(
                            label="Data Description",
                            lines=2,
                            placeholder="Describe this dataset.",
                        )
                        data_buffer = gr.Textbox(
                            label="Parsed Data Preview",
                            lines=8,
                            interactive=False,
                        )
                        data_load_btn = gr.Button("Load CSV", variant="secondary")

        # 3. Table View
        with gr.Accordion(
            "3. Table View",
            open=False,
            elem_classes=["section-card", "section-green"],
        ):
            with gr.Column(elem_classes="section-content"):
                gr.Markdown("Preview of the uploaded dataset.")
                data_table = gr.Dataframe(label="Data", interactive=False)

        # 4. Generative Analytics
        with gr.Accordion(
            "4. Generative Analytics",
            open=False,
            elem_classes=["section-card", "section-indigo"],
        ):
            with gr.Column(elem_classes="section-content"):
                gr.Markdown("Summaries and charts created by the model.")
                summary_html = gr.HTML(value=get_summary_html())
                with gr.Row():
                    charts_btn = gr.Button("Create Charts", variant="primary")
                    summary_btn = gr.Button("Generate Summary", variant="primary")
                    reset_btn = gr.Button("Reset All", variant="secondary")
                with gr.Row():
                    chart1 = gr.Plot(label="Chart 1")
                    chart2 = gr.Plot(label="Chart 2")
                with gr.Row():
                    chart3 = gr.Plot(label="Chart 3")
                    chart4 = gr.Plot(label="Chart 4")

        # 5. Generative Report
        with gr.Accordion(
            "5. Generative Report",
            open=False,
            elem_classes=["section-card", "section-green"],
        ):
            with gr.Column(elem_classes="section-content"):
                gr.Markdown("Executive style narrative and findings.")
                report_html = gr.HTML(value=get_report_html())
                report_btn = gr.Button("Generate Report", variant="primary")

        # 6. Chat History
        with gr.Accordion(
            "6. Chat History",
            open=False,
            elem_classes=["section-card", "section-pink"],
        ):
            with gr.Column(elem_classes="section-content"):
                gr.Markdown("Structured logging for model activity.")
                with gr.Row():
                    logging_toggle = gr.Checkbox(label="Enable Logging", value=True)
                    clear_logs_btn = gr.Button("Clear Logs", variant="secondary")
                logs_html = gr.HTML(value=render_logs_html(), elem_classes="log-panel")

        # 7. Playground
        with gr.Accordion(
            "7. Playground",
            open=False,
            elem_classes=["section-card", "section-cyan"],
        ):
            with gr.Column(elem_classes="section-content"):
                gr.Markdown("Practice chat with optional file context.")
                playground_prompt = gr.Textbox(
                    label="Playground System Prompt",
                    value=DEFAULT_PLAYGROUND_PROMPT,
                    lines=3,
                )
                playground_files = gr.File(
                    label="Upload Files for Practice",
                    file_types=[".txt", ".csv", ".json", ".sql"],
                    file_count="multiple",
                )
                playground_files_list = gr.HTML(
                    value=render_playground_files_html(),
                    elem_classes="file-panel",
                )
                playground_chatbot = gr.Chatbot(
                    label="Playground Chat",
                    height=260,
                    elem_classes="chat-panel",
                )
                with gr.Row():
                    playground_input = gr.Textbox(
                        label="Message",
                        lines=1,
                        placeholder="Type your message and press Enter or Send.",
                    )
                    playground_send_btn = gr.Button("Send", variant="primary")
                clear_playground_btn = gr.Button("Clear Playground", variant="secondary")

    # Event Handlers
    load_model_btn.click(
        fn=load_models,
        outputs=[model_dropdown, logs_html, status_box],
    )

    model_dropdown.change(
        fn=set_model,
        inputs=[model_dropdown],
        outputs=[logs_html, status_box],
    )

    set_prompt_btn.click(
        fn=set_system_prompt,
        inputs=[system_prompt_box],
        outputs=[logs_html, status_box],
    )

    test_model_btn.click(
        fn=test_ai,
        outputs=[logs_html, status_box],
    )

    schema_load_btn.click(
        fn=upload_schema,
        inputs=[schema_file, schema_desc],
        outputs=[schema_box, logs_html, status_box],
    )

    data_load_btn.click(
        fn=upload_data,
        inputs=[data_file, data_desc],
        outputs=[data_table, data_buffer, logs_html, status_box],
    )

    charts_btn.click(
        fn=lambda: execute_llm("Create four charts that summarize the dataset."),
        outputs=[
            chart1,
            chart2,
            chart3,
            chart4,
            summary_html,
            report_html,
            logs_html,
            status_box,
        ],
    )

    summary_btn.click(
        fn=lambda: execute_llm("Generate a concise summary of the dataset."),
        outputs=[
            chart1,
            chart2,
            chart3,
            chart4,
            summary_html,
            report_html,
            logs_html,
            status_box,
        ],
    )

    report_btn.click(
        fn=lambda: execute_llm("Generate an executive report with key insights and risks."),
        outputs=[
            chart1,
            chart2,
            chart3,
            chart4,
            summary_html,
            report_html,
            logs_html,
            status_box,
        ],
    )

    reset_btn.click(
        fn=reset_all,
        outputs=[
            chart1,
            chart2,
            chart3,
            chart4,
            summary_html,
            report_html,
            logs_html,
            status_box,
        ],
    )

    logging_toggle.change(
        fn=toggle_logging,
        inputs=[logging_toggle],
        outputs=[logs_html, status_box],
    )

    clear_logs_btn.click(
        fn=clear_logs,
        outputs=[logs_html, status_box],
    )

    playground_files.change(
        fn=upload_playground_files,
        inputs=[playground_files],
        outputs=[playground_files_list, logs_html, status_box],
    )

    playground_send_btn.click(
        fn=playground_send,
        inputs=[playground_input, playground_chatbot, playground_prompt],
        outputs=[playground_chatbot, playground_input, logs_html, status_box],
    )

    playground_input.submit(
        fn=playground_send,
        inputs=[playground_input, playground_chatbot, playground_prompt],
        outputs=[playground_chatbot, playground_input, logs_html, status_box],
    )

    clear_playground_btn.click(
        fn=clear_playground,
        outputs=[
            playground_chatbot,
            playground_files_list,
            playground_files,
            logs_html,
            status_box,
        ],
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=8502,
        share=False,
        show_error=True,
    )
.gradio-container .wrap,
.gradio-container .wrap-inner,
.gradio-container .secondary-wrap,
.gradio-container .container,
.gradio-container .input-container,
.gradio-container .form,
.gradio-container .block,
.gradio-container .gr-box {
    background: #ffffff !important;
    color: var(--text) !important;
}
