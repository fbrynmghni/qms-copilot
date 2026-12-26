"""Demo page for the QMS copilot. It only shows forms and calls the API."""

import base64
import calendar
import csv
import os
import re
from html import escape
from pathlib import Path

import requests
import streamlit as st

HERE = Path(__file__).parent
ROBOT = base64.b64encode((HERE / "assets" / "robot.png").read_bytes()).decode()
REGISTER = HERE.parents[2] / "data" / "documents" / "doc_register.csv"
API_URL = os.getenv("QMS_API_URL", "https://qms-copilot-y76a.onrender.com")
QUESTIONS = {
    "Zinc bath": "What is the operating temperature of the zinc bath?",
    "Flux": "What is the flux solution temperature?",
    "Thermometers": "How often are bath thermometers calibrated?",
    "Late CAPA": "Within how many days must a corrective action be completed?",
    "Bahasa Indonesia": "Berapa suhu operasi zinc bath yang diizinkan?",
    "Annual leave": "How many days of annual leave does an operator get?",
}
FINDINGS = {
    "Calibration": "The calibration of the thickness gauge had expired.",
    "Old procedure": "An obsolete revision of the work instruction was in use at the zinc bath.",
    "Training": "No training record was available for one operator.",
    "Supplier": "The supplier evaluation of the zinc vendor was not done this year.",
    "Hold tag": "Nonconforming items were stored without a red hold tag.",
}
GRADE_COLORS = {"major": "red", "minor": "amber", "OFI": "green"}
# Test results from docs/EVALUATION_LOG.md
RESULTS = {
    "35/35": "test questions answered right, all with a source",
    "0": "test answers from an obsolete revision",
    "35/52": "major findings caught, up from 24 before tuning",
    "73%": "of rework caught by checking 29% of batches",
}
STEPS = {
    "1. Search": "I look only in revisions that are in force.",
    "2. Answer": "An LLM answers from the text I found.",
    "3. Check": "I confirm that the source it names is real.",
}
GRADES = {
    "major": "The system fails or a requirement is not met at all.",
    "minor": "A single lapse. The system still works.",
    "OFI": "No violation, but there is a way to improve.",
}
CLAUSES = {
    "6.1": "Risks and opportunities", "7.1.4": "Work environment", "7.1.5": "Measuring equipment",
    "7.2": "Competence", "7.5": "Documents and records", "8.4": "Suppliers",
    "8.5.1": "Production control", "8.5.2": "Traceability", "8.7": "Nonconforming output",
    "9.1.1": "Monitoring and analysis", "9.2": "Internal audit", "10.2": "Corrective action",
}
# What to control, the limit, and the procedure it comes from. A test checks these against the documents.
LIMITS = [
    ("Zinc bath", "445 to 450 degrees Celsius", "WI-PRD-004_rev3"),
    ("Immersion", "at least 60 seconds", "WI-PRD-005_rev2"),
    ("Withdrawal", "maximum speed of 1.7 metres per minute", "WI-PRD-005_rev2"),
    ("Flux", "60 to 70 degrees Celsius", "WI-PRD-001_rev2"),
    ("Pickling acid", "12 to 16 percent", "WI-PRD-001_rev2"),
]


# Step 1: one place that talks to the API
def call_api(path: str, payload: dict) -> dict | None:
    """Send data to the API. Show a clear message and return None if it fails."""
    try:
        with st.spinner("Working on it. The first request can take a minute."):
            response = requests.post(f"{API_URL}{path}", json=payload, timeout=120)
    except requests.RequestException:
        st.error("The service is not reachable. Wait a minute, then try again.")
        return None
    if response.status_code == 422:
        st.error("Some input was not accepted. Check the values and try again.")
        return None
    if not response.ok:
        st.error("The service could not answer right now. Try again later.")
        return None
    return response.json()


# Step 2: small pieces that the tabs share
def text_form(key: str, label: str, button: str, examples: dict, max_chars: int) -> str | None:
    """Example buttons above a text box. Return the text when the form is sent."""
    st.session_state.setdefault(key, next(iter(examples.values())))

    def use_example() -> None:
        if choice := st.session_state[f"{key}_example"]:
            st.session_state[key] = examples[choice]

    st.pills("Examples", list(examples), key=f"{key}_example", on_change=use_example)
    with st.form(f"{key}_form"):
        text = st.text_area(label, key=key, max_chars=max_chars, height=110)
        return text if st.form_submit_button(button, type="primary") else None


def robot_says(*parts: str) -> None:
    """Show HTML parts in the speech bubble. Text from the API must go through escape() first."""
    st.html(f"""<div class="robot"><img src="data:image/png;base64,{ROBOT}" alt="">
        <div class="bubble">{"".join(parts)}</div></div>""")


def stamp(text: str, color: str) -> str:
    return f'<span class="stamp {color}">{escape(text)}</span>'


def panel(title: str, rows: dict[str, str], columns: int = 1) -> None:
    """A titled list that stretches to the bottom of its column."""
    items = "".join(f"<li><b>{escape(name)}</b><span>{escape(text)}</span></li>" for name, text in rows.items())
    st.html(f'<div class="panel grow"><h4>{escape(title)}</h4><ul class="cols{columns}">{items}</ul></div>')


def current_documents() -> dict[str, str]:
    """Number, title and revision of every document that is in force."""
    with REGISTER.open(encoding="utf-8", newline="") as file:
        return {
            row["doc_id"]: f"{row['title']}, rev {row['revision']}"
            for row in csv.DictReader(file) if row["status"] == "current"
        }


def source_stamp(source: str) -> str:
    """Turn an id such as WI-PRD-004_rev3_s2 into a readable stamp."""
    document, revision, section = re.fullmatch(r"(.+)_rev(\d+)_s(\d+)", source).groups()
    return stamp(f"{document}, section {section}, revision {revision} (current)", "green")


def score_bar(score: float, limit: float) -> str:
    """A bar from 0 to 1 with a mark at the limit."""
    color = "#D8493A" if score >= limit else "#3F8F4A"
    return f"""<div class="score">
        <div class="fill" style="width:{score:.0%};background:{color}"></div><div class="blocks"></div>
        <div class="limit" style="left:{limit:.1%}"><span>Limit {limit}</span></div></div>"""


# Step 3: one function per tab, form on the left, result and reference list on the right
def show_answer(result: dict) -> None:
    if not result["found"]:
        robot_says('<p class="main">Not found in the current procedures.</p><p>Tidak ada di prosedur yang berlaku.</p>')
        return
    answer = re.sub(r"\s*[\[【][^\]】]*_rev\d+_s\d+[\]】]", "", result["answer"])
    robot_says(f'<p class="main">{escape(answer)}</p>', *map(source_stamp, result["sources"]))
    if not result["sources_ok"]:
        st.warning("The source could not be confirmed. Check the procedure before you use this answer.")


def question_tab() -> None:
    left, right = st.columns([4, 5], gap="small")
    with left:
        text = text_form("question", "Your question", "Ask", QUESTIONS, 500)
        panel("How I answer", STEPS)
    with right:
        if not text:
            robot_says("<p>Ask me about a plant procedure, in English or Indonesian. I only read the current revisions.</p>")
        elif result := call_api("/docs/ask", {"text": text}):
            show_answer(result)
        documents = current_documents()
        panel(f"{len(documents)} current documents I can read", documents, columns=2)


def finding_tab() -> None:
    left, right = st.columns([4, 5], gap="small")
    with left:
        text = text_form("finding", "Audit finding", "Suggest clause and grade", FINDINGS, 2000)
        panel("What the grades mean", GRADES)
    with right:
        if not text:
            robot_says("<p>Give me an audit finding. I suggest the ISO 9001 clause and the grade.</p>")
        elif result := call_api("/findings/classify", {"text": text}):
            robot_says(
                f'<p>ISO 9001 clause</p><p class="main">{escape(result["clause"])}</p>',
                stamp(result["grade"], GRADE_COLORS.get(result["grade"], "amber")),
                "<p>An auditor decides the final clause and grade.</p>",
            )
        panel("ISO 9001 clauses I know", CLAUSES, columns=2)


def risk_tab() -> None:
    left, right = st.columns([4, 5], gap="small")
    with left, st.form("risk"):
        steel, bath = st.columns(2)
        batch = {
            "product_type": steel.selectbox("Product type", ["structural", "plate", "pipe", "fastener"]),
            "steel_thickness_mm": steel.number_input("Steel thickness (mm)", 0.5, 100.0, 6.0),
            "steel_si_pct": steel.number_input("Silicon in steel (%)", 0.0, 1.0, 0.03, format="%.3f"),
            "surface_area_m2": steel.number_input("Surface area (m²)", 0.01, 1000.0, 4.0),
            "bath_temp_c": bath.number_input("Zinc bath temperature (°C)", 420.0, 500.0, 447.5),
            "immersion_time_s": bath.number_input("Immersion time (s)", 10, 1800, 150),
            "withdrawal_speed_m_min": bath.number_input("Withdrawal speed (m/min)", 0.1, 10.0, 1.5),
            "month": bath.selectbox("Month", range(1, 13), index=5, format_func=lambda m: calendar.month_name[m]),
        }
        submitted = st.form_submit_button("Score this batch", type="primary")
    with right:
        if not submitted:
            robot_says("<p>Give me the process settings. I tell you if this batch should be checked first.</p>")
        elif result := call_api("/risk/score", batch):
            if result["check_first"]:
                message = '<p class="main">Check this batch first</p>'
            else:
                message = '<p class="main">No early check needed</p><p>Normal inspection still applies.</p>'
            robot_says(
                message, score_bar(result["rework_score"], result["threshold"]),
                f"<p>Score {result['rework_score']}. It ranks batches and is not a probability.</p>",
            )
        panel("Limits in the current procedures", {
            name: f"{limit} ({source.replace('_rev', ', rev ')})" for name, limit, source in LIMITS
        })


# Step 4: the page
st.set_page_config(page_title="QMS Copilot", layout="wide")
st.html(HERE / "style.css")
st.write("Find the current procedure, sort audit findings and pick which batch to check first.")
banner, results = st.columns([5, 3], gap="small")
banner.image(HERE / "assets" / "banner.gif", width="stretch")
tiles = "".join(f"<div><b>{value}</b><span>{text}</span></div>" for value, text in RESULTS.items())
results.html(f'<div class="tiles grow">{tiles}</div>')

tabs = st.tabs(["Procedures", "Audit findings", "Batch risk"])
for tab, show in zip(tabs, [question_tab, finding_tab, risk_tab]):
    with tab:
        show()

st.caption(
    "The plant and all data are fictional. The results were measured on test data with a local LLM. Do not enter real company data. "
    "[Code and evaluation on GitHub](https://github.com/fbrynmghni/qms-copilot)"
)
