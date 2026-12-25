"""Demo page for the QMS copilot. It only shows forms and calls the API."""

import base64
import calendar
import os
import re
from html import escape
from pathlib import Path

import requests
import streamlit as st

HERE = Path(__file__).parent
ROBOT = base64.b64encode((HERE / "assets" / "robot.png").read_bytes()).decode()
API_URL = os.getenv("QMS_API_URL", "https://qms-copilot-y76a.onrender.com")
QUESTIONS = {
    "Zinc bath": "What is the operating temperature of the zinc bath?",
    "Flux": "What is the flux solution temperature?",
    "Annual leave": "How many days of annual leave does an operator get?",
}
FINDINGS = {
    "Calibration": "The calibration of the thickness gauge had expired.",
    "Old procedure": "An obsolete revision of the work instruction was in use at the zinc bath.",
    "Training": "No training record was available for one operator.",
}
GRADE_COLORS = {"major": "red", "minor": "amber", "OFI": "green"}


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


# Step 3: one function per tab, form on the left and result on the right
def question_tab() -> None:
    left, right = st.columns(2, gap="large")
    with left:
        text = text_form("question", "Your question", "Ask", QUESTIONS, 500)
    with right:
        if not text:
            robot_says("<p>Ask me about a plant procedure. I only read the current revisions.</p>")
        elif result := call_api("/docs/ask", {"text": text}):
            if not result["found"]:
                robot_says('<p class="main">Not found in the current procedures.</p>')
                return
            answer = re.sub(r"\s*[\[【][^\]】]*_rev\d+_s\d+[\]】]", "", result["answer"])
            robot_says(f'<p class="main">{escape(answer)}</p>', *map(source_stamp, result["sources"]))
            if not result["sources_ok"]:
                st.warning("The source could not be confirmed. Check the procedure before you use this answer.")


def finding_tab() -> None:
    left, right = st.columns(2, gap="large")
    with left:
        text = text_form("finding", "Audit finding", "Suggest clause and grade", FINDINGS, 2000)
    with right:
        if not text:
            robot_says("<p>Give me an audit finding. I suggest the ISO 9001 clause and the grade.</p>")
        elif result := call_api("/findings/classify", {"text": text}):
            robot_says(
                f'<p>ISO 9001 clause</p><p class="main">{escape(result["clause"])}</p>',
                stamp(result["grade"], GRADE_COLORS.get(result["grade"], "amber")),
                "<p>An auditor decides the final clause and grade.</p>",
            )


def risk_tab() -> None:
    left, right = st.columns([5, 4], gap="medium")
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


# Step 4: the page
st.set_page_config(page_title="QMS Copilot", layout="wide")
st.html(HERE / "style.css")
st.image(HERE / "assets" / "banner.gif", width="stretch")
st.write("Find the current procedure, sort audit findings and pick which batch to check first.")

tabs = st.tabs(["Procedures", "Audit findings", "Batch risk"])
for tab, show in zip(tabs, [question_tab, finding_tab, risk_tab]):
    with tab:
        show()

st.caption(
    "The plant and all data are fictional. Do not enter real company data. "
    "[Code and evaluation on GitHub](https://github.com/fbrynmghni/qms-copilot)"
)
