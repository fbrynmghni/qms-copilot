"""Demo page for the QMS copilot. It only shows forms and calls the API."""

import os

import requests
import streamlit as st

API_URL = os.getenv("QMS_API_URL", "https://qms-copilot-y76a.onrender.com")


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


# Step 2: one function per tab
def question_tab() -> None:
    with st.form("question"):
        text = st.text_input(
            "Ask about a plant procedure", "What is the operating temperature of the zinc bath?", max_chars=500,
        )
        submitted = st.form_submit_button("Ask")
    if submitted and (result := call_api("/docs/ask", {"text": text})):
        if not result["found"]:
            st.info("Not found in the current procedures.")
            return
        st.write(result["answer"])
        if result["sources_ok"]:
            st.caption("Source: " + ", ".join(result["sources"]))
        else:
            st.warning("The source could not be confirmed. Check the procedure before you use this answer.")


def finding_tab() -> None:
    with st.form("finding"):
        text = st.text_area(
            "Audit finding", "The calibration of the thickness gauge had expired.", max_chars=2000,
        )
        submitted = st.form_submit_button("Suggest clause and grade")
    if submitted and (result := call_api("/findings/classify", {"text": text})):
        st.write(f"**ISO 9001 clause:** {result['clause']}")
        st.write(f"**Grade:** {result['grade']}")
        st.caption("A suggestion only. An auditor decides the final clause and grade.")


def risk_tab() -> None:
    with st.form("risk"):
        left, right = st.columns(2)
        batch = {
            "product_type": left.selectbox("Product type", ["structural", "plate", "pipe", "fastener"]),
            "steel_thickness_mm": left.number_input("Steel thickness (mm)", 0.5, 100.0, 6.0),
            "steel_si_pct": left.number_input("Silicon in steel (%)", 0.0, 1.0, 0.03, format="%.3f"),
            "surface_area_m2": left.number_input("Surface area (m²)", 0.01, 1000.0, 4.0),
            "bath_temp_c": right.number_input("Zinc bath temperature (°C)", 420.0, 500.0, 447.5),
            "immersion_time_s": right.number_input("Immersion time (s)", 10, 1800, 150),
            "withdrawal_speed_m_min": right.number_input("Withdrawal speed (m/min)", 0.1, 10.0, 1.5),
            "month": right.number_input("Month", 1, 12, 6),
        }
        submitted = st.form_submit_button("Score this batch")
    if submitted and (result := call_api("/risk/score", batch)):
        if result["check_first"]:
            st.warning("Check this batch first.")
        else:
            st.success("No early check suggested. Normal inspection still applies.")
        st.caption(
            f"Score {result['rework_score']}, limit {result['threshold']}. The score is a ranking, not a probability."
        )


# Step 3: the page
st.set_page_config(page_title="QMS Copilot")
st.title("QMS Copilot")
st.write("Help for quality teams in a galvanizing plant. All data is synthetic, so do not enter real company data.")

tabs = st.tabs(["Procedures", "Audit findings", "Batch risk"])
for tab, show in zip(tabs, [question_tab, finding_tab, risk_tab]):
    with tab:
        show()