"""FastAPI service for the QMS copilot. The tool suggests, a person decides."""

# %% Imports & config
# %% Imports & config
import logging
from functools import cache, lru_cache
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from qms_copilot.data_gen.inspections import RAW_DIR
from qms_copilot.docqa.answer import NOT_FOUND, answer, get_llm
from qms_copilot.docqa.chunks import load_chunks
from qms_copilot.docqa.index import build_index

MODELS = joblib.load(RAW_DIR.parents[1] / "models" / "api_models.joblib")
logger = logging.getLogger(__name__)
app = FastAPI(title="QMS Copilot", description="Suggestions only. A person makes the final decision.")

# %% Step 1: what goes in and what comes out
class Batch(BaseModel):
    product_type: Literal["structural", "plate", "pipe", "fastener"]
    steel_thickness_mm: float = Field(gt=0, le=100, examples=[6.0])
    steel_si_pct: float = Field(ge=0, le=1, examples=[0.03])
    bath_temp_c: float = Field(ge=420, le=500, examples=[447.5])
    immersion_time_s: float = Field(gt=0, le=1800, examples=[150])
    withdrawal_speed_m_min: float = Field(gt=0, le=10, examples=[1.5])
    surface_area_m2: float = Field(gt=0, le=1000, examples=[4.0])
    month: int = Field(ge=1, le=12, examples=[6])


class RiskResult(BaseModel):
    rework_score: float
    threshold: float
    check_first: bool


class Finding(BaseModel):
    text: str = Field(min_length=10, max_length=2000, examples=["The calibration of the thickness gauge had expired."])


class FindingResult(BaseModel):
    clause: str
    grade: Literal["major", "minor", "OFI"]
    major_score: float
    major_threshold: float


# %% Step 2: endpoints
@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/risk/score")
def score_risk(batch: Batch) -> RiskResult:
    risk = MODELS["risk"]
    score = risk["model"].predict_proba(pd.DataFrame([batch.model_dump()]))[0, 1]
    return RiskResult(
        rework_score=round(score, 3), threshold=round(risk["threshold"], 3), check_first=score >= risk["threshold"],
    )


@app.post("/findings/classify")
def classify_finding(finding: Finding) -> FindingResult:
    models = MODELS["findings"]
    grade_model = models["grade"]
    major_score = grade_model.predict_proba([finding.text])[0, list(grade_model.classes_).index("major")]
    is_major = major_score >= models["major_threshold"]
    return FindingResult(
        clause=models["clause"].predict([finding.text])[0],
        grade="major" if is_major else grade_model.predict([finding.text])[0],
        major_score=round(major_score, 3),
        major_threshold=round(models["major_threshold"], 3),
    )

# %% Step 3: document questions
class Question(BaseModel):
    text: str = Field(min_length=5, max_length=500, examples=["What is the operating temperature of the zinc bath?"])


class DocAnswer(BaseModel):
    answer: str
    sources: list[str]
    found: bool
    sources_ok: bool


@cache
def get_document_tools() -> tuple:
    """Build the index and connect the LLM on the first question, then reuse both."""
    return build_index(load_chunks()), get_llm()


@lru_cache(maxsize=200)
def answer_once(question: str) -> dict:
    """Remember recent answers, so a repeated question is instant. A failed call is not stored."""
    return answer(*get_document_tools(), question)


@app.post("/docs/ask")
def ask_documents(question: Question) -> DocAnswer:
    try:
        result = answer_once(question.text.strip())
    except Exception as err:
        logger.exception("LLM call failed")
        raise HTTPException(503, "The language model is not available. Try again later.") from err
    return DocAnswer(
        answer=result["answer"],
        sources=result["sources"],
        found=NOT_FOUND not in result["answer"],
        sources_ok=bool(result["sources"]) and not result["made_up"],
    )