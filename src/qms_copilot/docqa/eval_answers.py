"""Check the written answers on the 35 Q&A pairs and count obsolete leaks."""

# %% Imports & config
import re

import pandas as pd

from qms_copilot.data_gen.documents import DOCS_DIR
from qms_copilot.docqa.answer import answer, get_llm
from qms_copilot.docqa.chunks import load_chunks
from qms_copilot.docqa.index import build_index

OUT_PATH = DOCS_DIR.parents[1] / "docs" / "rag_answers.csv"
SKIP_WORDS = {"the", "and", "every", "for"}


# %% Step 1: does an answer contain the expected fact?
def key_facts(text: str) -> set[str]:
    """Numbers if there are any, otherwise the important words."""
    numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
    words = {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in SKIP_WORDS}
    return numbers or words


def contains(answer_text: str, fact: str) -> bool:
    plain = re.sub(r"[\w\u2011-]+_rev\d+_s\d+", " ", answer_text.lower())  # drop citations
    found = set(re.findall(r"\d+(?:\.\d+)?", plain)) | set(re.findall(r"[a-z]{3,}", plain))
    facts = key_facts(fact)
    return bool(facts) and facts <= found  # a fact such as "No" is too short to check


# %% Step 2: label one answer
def label(answer_text: str, expected: str, obsolete: str | None) -> str:
    if contains(answer_text, expected):
        return "correct"
    if obsolete and contains(answer_text, obsolete):
        return "obsolete leak"
    return "check by hand"


# %% Step 3: ask every question
def evaluate_answers(collection, llm, qa: pd.DataFrame, current_only: bool) -> pd.DataFrame:
    rows = []
    for q in qa.itertuples():
        result = answer(collection, llm, q.question, current_only=current_only)
        obsolete = None if pd.isna(q.obsolete_answer) else q.obsolete_answer
        rows.append({
            "current_only": current_only,
            "qa_id": q.qa_id,
            "question": q.question,
            "expected": q.expected_answer,
            "answer": result["answer"],
            "label": label(result["answer"], q.expected_answer, obsolete),
            "has_source": bool(result["sources"]),
            "made_up_source": bool(result["made_up"]),
        })
        print(q.qa_id, rows[-1]["label"], flush=True)
    return pd.DataFrame(rows)


# %% Run
if __name__ == "__main__":
    qa = pd.read_csv(DOCS_DIR / "qa_pairs.csv")
    collection = build_index(load_chunks())
    llm = get_llm()

    results = pd.concat([evaluate_answers(collection, llm, qa, mode) for mode in [True, False]])
    results.to_csv(OUT_PATH, index=False)

    for mode, group in results.groupby("current_only", sort=False):
        print(f"\ncurrent_only={mode}")
        print(group["label"].value_counts().to_string())
        print("with source:", group["has_source"].sum(), "| made-up source:", group["made_up_source"].sum())
    print("\nNot labelled correct:")
    for row in results[results["label"] != "correct"].itertuples():
        print(f"- {row.qa_id} current_only={row.current_only} [{row.label}] expected: {row.expected}")
        print(f"  answer: {row.answer}")
    print("saved to", OUT_PATH)
