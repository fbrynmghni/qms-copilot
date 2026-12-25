"""Measure document search on the 35 Q&A pairs, with and without the status filter."""

# %% Imports & config
import pandas as pd

from qms_copilot.data_gen.documents import DOCS_DIR
from qms_copilot.docqa.chunks import load_chunks
from qms_copilot.docqa.index import build_index, search

K = 5


# %% Step 1: score one question
def score_question(hits: list[dict], doc_id: str, revision: int) -> dict:
    """Check where the right document revision appears, and if an obsolete one slipped in."""
    right = [h["doc_id"] == doc_id and h["revision"] == revision for h in hits]
    return {
        "hit@1": right[0],
        "hit@5": any(right),
        "obsolete first": hits[0]["status"] == "obsolete",
        "obsolete in top 5": any(h["status"] == "obsolete" for h in hits),
    }


# %% Step 2: score all questions
def evaluate_search(collection, qa: pd.DataFrame, current_only: bool) -> pd.DataFrame:
    rows = []
    for q in qa.itertuples():
        hits = search(collection, q.question, k=K, current_only=current_only)
        rows.append({"qa_id": q.qa_id, **score_question(hits, q.doc_id, q.expected_revision)})
    return pd.DataFrame(rows).set_index("qa_id")


# %% Run
if __name__ == "__main__":
    qa = pd.read_csv(DOCS_DIR / "qa_pairs.csv")
    collection = build_index(load_chunks())

    for current_only in [False, True]:
        scores = evaluate_search(collection, qa, current_only)
        print(f"\ncurrent_only={current_only} ({len(scores)} questions)")
        print(scores.sum().to_string())
        missed = scores.index[~scores["hit@1"]].tolist()
        print("not first:", missed)