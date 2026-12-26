"""Ask the 35 test questions in Indonesian and check the answers."""

# %% Imports & config
import pandas as pd

from qms_copilot.data_gen.documents import DOCS_DIR
from qms_copilot.docqa.answer import get_llm
from qms_copilot.docqa.chunks import load_chunks
from qms_copilot.docqa.eval_answers import evaluate_answers
from qms_copilot.docqa.index import build_index

OUT_PATH = DOCS_DIR.parents[1] / "docs" / "rag_answers_id.csv"

# %% Run
if __name__ == "__main__":
    indonesian = pd.read_csv(DOCS_DIR / "qa_questions_id.csv")
    qa = pd.read_csv(DOCS_DIR / "qa_pairs.csv").drop(columns="question").merge(indonesian, on="qa_id")
    collection = build_index(load_chunks())
    llm = get_llm()

    results = evaluate_answers(collection, llm, qa, current_only=True)
    results.to_csv(OUT_PATH, index=False)

    print("\n" + results["label"].value_counts().to_string())
    print("with source:", results["has_source"].sum(), "| made-up source:", results["made_up_source"].sum())
    print("\nCheck by hand (the expected answer is in English):")
    for row in results[results["label"] != "correct"].itertuples():
        print(f"- {row.qa_id} [{row.label}] {row.question}\n  expected: {row.expected}\n  answer:   {row.answer}")
