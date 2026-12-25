"""Turn controlled documents into searchable chunks with revision metadata."""

# %% Imports & config
import pandas as pd

from qms_copilot.data_gen.documents import DOCS_DIR

META_COLS = ["doc_id", "title", "revision", "status"]


# %% Step 1: one document -> sections
def split_sections(markdown: str) -> list[tuple[str, str]]:
    """Return (heading, body) for every '## ' section."""
    sections = []
    for part in markdown.split("\n## ")[1:]:  # [0] is the title and header table
        heading, body = part.split("\n", 1)
        sections.append((heading.strip(), body.strip()))
    return sections


# %% Step 2: all documents -> chunks
def load_chunks(docs_dir=DOCS_DIR) -> list[dict]:
    register = pd.read_csv(docs_dir / "doc_register.csv")
    chunks = []
    for doc in register.to_dict("records"):
        markdown = (docs_dir / doc["file"]).read_text(encoding="utf-8")
        for heading, body in split_sections(markdown):
            chunks.append({
                "id": f"{doc['doc_id']}_rev{doc['revision']}_s{heading.split('.')[0]}",
                "text": f"{doc['title']} - {heading}\n{body}",
                "section": heading,
                **{col: doc[col] for col in META_COLS},
            })
    return chunks


# %% Run
if __name__ == "__main__":
    chunks = load_chunks()
    df = pd.DataFrame(chunks)
    print(f"documents={df.groupby(['doc_id', 'revision']).ngroups} chunks={len(df)}")
    print(df["status"].value_counts())
    print("unique ids:", df["id"].is_unique)

    for chunk in chunks:
        if chunk["doc_id"] == "WI-PRD-004" and chunk["section"].startswith("2."):
            print(f"\n[{chunk['id']} | {chunk['status']}]")
            print(chunk["text"][:140])