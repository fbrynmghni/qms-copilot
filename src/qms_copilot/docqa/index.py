"""Store document chunks in a Chroma vector database and search them."""

# %% Imports & config
import chromadb

from qms_copilot.data_gen.inspections import RAW_DIR
from qms_copilot.docqa.chunks import load_chunks

DB_DIR = RAW_DIR.parents[1] / "vector_db"  # generated, not committed
COLLECTION = "controlled_documents"


# %% Step 1: build the index
def build_index(chunks: list[dict], db_dir=DB_DIR) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    metas = {c["id"]: {k: v for k, v in c.items() if k not in ("id", "text")} for c in chunks}
    stored = collection.get(ids=list(metas))
    known = {i: (text, meta) for i, text, meta in zip(stored["ids"], stored["documents"], stored["metadatas"])}
    changed = [c for c in chunks if known.get(c["id"]) != (c["text"], metas[c["id"]])]
    if changed:  # embedding is slow and needs memory, so skip what is already stored
        collection.upsert(
            ids=[c["id"] for c in changed],
            documents=[c["text"] for c in changed],
            metadatas=[metas[c["id"]] for c in changed],
        )
    return collection


# %% Step 2: search
def search(collection, question: str, k: int = 5, current_only: bool = True) -> list[dict]:
    result = collection.query(
        query_texts=[question],
        n_results=k,
        where={"status": "current"} if current_only else None,
    )
    rows = zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])
    return [{"id": i, "text": t, "distance": d, **m} for i, t, m, d in rows]


# %% Run
if __name__ == "__main__":
    collection = build_index(load_chunks())
    print("chunks in database:", collection.count())

    question = "What is the operating temperature of the zinc bath?"
    print("question:", question)
    for current_only in [False, True]:
        print(f"\ncurrent_only={current_only}")
        for hit in search(collection, question, k=3, current_only=current_only):
            print(f"  {hit['distance']:.3f} {hit['status']:8s} {hit['id']}")