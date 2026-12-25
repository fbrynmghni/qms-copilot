"""Answer a question from the current documents only, with sources."""

# %% Imports & config
import os
import re

from langchain.chat_models import init_chat_model

from qms_copilot.docqa.chunks import load_chunks
from qms_copilot.docqa.index import build_index, search

LLM = os.getenv("QMS_LLM", "ollama:gpt-oss:20b")  # provider:model, change without editing code
NOT_FOUND = "Not found in the current documents."
SYSTEM = f"""You answer questions about plant procedures using only the excerpts you are given.
Rules:
- Use only facts from the excerpts, never your own knowledge.
- After each fact, cite the excerpt id in square brackets, for example [SOP-XX-001_rev1_s2].
- If the excerpts do not contain the answer, reply exactly: {NOT_FOUND}
- Answer in one or two sentences."""


# %% Step 1: put the search results in the prompt
def build_messages(question: str, hits: list[dict]) -> list[tuple[str, str]]:
    excerpts = "\n\n".join(f"[{h['id']}]\n{h['text']}" for h in hits)
    return [("system", SYSTEM), ("human", f"Excerpts:\n{excerpts}\n\nQuestion: {question}")]


# %% Step 2: keep only citations that point to an excerpt we really gave
def check_sources(text: str, hits: list[dict]) -> tuple[list[str], list[str]]:
    """Return (valid ids, made-up ids) found in the answer."""
    plain = text.replace("\u2011", "-")  # some models write a special hyphen
    cited = list(dict.fromkeys(re.findall(r"[\w-]+_rev\d+_s\d+", plain)))
    given = {h["id"] for h in hits}
    return [c for c in cited if c in given], [c for c in cited if c not in given]


# %% Step 3: search, ask, check
def answer(collection, llm, question: str, k: int = 5, current_only: bool = True) -> dict:
    hits = search(collection, question, k=k, current_only=current_only)
    text = llm.invoke(build_messages(question, hits)).text.strip()
    sources, made_up = check_sources(text, hits)
    return {"question": question, "answer": text, "sources": sources, "made_up": made_up}


# %% Run
if __name__ == "__main__":
    collection = build_index(load_chunks())
    llm = init_chat_model(LLM, temperature=0)

    for question in [
        "What is the operating temperature of the zinc bath?",
        "What is the flux solution temperature?",
        "How many days of annual leave does an operator get?",
    ]:
        result = answer(collection, llm, question)
        print("\nQ:", result["question"])
        print("A:", result["answer"])
        print("sources:", result["sources"], "| made up:", result["made_up"])
# %%
