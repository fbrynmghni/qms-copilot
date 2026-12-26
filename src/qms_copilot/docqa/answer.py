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
SAME_LANGUAGE = "\n- Except for the exact reply above, write the answer in the language of the question."
TRANSLATE = """Translate this question about a hot-dip galvanizing plant into English.
Keep technical terms, numbers and document names. If it is already English, repeat it unchanged.
Reply with the question only."""
ENGLISH_WORDS = set("""the a an is are was does do did how what which who whose when where why many much often long
    must should can may of for in on at by to from with before after if and or""".split())
LOW_REASONING = {"ollama": {"reasoning": "low"}, "groq": {"reasoning_effort": "low"}}


# %% Step 0: the model, and questions that are not in English
def get_llm():
    """Connect the LLM. Short reasoning is enough here and gives a much faster answer."""
    provider = LLM.split(":")[0]
    return init_chat_model(LLM, temperature=0, **LOW_REASONING.get(provider, {}))


def is_english(question: str) -> bool:
    """True if the question has a common English word."""
    return not ENGLISH_WORDS.isdisjoint(re.findall(r"[a-z]+", question.lower()))


def to_english(llm, question: str) -> str:
    return llm.invoke([("system", TRANSLATE), ("human", question)]).text.strip()


# %% Step 1: put the search results in the prompt
def build_messages(question: str, hits: list[dict], english: bool = True) -> list[tuple[str, str]]:
    excerpts = "\n\n".join(f"[{h['id']}]\n{h['text']}" for h in hits)
    system = SYSTEM if english else SYSTEM + SAME_LANGUAGE
    return [("system", system), ("human", f"Excerpts:\n{excerpts}\n\nQuestion: {question}")]


# %% Step 2: keep only citations that point to an excerpt we really gave
def check_sources(text: str, hits: list[dict]) -> tuple[list[str], list[str]]:
    """Return (valid ids, made-up ids) found in the answer."""
    plain = text.replace("\u2011", "-")  # some models write a special hyphen
    cited = list(dict.fromkeys(re.findall(r"[\w-]+_rev\d+_s\d+", plain)))
    given = {h["id"] for h in hits}
    return [c for c in cited if c in given], [c for c in cited if c not in given]


# %% Step 3: search, ask, check
def answer(collection, llm, question: str, k: int = 5, current_only: bool = True) -> dict:
    english = is_english(question)
    query = question if english else to_english(llm, question)
    hits = search(collection, query, k=k, current_only=current_only)
    text = llm.invoke(build_messages(question, hits, english)).text.strip()
    sources, made_up = check_sources(text, hits)
    return {"question": question, "answer": text, "sources": sources, "made_up": made_up}


# %% Run
if __name__ == "__main__":
    collection = build_index(load_chunks())
    llm = get_llm()

    for question in [
        "What is the operating temperature of the zinc bath?",
        "What is the flux solution temperature?",
        "How many days of annual leave does an operator get?",
        "Tebal lapisan minimum untuk perbaikan bare spot?",
    ]:
        result = answer(collection, llm, question)
        print("\nQ:", result["question"])
        print("A:", result["answer"])
        print("sources:", result["sources"], "| made up:", result["made_up"])
