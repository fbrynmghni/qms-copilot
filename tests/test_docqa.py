from types import SimpleNamespace

from qms_copilot.docqa.answer import check_sources
from qms_copilot.docqa.chunks import load_chunks, split_sections
from qms_copilot.docqa.eval_answers import label
from qms_copilot.docqa.index import build_index


def test_split_sections_skips_the_title_part():
    markdown = "# Title\n\ntable\n\n## 1. Scope\nText A\n\n## 2. Procedure\nText B\n"
    assert split_sections(markdown) == [("1. Scope", "Text A"), ("2. Procedure", "Text B")]


def test_every_chunk_has_a_unique_id_and_a_known_status():
    chunks = load_chunks()
    assert len({c["id"] for c in chunks}) == len(chunks)
    assert {c["status"] for c in chunks} == {"current", "obsolete"}


def test_made_up_sources_are_separated():
    hits = [{"id": "WI-PRD-004_rev3_s2"}]
    text = "445 to 450 [WI-PRD-004_rev3_s2] and more [WI-XXX-999_rev1_s1]"
    assert check_sources(text, hits) == (["WI-PRD-004_rev3_s2"], ["WI-XXX-999_rev1_s1"])


def test_label_spots_an_obsolete_answer():
    expected, obsolete = "445 to 450 degrees Celsius", "450 to 460 degrees Celsius"
    assert label("It is 445 to 450 °C [WI-PRD-004_rev3_s2].", expected, obsolete) == "correct"
    assert label("It is 450 to 460 °C.", expected, obsolete) == "obsolete leak"
    assert label("Not found in the current documents.", expected, obsolete) == "check by hand"

def test_label_keeps_the_word_before_a_citation():
    assert label("Use thermal spraying【WI-QC-003_rev2_s2】.", "thermal spraying", None) == "correct"

def test_index_embeds_only_new_or_changed_chunks(monkeypatch):
    store, upserts = {}, []

    class FakeCollection:
        def get(self, ids):
            rows = [(i, *store[i]) for i in ids if i in store]
            return {"ids": [r[0] for r in rows], "documents": [r[1] for r in rows], "metadatas": [r[2] for r in rows]}

        def upsert(self, ids, documents, metadatas):
            upserts.append(ids)
            store.update(zip(ids, zip(documents, metadatas)))

    client = SimpleNamespace(get_or_create_collection=lambda *args, **kwargs: FakeCollection())
    monkeypatch.setattr("chromadb.PersistentClient", lambda path: client)
    chunks = [{"id": "a", "text": "one", "status": "current"}, {"id": "b", "text": "two", "status": "current"}]

    build_index(chunks)
    build_index(chunks)
    build_index([chunks[0], {**chunks[1], "status": "obsolete"}])
    assert upserts == [["a", "b"], ["b"]]