# QMS Audit & Document Control Copilot

A work-in-progress portfolio project that applies machine learning and retrieval (RAG) to quality management work: audit findings, controlled documents, and QA/QC inspection records.

> **Status (2026-12-08): early development. All data is synthetic. Nothing here is production-ready.**
> Built so far: the synthetic data generators, a data-cleaning pipeline, and a first audit-finding baseline. The ML models, RAG, API and deployment are planned, not built.

## Problem

Quality teams in manufacturing handle three recurring pains:

1. **Audit findings** are written in free text and must be mapped to an ISO 9001 clause and a grade (major / minor / OFI). This is slow and inconsistent between auditors.
2. **Controlled documents** change revision. People still quote obsolete revisions (for example an old bath temperature window), which is an audit finding waiting to happen.
3. **Inspection and NCR data** is messy (mixed units, duplicates, typos), which makes defect-risk and SPC analysis unreliable.

## Solution (planned modules)

| Module | What it will do |
|---|---|
| Audit-finding classifier | Suggest ISO 9001 clause and grade for a finding. A human reviews every suggestion. |
| Document Q&A (RAG) | Answer questions from controlled documents, using only the current revision, with citations. |
| QA/QC defect-risk model | Predict re-dip / reject risk of a galvanizing batch before measurement. |
| CI / SPC summary | I-MR charts and Cpk on process data, plus a CAPA trend view. |

The fictional setting is a hot-dip galvanizing plant ("Plant G"). No real company data is used.

## Architecture

Solid boxes exist today. Dashed boxes are planned.

```mermaid
flowchart LR
    subgraph built[Built]
        G1[inspections generator] --> D1[dirty.py]
        D1 --> C1[clean.py]
        G2[audit_findings generator]
        G3[documents generator]
        G2 --> B1[TF-IDF + LogReg baseline]
    end
    subgraph planned[Planned]
        C1 -.-> M1[defect-risk model]
        B1 -.-> M2[HF classifier]
        G3 -.-> R1[vector DB + RAG]
        M1 -.-> A[FastAPI]
        M2 -.-> A
        R1 -.-> A
        A -.-> DEP[Docker + deploy]
    end
    style planned stroke-dasharray: 5 5
```

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/fbrynmghni/qms-copilot.git
cd qms-copilot
uv sync
```

## Run the data generators

Order matters: `dirty` reads the file that `inspections` writes.

```bash
uv run python -m qms_copilot.data_gen.inspections     # data/raw/inspections_clean.csv (5,000 batches)
uv run python -m qms_copilot.data_gen.dirty           # messy copy (5,050 rows with duplicates)
uv run python -m qms_copilot.data_gen.audit_findings  # data/raw/audit_findings.csv (1,500 rows)
uv run python -m qms_copilot.data_gen.documents       # data/documents/*.md, doc_register.csv, qa_pairs.csv
```

All generators are seeded (`SEED=42`), so reruns give the same data.

Last observed output on the author's runs: dispositions accept 4,488 / repair 279 / redip 190 / reject 43; documents: 18 documents, 25 revisions (7 obsolete), 35 Q&A pairs.

Clean the messy inspection file:

```python
from qms_copilot.clean import clean_inspections
```

The pipeline normalises categories and dates, drops duplicates, converts inch values to mm, fixes x10 outliers and fills missing values with the per-product median.

## Module status

| Module | Status |
|---|---|
| Inspections generator + dirty data + `clean.py` | Built |
| Audit findings generator + TF-IDF baseline | Built (v2 numbers not yet confirmed, see below) |
| Controlled documents generator (18 docs, 25 revisions, 35 Q&A) | Built |
| NCR log and CAPA log generators | Not built |
| Defect-risk model | Not built |
| Hugging Face classifier | Not built |
| RAG + vector DB | Not built |
| FastAPI, tests, Docker, deployment | Not built |

## Evaluation results

Full detail is in [docs/EVALUATION_LOG.md](docs/EVALUATION_LOG.md).

- **Audit findings, v1 (verified on the author's machine):** the baseline looked fine on accuracy but the per-class report showed OFI F1 = 0.00. Cause: OFI labels were random in the generator, so there was nothing to learn. A majority-class baseline sits at about 0.745 accuracy and about 0.285 macro-F1, which is why macro-F1 and per-class reports are used instead of accuracy alone.
- **Audit findings, v2 (OFI generation fixed): NOT yet confirmed on the author's machine.** The numbers in the log were measured in a separate sandbox and are marked as such. Treat them as provisional until re-run.
- **RAG obsolete-leak check:** the Q&A set holds both an `expected_answer` and an `obsolete_answer` per question. The metric will be how often the system returns the obsolete one. Not measured yet because RAG is not built.

## Design decisions

- **Disposition rules.** Reject only for under-thickness or a bare spot beyond ISO 1461 limits (more than 10 cm2 per spot or more than 0.5% of surface). Bare spots within limits are repaired. Under-thickness is reworked by re-flux and re-dip with +3 minutes and counted as pass. Disposition (accept/repair vs redip/reject), not result, is the risk-model target.
- **No leakage.** Coating thickness is not used as a feature for a model that predicts before measurement.
- **Spec limits vs plausibility limits.** The bath spec window is 445-450 C, but the cleaning plausibility limit stays wide (below 500 C). An out-of-spec reading is signal for SPC, not an outlier to delete.
- **Process shift.** The generator includes a +3 C step shift from 2026-08-01 for SPC practice.
- **Recall first for `major` (planned).** A human reviews every suggestion, so a missed major finding costs more than a false alarm. Not implemented yet.

## Limitations

- All data is synthetic and generated from templates, so results will not transfer to real audit text.
- The audit baseline uses a single train/test split, so scores have no confidence interval.
- The coating thickness requirement table in the generator is **unverified** against ISO 1461.
- ISO 9001 clauses are referenced by number and title only; no standard text is reproduced.
- No automated tests yet.

## Roadmap

1. NCR and CAPA log generators, linked to re-dip/reject batches and audit findings.
2. Repeatable baseline and obsolete-check scripts, plus tests.
3. Defect-risk model and Hugging Face classifier (DistilBERT class), with a lowered threshold for `major`.
4. RAG with a vector DB and revision-status filtering; measure the obsolete leak rate.
5. FastAPI service, Docker, deployment, portfolio page and write-up.

Planned timeline: 2026-12-07 to 2027-01-24.

## Repository layout

```
src/qms_copilot/
  clean.py              cleaning pipeline for inspections
  data_gen/             inspections, dirty, audit_findings, documents
notebooks/              cleaning practice notebook
docs/                   PROJECT_BRIEF.md, EVALUATION_LOG.md
data/                   generated data (raw/, documents/)
```
