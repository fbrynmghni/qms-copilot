# QMS Audit & Document Control Copilot

An AI assistant for quality management teams: it helps classify audit findings, answer questions from controlled documents using only the current revision, and spot quality trends.

> **Status (2026-12-26): work in progress. All data is synthetic. Nothing here is production-ready.**
> Built: synthetic data generators (inspections, audit findings, controlled documents, NCR log, CAPA log), a data-cleaning pipeline, a defect-risk model with a recall-first threshold, an audit-finding classifier (TF-IDF, compared with a fine-tuned DistilBERT), document Q&A (RAG) with a revision filter, a local FastAPI service for all three, a quality trend summary (control chart, Pareto, CAPA follow-up), a Docker image, a [live API](https://qms-copilot-y76a.onrender.com/docs), and a [demo page](https://qms-copilot.streamlit.app). Planned: demo video.

**Try it: [qms-copilot.streamlit.app](https://qms-copilot.streamlit.app)** (technical version: [API docs](https://qms-copilot-y76a.onrender.com/docs))

![Demo page suggesting ISO 9001 clause 7.1.5 and a major grade for an expired gauge calibration](docs/demo.png)

Both run on free servers that sleep when unused, so the first answer can take a minute or more. Do not enter real company data: questions are sent to an external LLM provider (Groq).

## Highlights

Built by a QA/QC engineer with 5+ years in hot-dip galvanizing, from problems seen in quality work. All results below are on synthetic data.

| Problem on the shop floor | What was built | Measured result |
|---|---|---|
| People quote a procedure that has been replaced | Question answering that only reads current revisions and shows its source | 35 of 35 answers correct, all with a source, none from an obsolete revision. Without the revision filter: 32 to 33 of 35 correct, and one answer gave the old withdrawal speed limit. Questions in Indonesian: 34 of 35 correct |
| Serious audit findings get graded as minor | Audit-finding classifier with a tuned threshold for major findings | Finds 35 of 52 major findings instead of 24, by flagging 24% of findings for review |
| Rework is discovered only after coating | Risk score per batch, before thickness is measured | Checking 29% of batches catches 73% of those that need rework |
| A process drifts and nobody notices until products fail | Control chart for the zinc bath temperature, with limits from a stable period | Flags the simulated +3 °C shift on its first day, with two false alarms in the four months before it |

What this project shows about how I work:

- **The simpler model wins when results are equal.** A fine-tuned DistilBERT was compared with TF-IDF. They performed about the same, so the simpler one was kept.
- **Metrics follow the cost of a mistake.** Accuracy looked good (94%) for a model that finds no rework at all, so recall, precision and PR-AUC are used instead.
- **Decisions are not tuned on test results.** The threshold for major findings was chosen on validation data and kept, even though DistilBERT gave fewer false alarms on the test set.
- **Limits are written down.** See [Limitations](#limitations) and the [evaluation log](docs/EVALUATION_LOG.md), including what did not work.

## Progress

| Milestone | Status |
|---|---|
| Synthetic data (inspections, audit findings, documents, NCR, CAPA) and cleaning | Done |
| Defect-risk model with recall-first threshold | Done |
| Audit-finding classifier: TF-IDF vs DistilBERT, threshold for major findings | Done |
| Document Q&A (RAG) that answers from current revisions only | Done |
| Trend summary (SPC, Pareto, CAPA status) | Done |
| FastAPI service for the three modules | Done |
| Docker image for the API | Done |
| Deployment of the API | Done, [live](https://qms-copilot-y76a.onrender.com/docs) on a free server |
| Demo page | Done, [live](https://qms-copilot.streamlit.app) |
| Demo video | Not started |

"Done" means it runs and its results were checked on the author's machine, using synthetic data. The live API has no login.

The README has three parts. Part 1 is for everyone, Part 2 is for business readers, Part 3 is for engineers.

---

# Part 1. In plain language

## What problem does this solve?

Every factory that follows a quality standard (ISO 9001) keeps a lot of paperwork: procedures, audit reports, defect reports and corrective actions. Three things regularly go wrong:

1. **Auditors write findings in free text.** Someone then has to decide which part of the standard it relates to and how serious it is. This is slow, and two people may decide differently.
2. **Procedures change, but people quote the old version.** For example, the zinc bath temperature range was changed, and an operator still follows the old page. In an audit, that becomes a finding.
3. **Quality data is messy.** Units are mixed, rows are duplicated, values are mistyped. Trends are hard to trust.

## What does the tool do?

| Question a person asks | What the tool does |
|---|---|
| "What clause and how serious is this audit finding?" | Suggests a clause and a grade. A person always reviews the suggestion. |
| "What is the current bath temperature range?" | Answers from the current revision of the procedure and shows its source. It must not answer from an obsolete revision. Questions can be in English or Indonesian, and the answer uses the same language. |
| "Which batches are likely to fail?" | Estimates defect risk before measurement, so the team can check high-risk batches first. |
| "Are we getting better or worse?" | Shows when the zinc bath temperature drifts, which causes come up most, and whether corrective actions are on time and effective. |

## How it works, step by step (user flow)

```mermaid
flowchart TD
    A[Auditor writes a finding] --> B[Tool suggests clause and grade]
    B --> C{Quality officer reviews}
    C -->|accept or edit| D[Finding saved]
    D --> E[Nonconformity report raised if major]
    E --> F[Corrective action opened with a 30-day deadline]
    F --> G[Action completed]
    G --> H[Effectiveness checked after 90 days]
    H -->|worked| I[Closed]
    H -->|did not work| F

    Q[Staff asks a question about a procedure] --> R[Tool searches current revisions only]
    R --> S[Answer with source and revision number]
```

This flow shows what a person does with the tool. The technical architecture is in Part 3 and is a different diagram.

## The example company

All data describes a fictional hot-dip galvanizing plant ("Plant G"), where steel is coated in zinc. No real company data is used.

---

# Part 2. Why it matters (business view)

These are the goals the design is aimed at. **None of these business effects has been measured**: the models have only been tested on synthetic data.

- **Less time classifying findings.** The model only suggests. A person decides, so the time saved would come from not starting at a blank field.
- **Fewer obsolete-document mistakes.** The key measure is the *obsolete leak rate*: how often the system answers from an old revision. On 35 test questions it was 0. In 17 of them the old revision gives a different answer.
- **Earlier warning of defects.** The risk model aims to flag likely rework before measurement. It is a screening aid, not a replacement for inspection.
- **Visible follow-through on corrective actions.** The synthetic data already shows the kind of signals a manager would watch: share of actions completed late and actions reopened after failing the effectiveness check.

Design choice with a business reason: for serious (major) findings, a missed case costs more than a false alarm, so the threshold for that class is lowered to catch more of them.

---

# Part 3. Technical details

## Architecture

```mermaid
flowchart LR
    G1[inspections generator] --> D1[dirty.py]
    D1 --> C1[clean.py]
    G2[audit_findings generator]
    G3[documents generator]
    G2 --> B1[TF-IDF + LogReg baseline]
    B1 --> M2[DistilBERT grade model, compared]
    G1 --> N1[ncr_log generator]
    G3 --> R1[Chroma search, current revisions only]
    R1 --> L1[LLM answer with checked sources]
    M1 --> A[FastAPI service]
    B1 --> A
    L1 --> A
    A --> K[Docker image]
    K --> DEP[Live API on Render, LLM on Groq]
    DEP --> UI[Demo page on Streamlit]
    C1 --> M1[defect-risk baseline + threshold]
    G2 --> N1
    N1 --> P1[capa_log generator]
    G1 --> CI[Trend summary: SPC, Pareto, CAPA]
    N1 --> CI
    P1 --> CI
```

## Tech stack

| Part | Tools | Why |
|---|---|---|
| Models | scikit-learn, PyTorch, Hugging Face Transformers | Simple baselines first, a fine-tuned DistilBERT as the comparison |
| Document search | Chroma, all-MiniLM-L6-v2 embeddings | Filters on revision status inside the search, runs without a server |
| Answers | LangChain, `gpt-oss-20b` on Ollama (local) or Groq (live) | LangChain connects to the model, so the move to a hosted one needed no change in the answer code. A question in Indonesian is translated by the LLM first, because the search model and the documents are in English |
| Service | FastAPI, Pydantic, joblib | Checks input before it reaches a model |
| Packaging | Docker, Render | The API runs with the same library versions on the laptop and the server |
| Demo page | Streamlit | Forms and buttons only: it calls the API and holds no model and no key |
| Project | uv, pytest | Locked dependencies, 39 tests |

## Quick start

```bash
git clone https://github.com/fbrynmghni/qms-copilot.git
cd qms-copilot
uv sync
uv run python -m qms_copilot.data_gen.inspections
uv run python -m qms_copilot.data_gen.audit_findings
uv run python -m qms_copilot.api.save_models
uv run fastapi dev src/qms_copilot/api/main.py
```

Then open http://127.0.0.1:8000/docs. Document questions also need Ollama with `gpt-oss:20b`; the other two endpoints work without it.

## API example

`POST /risk/score` with the process settings of one batch, before coating thickness is measured:

```json
{
  "product_type": "structural",
  "steel_thickness_mm": 6,
  "steel_si_pct": 0.03,
  "bath_temp_c": 447.5,
  "immersion_time_s": 150,
  "withdrawal_speed_m_min": 1.5,
  "surface_area_m2": 4,
  "month": 6
}
```

```json
{ "rework_score": 0.593, "threshold": 0.496, "check_first": true }
```

The score ranks batches. It is not a probability. A bath temperature of 4475, a likely typing mistake, is rejected with status 422.

| Endpoint | Input | Output |
|---|---|---|
| `POST /risk/score` | Process settings of a batch | Rework score and whether to check it first |
| `POST /findings/classify` | Text of an audit finding | Suggested ISO 9001 clause and grade |
| `POST /docs/ask` | A question about a procedure | Answer, source ids, whether it was found and whether the sources are real |
| `GET /health` | None | Service status |

## Requirements and all commands

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The sections below run every step on its own.

## Run the data generators

Order matters: later generators read files written by earlier ones.

```bash
uv run python -m qms_copilot.data_gen.inspections     # data/raw/inspections_clean.csv (5,000 batches)
uv run python -m qms_copilot.data_gen.dirty           # messy copy (5,050 rows with duplicates)
uv run python -m qms_copilot.data_gen.audit_findings  # data/raw/audit_findings.csv (1,500 rows)
uv run python -m qms_copilot.data_gen.documents       # data/documents/*.md, doc_register.csv, qa_pairs.csv
uv run python -m qms_copilot.data_gen.ncr_log         # data/raw/ncr_log.csv (546 rows)
uv run python -m qms_copilot.data_gen.capa_log        # data/raw/capa_log.csv (333 rows)
```

Run the defect-risk baseline and threshold (after the inspections generator):

```bash
uv run python -m qms_copilot.risk.baseline
uv run python -m qms_copilot.risk.threshold
uv run python -m qms_copilot.risk.cv
```

Run the audit-finding baseline (after the audit_findings generator):

```bash
uv run python -m qms_copilot.findings.baseline
```

Fine-tune DistilBERT for the grade (downloads about 270 MB, saved in `models/`, not committed), then compare:

```bash
uv run python -m qms_copilot.findings.transformer   # train, report on validation
uv run python -m qms_copilot.findings.compare       # thresholds on validation
uv run python -m qms_copilot.findings.final_check   # chosen threshold on the test set
```

Measure the document search (after the documents generator; downloads an embedding model of about 80 MB):

```bash
uv run python -m qms_copilot.docqa.eval_search
```

Ask questions and measure the answers (needs [Ollama](https://ollama.com) with `gpt-oss:20b`, or set `QMS_LLM` to another `provider:model`):

```bash
uv run python -m qms_copilot.docqa.answer
uv run python -m qms_copilot.docqa.eval_answers      # 35 questions in English
uv run python -m qms_copilot.docqa.eval_indonesian   # the same questions in Indonesian
```

Show the quality trends (after the inspections, ncr_log and capa_log generators):

```bash
uv run python -m qms_copilot.ci.spc       # control chart and Ppk for the zinc bath temperature
uv run python -m qms_copilot.ci.summary   # Pareto of causes, CAPA follow-up
```

Train and save the models, then start the API and open http://127.0.0.1:8000/docs:

```bash
uv run python -m qms_copilot.api.save_models
uv run fastapi dev src/qms_copilot/api/main.py
```

Or run the API in Docker (the image copies the saved models from `models/`):

```bash
docker build -t qms-copilot .
docker run --rm -p 8000:8000 -e OLLAMA_HOST=http://host.docker.internal:11434 qms-copilot
```

`host.docker.internal` is how Docker Desktop lets the container reach Ollama on your computer. Without Ollama, `/docs/ask` returns 503 and the other endpoints still work.

To use a hosted model instead, set `QMS_LLM=groq:openai/gpt-oss-20b` and `GROQ_API_KEY`. The live service uses these two environment variables. The key is never stored in the repository.

Start the demo page (it uses the live API; set `QMS_API_URL=http://127.0.0.1:8000` to use a local one):

```bash
uv run streamlit run src/qms_copilot/ui/app.py
```

Run the tests (after `save_models`, because the API tests load the saved models):

```bash
uv run pytest -q
```

All generators are seeded (`SEED=42`), so reruns give the same data.

Expected output (seed 42): dispositions accept 4,488 / redip 279 / repair 190 / reject 43; documents: 18 documents, 25 revisions (7 obsolete), 35 Q&A pairs; NCR log 546 rows (43 reject, 279 redip, 224 audit major), 333 needing CAPA.

Clean the messy inspection file:

```python
from qms_copilot.clean import clean_inspections
```

The pipeline normalises categories and dates, drops duplicates, converts inch values to mm, fixes x10 outliers and fills missing values with the per-product median.

## Module status

| Module | Status |
|---|---|
| Inspections generator + dirty data + `clean.py` | Built |
| Audit findings generator + TF-IDF baseline | Built and verified on the author's machine |
| Controlled documents generator (18 docs, 25 revisions, 35 Q&A) | Built |
| NCR log and CAPA log generators | Built |
| Defect-risk model (logistic regression, gradient boosting, recall-first threshold) | Built and verified on the author's machine (baseline, threshold); cross-validation script added; 3 tests on features and target. Saved and served by the API |
| DistilBERT classifier for grade | Trained on the author's machine; on par with TF-IDF, so TF-IDF is kept. Not done for clause |
| RAG + vector DB | Search with revision filter built and measured (Chroma, MiniLM embeddings). LLM answers with checked sources (LangChain, gpt-oss:20b on Ollama), measured on 35 questions |
| Trend summary (I-MR limits, run rule, Ppk, Pareto, CAPA rates) | Built and verified on the author's machine. Text output only, not in the API |
| FastAPI service (`/risk/score`, `/findings/classify`, `/docs/ask`, `/health`) | Built, runs locally. Rejects implausible input (422) and reports a missing LLM (503) |
| Docker image | Built and run on the author's machine (arm64, 1.46 GB). The LLM runs outside the container |
| Deployment | Live on Render (512 MB, 0.1 CPU) with Groq. All three endpoints were checked on the live link |

## Evaluation results

Full detail is in [docs/EVALUATION_LOG.md](docs/EVALUATION_LOG.md).

- **Audit findings, v1 (verified on the author's machine):** the baseline looked fine on accuracy but the per-class report showed OFI F1 = 0.00. Cause: OFI labels were random in the generator, so there was nothing to learn. A majority-class baseline sits at about 0.745 accuracy and about 0.285 macro-F1, which is why macro-F1 and per-class reports are used instead of accuracy alone.
- **Audit findings, v2 (OFI generation fixed, verified on the author's machine):** clause macro-F1 0.874, grade macro-F1 0.788. Major recall is only 0.462 (24 of 52), so every suggestion needs human review.
- **Audit findings, major threshold (verified on the author's machine):** a threshold chosen on validation data finds 35 of 52 major findings on the test set (24 at the default setting) while flagging 89 of 375 findings, 54 of them false alarms. DistilBERT finds 33 of 52 with 38 false alarms. TF-IDF was slightly ahead on validation and DistilBERT on test, so the two are treated as equal and the simpler model is kept.
- **Defect-risk model (seed 42, verified on the author's machine):** target is batch rework (redip or reject), 6.4% of batches. Always predicting "no rework" scores 0.936 accuracy, so accuracy is not used. Logistic regression reaches PR-AUC 0.348 against a 0.064 floor. With a recall-first threshold chosen on train data, test recall is 0.73-0.75 while flagging about 30% of batches, with precision about 0.16. The signal is real but moderate. The test set has only about 64 positive batches, so the numbers move with the seed. Repeated 5-fold cross-validation (15 splits, verified on the author's machine) gives PR-AUC 0.333 +/- 0.056 for logistic regression and 0.331 +/- 0.055 for gradient boosting: the two models cannot be told apart, so the simpler logistic regression is preferred.
- **Document search (35 questions, verified on the author's machine):** with the status filter, the right document and revision is first for 31 questions and in the top 5 for all 35, and no obsolete revision is returned. Without the filter the numbers are 25 and 34, an obsolete revision is first for 7 questions and in the top 5 for 22. For the zinc bath question the current and obsolete procedures are almost the same distance from the question (0.184 and 0.187), so similarity alone cannot separate them.
- **Document answers (35 questions, verified on the author's machine):** in three runs with the filter, 35 correct, 0 obsolete leaks, all with a real source. Without it, 32, 33 and 33 correct, each time with 1 obsolete leak (2.0 instead of 1.7 metres per minute) and 1 not found. Answers that the automatic check could not confirm were read by hand. The third run uses low reasoning effort, the current setting; its answers are in [docs/rag_answers.csv](docs/rag_answers.csv).
- **Answers in Indonesian (the same 35 questions, one run, verified on the author's machine):** 34 correct, all with a real source, 0 obsolete leaks ([docs/rag_answers_id.csv](docs/rag_answers_id.csv)). Searching with the Indonesian text itself put the right document in the top 5 for only 25 questions, so the question is translated first. The one wrong answer mixes up two procedures: the minimum immersion time is 60 seconds, but the tool gave the 3 extra minutes of a re-dip.
- **Quality trends (seed 42, verified on the author's machine):** limits from January to March are 446.48 to 448.59 C. All 153 days from 1 August fall outside them, and Ppk drops from about 0.65-0.71 to about -0.14. Before the shift, one day (2 July) crossed a limit and one run signal (22 July) appeared, both false alarms. Two causes make up 78.3% of the 322 inspection NCRs. Of 305 completed CAPAs, 25.2% were late; of 226 checked, 18.6% were not effective.

## Design decisions

- **Disposition rules.** Reject only for under-thickness or a bare spot beyond ISO 1461 limits (more than 10 cm2 per spot or more than 0.5% of surface). Bare spots within limits are repaired. Under-thickness is reworked by re-flux and re-dip with +3 minutes and counted as pass. Disposition (accept/repair vs redip/reject), not result, is the risk-model target.
- **No leakage.** Coating thickness is not used as a feature for a model that predicts before measurement.
- **Spec limits vs plausibility limits.** The bath spec window is 445-450 C, but the cleaning plausibility limit stays wide (below 500 C). An out-of-spec reading is signal for SPC, not an outlier to delete.
- **Process shift.** The generator includes a +3 C step shift from 2026-08-01 for SPC practice. Control limits come from January to March only, so the shift does not widen its own limits.
- **NCR and CAPA rules.** NCRs come from redip/reject batches and major audit findings. A CAPA is required for every major NCR and for a minor NCR that repeats 8 or more times within 14 days with the same root cause. CAPA due date follows SOP-QA-002 rev 3 (30 days) and an effectiveness check 90 days after completion.
- **Recall first for defect risk.** Missing a batch that needs rework is worse than an extra check, so the threshold is chosen for recall on cross-validated train predictions, then applied once to the test set.
- **Recall first for `major`.** A human reviews every suggestion, so a missed major finding costs more than a false alarm. The threshold targets 50% recall on validation: going higher adds mostly false alarms, because about half of the major findings carry no severity wording.
- **Small image.** PyTorch and Transformers are only used to train DistilBERT, which the API does not use. They sit in a separate `train` dependency group and stay out of the image, which avoids a download of about 3 GB on Linux (estimated from `uv.lock`). The container runs as a normal user, not as root.
- **Fits in 512 MB.** The first version ran out of memory on the first question, because it embedded all 100 document chunks again. Now only new or changed chunks are embedded, and the peak is about 370 MB in a container with the same limits.

## Limitations

- The 35 search questions were written for this project and use wording close to the procedures. Real questions will be messier, so search and answer results are likely to be lower.
- An answer can be wrong and still cite a real, current procedure, as the Indonesian test showed. The source is there so that a person can check it.
- All data is synthetic and generated from templates, so results will not transfer to real audit text.
- The audit baseline and the defect-risk model each use a single train/test split, so scores have no confidence interval.
- The audit grade labels are partly random by design (severity wording becomes major 70% of the time, other findings 10%), which limits what any text model can reach.
- The cost of an extra inspection versus a missed rework batch is not quantified, so the threshold is a setting to be tuned, not a fixed answer.
- The coating thickness requirement table in the generator is **unverified** against ISO 1461.
- NCR and CAPA thresholds (recurrence rule, lateness, effectiveness rate) are assumptions chosen for the simulation, not industry statistics.
- The process shift is simulated and large, and causes and CAPA delays follow rules in the generators. The trend results show that the calculations work, not how a real plant behaves.
- The live API runs on free plans: it sleeps when unused, a document question took about 6 seconds in a first check, and the LLM allows about 100 questions a day. The 35-question evaluation was run with the local model, not with Groq.
- ISO 9001 clauses are referenced by number and title only; no standard text is reproduced.
- Automated tests cover only the defect-risk features and target, the audit baseline, the DistilBERT data preparation, document chunking, answer checking, the trend calculations, the API and the demo page so far (39 tests, run with `uv run pytest`).

## Roadmap

1. Demo video.
2. Portfolio page and write-up.

Planned timeline: 2026-12-07 to 2027-01-24.

## Repository layout

```
src/qms_copilot/
  clean.py              cleaning pipeline for inspections
  data_gen/             inspections, dirty, audit_findings, documents, ncr_log, capa_log
  api/                  saved models and FastAPI service
  ci/                   control chart, Ppk, Pareto, CAPA follow-up
  risk/                 data (features, target, leakage check), baseline, threshold, cv
  docqa/                document chunks, vector index, answers with sources, search and answer evaluation
  findings/             audit findings: TF-IDF baseline, DistilBERT, comparison, final check
  ui/                   Streamlit demo page
Dockerfile              image for the API (`.dockerignore` lists what goes in)
tests/                  pytest tests, one file per module
notebooks/              cleaning practice notebook
docs/                   PROJECT_BRIEF.md, EVALUATION_LOG.md
data/                   generated data (raw/, documents/)
```
