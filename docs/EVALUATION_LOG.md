# Evaluation Log

Running record of model evaluations. Each entry states what was measured, who measured it, and what changed afterwards. All data is synthetic (see `PROJECT_BRIEF.md`), so numbers prove the pipeline works, not real-world accuracy.

## 2026-12-08: Audit finding classifier, TF-IDF + logistic regression baseline

**Setup.** `audit_findings.csv` (1,500 findings). 75/25 split, stratified by `clause`, `random_state=0`. Features: TF-IDF (unigrams + bigrams, `min_df=2`) on `finding_text`. Model: `LogisticRegression(max_iter=1000)`. Targets: `clause` (12 classes) and `grade` (major / minor / OFI).

### v1: original generator (OFI assigned at random, unrelated to the text)

Measured by Febryan on their machine (identical to the numbers measured independently by Claude).

| Target | Macro-F1 | Accuracy |
|---|---|---|
| clause | 0.819 | 0.808 |
| grade | 0.46 | 0.787 |

Grade, per class (test set, 375 findings):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| minor | 0.79 | 0.97 | 0.87 | 284 |
| major | 0.69 | 0.40 | 0.51 | 50 |
| OFI | 0.00 | 0.00 | 0.00 | 41 |
| macro avg | 0.49 | 0.46 | 0.46 | 375 |

scikit-learn raised `UndefinedMetricWarning` because the model **never predicted OFI**.

**Finding.** Accuracy 0.787 looked acceptable, but it is only ~4 points above always predicting `minor` (74.5% of findings), whose macro-F1 would be ~0.285. The per-class report shows one class was never recognised. Root cause was in the data generator, not the model: OFI was drawn at random with no signal in the text, so nothing could be learned.

### v2: generator fixed (OFI-specific recommendation wording)

Change: 12% of findings are written in recommendation style ("It is recommended to...", "Consider..."), per clause; auditors grade those as OFI 90% of the time, otherwise minor. Non-OFI findings are minor or major only; major is tied to severity wording.

Confirmed by Febryan on 2026-12-22 with `uv run python -m qms_copilot.findings.baseline`. Of 52 major findings, 24 were found and 28 were predicted as minor.

| Target | Macro-F1 | Accuracy |
|---|---|---|
| clause | 0.874 | 0.859 |
| grade | 0.788 | 0.872 |

Grade, per class (test set, 375 findings):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| minor | 0.882 | 0.953 | 0.916 | 275 |
| OFI | 0.911 | 0.854 | 0.882 | 48 |
| major | 0.727 | 0.462 | 0.565 | 52 |
| macro avg | 0.840 | 0.756 | 0.788 | 375 |

**Takeaways**
- Per-class evaluation exposed a failure that overall accuracy hid; the fix was in the data, not the model.
- Clause macro-F1 also rose (0.819 to 0.874) because OFI sentences carry clause-specific words. A side effect of the fix, not a model improvement.
- `major` is still weak (recall 0.46). By design, auditors in the synthetic data agree on severity wording only ~70% of the time. This is the main room left for the Hugging Face model to improve on.

### Limitations
- Text is template-based, so it is easier than real audit reports.
- Metrics from one split and one seed; no cross-validation yet.
- Sample sizes per minority class are small (48 to 52 test findings), so small differences are noise.

## Defect-risk model (batch rework), 2026-12-10

**Status: confirmed on Febryan's machine (seed 42).**

Target: batch needed rework (disposition `redip` or `reject`), 322 of 5,000 batches (6.4%). Features: product type, steel thickness, Si content, bath temperature, immersion time, withdrawal speed, surface area, month. Coating and inspection columns are excluded as leakage (checked by an assertion in `risk/data.py`). Split: 80/20 stratified, test set 1,000 batches (about 64 positives).

| Model | Accuracy | Precision | Recall | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|
| Majority class | 0.936 | 0.000 | 0.000 | 0.064 | 0.500 |
| Logistic regression (balanced) | 0.738 | 0.161 | 0.734 | 0.348 | 0.813 |
| Gradient boosting | 0.937 | 0.526 | 0.156 | 0.347 | 0.796 |

At threshold 0.5. The recall gap between the two models is mostly a threshold effect, not model quality.

Recall-first threshold (chosen on cross-validated train predictions, target recall 0.80, applied once to test):

| Model | Threshold | Test recall | Test precision | Batches flagged |
|---|---|---|---|---|
| Logistic regression | 0.496 | 0.734 | 0.160 | 29.4% |
| Gradient boosting | 0.011 | 0.750 | 0.145 | 33.0% |

Takeaways:
- Accuracy is misleading here: always predicting "no rework" scores 0.936.
- The signal is real but moderate: PR-AUC about 0.35 against a 0.064 floor. Flagging about 30% of batches catches about 75% of rework batches, roughly 2.5 times better than random flagging.
- Recall target 0.80 on train became 0.73-0.75 on test: thresholds do not transfer exactly.

Limitations: one split with about 64 positives, so the numbers move with the seed; synthetic data with noise set by the generator; no cross-validated confidence intervals yet; cost of extra inspection versus missed rework not quantified. Decision (Febryan, 2026-12-10): missing a problem batch is worse than a false alarm, so recall comes first.

## 2026-12-22: DistilBERT vs TF-IDF for the grade, and the threshold for major

**Status: measured on Febryan's machine (Apple Silicon, MPS).** Commands: `findings.transformer`, `findings.compare`, `findings.final_check`.

**Setup.** The 1,125 training findings were split again into 900 fit and 225 validation (stratified by grade). `distilbert-base-uncased`, 4 epochs, batch size 16, learning rate 5e-5, about 27 seconds. The same 375 test findings as the baseline. TF-IDF is trained on the same 900 findings here, so its numbers differ slightly from the v2 entry.

Validation set (225 findings, 35 major), default decision:

| Model | Macro-F1 | Major recall | Major precision |
|---|---|---|---|
| TF-IDF + logistic regression | 0.749 | 0.314 (11 of 35) | 0.688 |
| DistilBERT | 0.777 | 0.400 (14 of 35) | 0.700 |

Validation loss was lowest at epoch 2 (0.439) and rose to 0.455 at epoch 4 while training loss kept falling: early overfitting.

Validation set, comparing at a lowered threshold for major:

| Model | PR-AUC major | False alarms to find 21 of 35 | False alarms to find 25 of 35 |
|---|---|---|---|
| TF-IDF | 0.527 | 71 | 91 |
| DistilBERT | 0.491 | 68 | 113 |

**Decision (before opening the test set): keep TF-IDF, threshold 0.133** (target recall 0.50 on validation). The models could not be told apart, so the simpler one was preferred.

Test set (375 findings, 52 major), thresholds taken from validation:

| Model | Threshold | PR-AUC major | Major found | Flagged | False alarms |
|---|---|---|---|---|---|
| TF-IDF (chosen) | 0.133 | 0.519 | 35 of 52 | 89 | 54 |
| DistilBERT | 0.071 | 0.544 | 33 of 52 | 71 | 38 |

Takeaways:
- The order flipped between validation and test. That fits two models of similar quality on small samples. The decision was not changed after seeing the test set.
- The fine-tuned model did not meet the brief's target of beating the baseline.
- The limit is in the data. The generator labels severity wording as major 70% of the time and other findings 10% of the time. Only 13 of 35 validation majors and 29 of 52 test majors contain severity wording.
- Test recall (0.67) is above the 0.50 target partly because the test set has more majors with severity wording. It should not be expected on new data.

Limitations: one split and one training seed; DistilBERT was not tried for the clause; no class weighting was tried.

## 2026-12-25: Document search, with and without the revision filter

**Status: measured on Febryan's machine.** Command: `uv run python -m qms_copilot.docqa.eval_search`.

**Setup.** 25 document revisions split by section into 100 chunks (72 current, 28 obsolete). Chroma vector database, default embedding all-MiniLM-L6-v2, cosine distance, top 5. 35 questions with a known document and revision.

| Out of 35 questions | No filter | Current only |
|---|---|---|
| Right document and revision first (hit@1) | 25 | 31 |
| Right document and revision in top 5 (hit@5) | 34 | 35 |
| Obsolete revision first | 7 | 0 |
| Obsolete revision in top 5 | 22 | 0 |

Takeaways:
- Similarity cannot tell revisions apart. The filter on `status` from the document register is what removes obsolete text.
- With the filter, Q014, Q016, Q023 and Q024 do not have the right document first. Q016 asks for the flux solution temperature and ranks the zinc bath temperature procedure first.
- A second machine gave 23 instead of 22 for obsolete in top 5. All other counts matched. The cause was not investigated.

Limitations: the questions use wording close to the procedures; the filter is only as good as the register, and the index must be rebuilt after the register changes.

## 2026-12-25: Written answers and obsolete leak rate

**Status: measured on Febryan's machine.** Command: `uv run python -m qms_copilot.docqa.eval_answers`. Two runs on the same day; `docs/rag_answers.csv` holds the second.

**Setup.** Top 5 chunks go to `gpt-oss:20b` (Ollama, temperature 0), which must answer from them only and cite the chunk id. 35 questions, 17 of them with a different answer in an obsolete revision. An automatic check compares numbers and key words; answers it did not mark as correct were read by hand.

| Out of 35 questions | Current only, run 1 | Current only, run 2 | No filter, run 1 | No filter, run 2 |
|---|---|---|---|---|
| Correct, automatic check | 34 | 34 | 31 | 31 |
| Correct, after reading by hand | **35** | **35** | 32 | 33 |
| Obsolete leak, after reading by hand | **0** | **0** | 1 | 1 |
| Incorrect, source is current | 0 | 0 | 1 | 0 |
| Not found | 0 | 0 | 1 | 1 |
| Answers with a real source | 35 | 35 | 34 | 34 |
| Made-up sources | 0 | 0 | 0 | 0 |

What the reading by hand changed:
- Q022 (every run): "Five readings" is correct; the check looks for the digit 5.
- Q010 without filter, run 1: marked as a leak, but it cites the current revision and misstates it (fishbone instead of 8D for customer complaints). Counted as incorrect.
- Q020 without filter: a real leak. It gives 2.0 metres per minute from revision 1; the current limit is 1.7.
- Q016 without filter: not found.
- Q026 without filter, run 2: correct. The check removed the last word together with the citation next to it. Fixed after this run, with a test.

The wording changed between runs even at temperature 0, and Q010 was wrong once and right once.

Takeaways:
- The target (leak rate 0) is met with the filter.
- Without the filter there were fewer leaks than the search results suggested (obsolete text in the top 5 for 22 questions). A possible reason is that the model sees both revisions and the revision number in the id. This was not tested.
- One leak in 35 is still a wrong process limit given with confidence and a source, so the filter stays on by default.

Limitations: two runs with one model; only 35 questions, worded close to the procedures; answers marked correct by the automatic check with the filter were also read, those without the filter were not.

## 2026-12-26: Questions in Indonesian, and low reasoning effort

**Status: answers measured on Febryan's machine; search counts and token counts measured by Claude with the same code and `gpt-oss:20b`.** Commands: `docqa.eval_indonesian` and `docqa.eval_answers`.

**Problem.** The embedding model (all-MiniLM-L6-v2) is made for English. The same 35 questions, written in Indonesian and searched as they are, find less:

| Right document and revision in the top 5 | Out of 35 |
|---|---|
| English question | 35 |
| Indonesian question, not translated | 25 |

**Change.** A question without a common English word is first translated by the LLM. The translation is only used for the search; the answer prompt gets the original question and asks for the same language. The model now runs with low reasoning effort, because copying a fact from an excerpt needs little thinking. In one example, translation and answer together took 304 output tokens at the default effort. At low effort the first 8 test questions took about 128 on average. The API also remembers its last 200 answers.

| Out of 35 questions | English, current only | English, no filter | Indonesian, current only |
|---|---|---|---|
| Correct, automatic check | 34 | 32 | 28 |
| Correct, after reading by hand | **35** | 33 | **34** |
| Obsolete leak, after reading by hand | **0** | 1 | **0** |
| Incorrect, source is current | 0 | 0 | 1 |
| Not found | 0 | 1 | 0 |
| Answers with a real source | 35 | 34 | 35 |

What the reading by hand changed (Indonesian):
- Q004, Q005, Q014, Q020 and Q026 are correct. The expected answers are in English, and 1.7 is written as 1,7.
- Q028 is correct ("Ya"). The check marked it as a leak because the obsolete answer "No" is too short for it to compare. Fixed after this run, with a test.
- Q021 is wrong. "Berapa waktu celup minimum?" was translated as "minimum dip time", but the procedure says "immersion". The search returned the re-dip procedure and the model answered 3 minutes instead of 60 seconds. When the question names the zinc bath, the right procedure is in the top 5 again.

Q021 was left as it is. Adjusting the translation prompt to this question would make the test look better without showing that other questions improve.

Limitations: one run per language with the new setting; the Indonesian questions were written by Claude and use wording close to the procedures; the expected answers are in English, so more answers need reading by hand; the speed on the live server was not measured here.

## 2026-12-25: Quality trends (control chart, Pareto, CAPA)

Commands: `uv run python -m qms_copilot.ci.spc` and `uv run python -m qms_copilot.ci.summary`. Seed 42, run on the author's machine.

Zinc bath temperature, one mean per day, I-MR limits from January to March: LCL 446.48, center 447.53, UCL 448.59.

| Period | Days outside limits | Ppk (single batches, spec 445-450 C) | Batches outside spec |
|---|---|---|---|
| January to June | 0 | 0.65 to 0.71 | 2.4% to 5.2% |
| July | 1 of 31 | 0.65 | 4.4% |
| August to December | 153 of 153 | -0.13 to -0.15 | 62.9% to 65.8% |

- The generator adds +3 C from 2026-08-01. The first day is already outside the limits.
- Two signals before the shift are false alarms: a point below the LCL on 2 July and a run of 8 on 22 July.
- A daily mean can be outside the control limits and still inside the spec. The control limits describe the usual process, the spec describes what is required.

Pareto of 322 inspection NCRs: low_reactivity_steel 142 (44.1%), short_immersion 110 (34.2%), together 78.3%.

CAPA: 333 in total, 305 completed, 77 of them late (25.2%). 226 were checked for effectiveness, 42 were not effective (18.6%). One is overdue. Rates use only the actions that reached that step, because counting unchecked actions as effective would make the result look better.

Limitations: the shift was placed in the data on purpose and is large, so finding it is easy. Ppk was below the common 1.33 guideline even before the shift. Causes and CAPA delays follow rules in the generators. Daily means come from a different number of batches each day, which the I-MR chart does not adjust for.
