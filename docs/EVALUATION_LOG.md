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

Measured by Claude in a separate environment (same split and model). **To be re-run and confirmed by Febryan, then replace this note.**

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
