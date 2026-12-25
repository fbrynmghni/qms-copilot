"""Synthetic ISO 9001 internal/external audit findings for the fictional galvanizing plant "Plant G".

Clauses are referenced by number and title only; no ISO text is reproduced.
"""

# %% Imports & config
import numpy as np
import pandas as pd

from qms_copilot.data_gen.inspections import RAW_DIR, SEED

AUDIT_SEED = SEED + 2
N_FINDINGS = 1500
LABEL_NOISE = 0.05  # share of findings whose clause label is a plausible-but-wrong neighbour
GENERIC_RATE = 0.15  # share of findings written in generic wording shared by all clauses
OFI_RATE = 0.12      # share of findings that are opportunities for improvement (recommendation wording)
OFI_AGREEMENT = 0.9  # auditors grade an OFI-worded finding as OFI 90% of the time (else minor)

# clause -> relative frequency in the audit programme
CLAUSE_WEIGHTS = {
    "7.5 Documented information": 0.16,
    "7.1.5 Monitoring and measuring resources": 0.12,
    "8.5.1 Control of production and service provision": 0.14,
    "8.7 Control of nonconforming outputs": 0.11,
    "10.2 Nonconformity and corrective action": 0.11,
    "8.4 Control of externally provided processes": 0.08,
    "8.5.2 Identification and traceability": 0.07,
    "7.2 Competence": 0.07,
    "9.2 Internal audit": 0.04,
    "9.1.1 Monitoring, measurement, analysis and evaluation": 0.04,
    "6.1 Actions to address risks and opportunities": 0.03,
    "7.1.4 Environment for the operation of processes": 0.03,
}

# clauses that auditors commonly confuse with each other (used for label noise)
CONFUSABLE = {
    "8.7 Control of nonconforming outputs": "10.2 Nonconformity and corrective action",
    "10.2 Nonconformity and corrective action": "8.7 Control of nonconforming outputs",
    "7.5 Documented information": "8.5.1 Control of production and service provision",
    "8.5.1 Control of production and service provision": "7.5 Documented information",
    "7.1.5 Monitoring and measuring resources": "9.1.1 Monitoring, measurement, analysis and evaluation",
    "9.1.1 Monitoring, measurement, analysis and evaluation": "7.1.5 Monitoring and measuring resources",
    "8.5.2 Identification and traceability": "8.4 Control of externally provided processes",
    "8.4 Control of externally provided processes": "8.5.2 Identification and traceability",
    "7.2 Competence": "7.1.4 Environment for the operation of processes",
    "7.1.4 Environment for the operation of processes": "7.2 Competence",
    "9.2 Internal audit": "6.1 Actions to address risks and opportunities",
    "6.1 Actions to address risks and opportunities": "9.2 Internal audit",
}

DEPARTMENTS = ["Production", "Quality Control", "Warehouse", "Maintenance", "Purchasing", "HSE", "Document Control", "Pretreatment", "Dispatch"]
AUDIT_TYPES = {"internal": 0.6, "external": 0.15, "supplier": 0.1, "customer": 0.15}

# Finding templates per clause. {doc}, {equip}, {dept}, {n} are filled at random.
TEMPLATES = {
    "7.5 Documented information": [
        "Work instruction {doc} used at the {dept} area is an obsolete revision; the current revision was not available at the point of use.",
        "Uncontrolled copy of procedure {doc} found on the shop floor without a controlled stamp.",
        "Record {doc} for the {dept} process was incomplete; {n} fields were left blank and not signed.",
        "Document {doc} was changed without approval from the document owner and the revision history was not updated.",
    ],
    "7.1.5 Monitoring and measuring resources": [
        "The {equip} used for inspection had no valid calibration label; the calibration expired {n} months ago.",
        "No evidence that the {equip} was verified against a reference standard before use.",
        "Coating thickness gauge was used with a damaged probe and no calibration record could be shown.",
        "Calibration certificate for the {equip} did not show traceability to a national standard.",
    ],
    "8.5.1 Control of production and service provision": [
        "Zinc bath temperature at the {dept} line was outside the specified window and no action was taken by the operator.",
        "Operators did not follow {doc}; immersion time was not recorded for {n} batches.",
        "Flux concentration was not checked at the frequency required by {doc}.",
        "Production was released at the {dept} area without the required pre-start checklist being completed.",
    ],
    "8.7 Control of nonconforming outputs": [
        "Nonconforming product with bare spots was found in the finished goods area without a hold tag.",
        "Rejected material from {dept} was stored together with accepted material; segregation was not effective.",
        "Under-thickness batches were re-dipped but no disposition record was available.",
        "{n} items released to the customer without evidence that the repair of bare spots was verified.",
    ],
    "10.2 Nonconformity and corrective action": [
        "Corrective action for customer complaint was closed without verifying effectiveness; the same defect recurred.",
        "Root cause analysis for NCR in {dept} stopped at the symptom; no analysis method such as 5-Why was applied.",
        "Corrective action {doc} remained open {n} months beyond its due date without a revised plan.",
        "Several repeat nonconformities in {dept} indicate that corrective actions did not address the root cause.",
    ],
    "8.4 Control of externally provided processes": [
        "The approved supplier list was not updated; supplier of zinc ingots was not re-evaluated this year.",
        "Incoming steel from an external supplier was accepted without the mill certificate required by {doc}.",
        "No evidence of performance evaluation for the outsourced transport provider used by {dept}.",
        "Purchasing requirements for chemicals did not include the specification required by the {dept} process.",
    ],
    "8.5.2 Identification and traceability": [
        "Batches in the {dept} area were not identified; the heat number could not be traced to the customer order.",
        "Identification tags on galvanized items were missing on {n} lots in storage.",
        "Traceability records did not link the zinc bath analysis to the production batch.",
        "Items awaiting inspection and items already inspected were not clearly distinguished in {dept}.",
    ],
    "7.2 Competence": [
        "Training record for the operator at the {dept} line did not cover {doc}; competence was not evaluated.",
        "No evidence that the new inspector was qualified to perform coating thickness measurements.",
        "Competence matrix for {dept} was not updated after {n} staff changes.",
        "Operators were unaware of the quality objectives that apply to their work.",
    ],
    "9.2 Internal audit": [
        "The internal audit programme did not cover the {dept} process this year as planned.",
        "Internal auditors audited their own work area; independence was not ensured.",
        "Findings from the previous internal audit were not followed up before the next audit cycle.",
        "No evidence that audit results were reported to the responsible management of {dept}.",
    ],
    "9.1.1 Monitoring, measurement, analysis and evaluation": [
        "Quality KPIs were collected for the {dept} area but never analyzed; no trend review was available.",
        "The rejection rate was recorded monthly but no evaluation of the results was performed.",
        "Customer satisfaction data was not analyzed to determine improvement needs.",
        "Data on repeat rework was available but not used in management review inputs.",
    ],
    "6.1 Actions to address risks and opportunities": [
        "Risk register for the {dept} process was not reviewed after the last process change.",
        "No evidence that risks related to zinc supply were considered in planning.",
        "Opportunities identified in the last management review had no assigned owner or action.",
        "Risk assessment for the new line did not address quality risks to the product.",
    ],
    "7.1.4 Environment for the operation of processes": [
        "Lighting at the final inspection station was insufficient to detect surface defects.",
        "Storage conditions for galvanized items in {dept} did not prevent wet storage stain.",
        "Pretreatment area housekeeping did not meet the requirements of {doc}.",
        "Inspection area was exposed to rain through damaged roofing, affecting inspection conditions.",
    ],
}

# Generic wording shared by ALL clauses: in real audit reports many findings are this vague,
# so no model can recover the clause from the text alone (irreducible error).
GENERIC_TEMPLATES = [
    "Records at {dept} were not available when requested.",
    "Evidence of control could not be shown for {doc}.",
    "The {dept} process was not performed as required by {doc}.",
    "Actions in {dept} were not completed as required.",
    "Requirements applicable to {dept} were not met.",
    "No objective evidence was available for the activity observed in {dept}.",
]

# Opportunity-for-improvement wording: recommendations, not violations.
OFI_TEMPLATES = {
    "7.5 Documented information": [
        "It is recommended to simplify the layout of {doc} so that operators at {dept} can find the current revision faster.",
        "The document numbering scheme could be improved to avoid confusion between similar procedures such as {doc}.",
    ],
    "7.1.5 Monitoring and measuring resources": [
        "It is recommended to add a calibration due-date reminder for the {equip} used in {dept}.",
        "Consider adding a daily verification check for the {equip} to detect drift earlier.",
    ],
    "8.5.1 Control of production and service provision": [
        "It is recommended to display the bath temperature window at the {dept} line so operators can react sooner.",
        "The pre-start checklist in {dept} could be improved by adding a photo example of acceptable surface finish.",
    ],
    "8.7 Control of nonconforming outputs": [
        "Consider using colour-coded hold tags in {dept} to make nonconforming product easier to recognise.",
        "It is recommended to create a dedicated segregation area for rejected items near {dept}.",
    ],
    "10.2 Nonconformity and corrective action": [
        "It is recommended to use a standard 5-Why template for root cause analysis in {dept}.",
        "The corrective action tracking could be improved by adding automatic reminders before the due date.",
    ],
    "8.4 Control of externally provided processes": [
        "Consider including delivery performance in the supplier evaluation used by {dept}.",
        "It is recommended to share inspection feedback with the zinc supplier on a regular basis.",
    ],
    "8.5.2 Identification and traceability": [
        "It is recommended to use barcode labels for heat numbers in {dept} instead of handwritten tags.",
        "Traceability could be improved by linking the zinc bath analysis record directly to the batch number.",
    ],
    "7.2 Competence": [
        "It is recommended to add a short refresher course on coating thickness measurement for staff in {dept}.",
        "The competence matrix could be improved by showing planned training dates for {dept}.",
    ],
    "9.2 Internal audit": [
        "Consider rotating internal auditors between areas to bring a fresh perspective to {dept}.",
        "It is recommended to include a short debrief with the auditee after each internal audit.",
    ],
    "9.1.1 Monitoring, measurement, analysis and evaluation": [
        "It is recommended to present the monthly rejection rate as a trend chart in {dept}.",
        "The KPI dashboard could be improved by separating rework from final rejection.",
    ],
    "6.1 Actions to address risks and opportunities": [
        "Consider reviewing the risk register for {dept} together with the operators on a six-monthly basis.",
        "It is recommended to link each identified risk to a named owner in {dept}.",
    ],
    "7.1.4 Environment for the operation of processes": [
        "It is recommended to improve lighting at the inspection station in {dept} with daylight-type lamps.",
        "Housekeeping in {dept} could be improved by adding a weekly 5S walk-through.",
    ],
}

EQUIPMENT = ["magnetic thickness gauge", "bath thermometer", "digital caliper", "hydrometer", "pH meter", "weighing scale"]
MAJOR_HINTS = ["released to the customer", "recurred", "could not be traced", "not effective", "without a hold tag", "no valid calibration", "expired"]
STYLES = {  # auditors write differently; the model must generalise across them
    "A01": lambda t, r: t,
    "A02": lambda t, r: t.split(";")[0].rstrip(".") + ".",
    "A03": lambda t, r: "Observed: " + t[0].lower() + t[1:],
    "A04": lambda t, r: t + " Objective evidence reviewed during the audit.",
}


# %% Generator
def _fill(template: str, rng: np.random.Generator) -> str:
    return template.format(
        doc=f"{rng.choice(['WI', 'SOP', 'FRM'])}-{rng.choice(['PRD', 'QA', 'DC', 'MNT'])}-{rng.integers(1, 30):03d}",
        equip=rng.choice(EQUIPMENT),
        dept=rng.choice(DEPARTMENTS),
        n=rng.integers(2, 12),
    )


def _grade(text: str, is_ofi: bool, rng: np.random.Generator) -> str:
    """OFI-worded findings are mostly graded OFI; others follow severity hints, with auditor disagreement."""
    r = rng.random()
    if is_ofi:
        return "OFI" if r < OFI_AGREEMENT else "minor"
    if any(h in text for h in MAJOR_HINTS):
        return "major" if r < 0.7 else "minor"
    return "minor" if r < 0.9 else "major"


def generate_findings(n: int, rng: np.random.Generator) -> pd.DataFrame:
    clauses = list(CLAUSE_WEIGHTS)
    true_clause = rng.choice(clauses, size=n, p=list(CLAUSE_WEIGHTS.values()))
    auditor = rng.choice(list(STYLES), size=n)

    texts, grades = [], []
    for clause, aud in zip(true_clause, auditor):
        is_ofi = rng.random() < OFI_RATE
        if is_ofi:
            pool = OFI_TEMPLATES[clause]
        elif rng.random() < GENERIC_RATE:
            pool = GENERIC_TEMPLATES
        else:
            pool = TEMPLATES[clause]
        base = _fill(rng.choice(pool), rng)
        text = STYLES[aud](base, rng)
        texts.append(text)
        grades.append(_grade(text, is_ofi, rng))

    # label noise: a few findings carry the clause of a confusable neighbour
    labeled = np.array(true_clause, dtype=object)
    noisy = rng.random(n) < LABEL_NOISE
    labeled[noisy] = [CONFUSABLE[c] for c in labeled[noisy]]

    audit_type = rng.choice(list(AUDIT_TYPES), size=n, p=list(AUDIT_TYPES.values()))
    date = pd.Timestamp("2026-01-05") + pd.to_timedelta(rng.integers(0, 355, n), unit="D")

    df = pd.DataFrame({
        "audit_date": date,
        "audit_type": audit_type,
        "department": rng.choice(DEPARTMENTS, size=n),
        "finding_text": texts,
        "clause": labeled,
        "grade": grades,
        "auditor_id": auditor,
    })
    df = df.sort_values("audit_date").reset_index(drop=True)
    df.insert(0, "finding_id", [f"AF-{i:04d}" for i in range(1, n + 1)])
    return df


# %% Run
if __name__ == "__main__":
    rng = np.random.default_rng(AUDIT_SEED)
    findings = generate_findings(N_FINDINGS, rng)
    print(findings.head(3).to_string())
    print(findings["clause"].value_counts())
    print(findings["grade"].value_counts(normalize=True).round(3))

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / "audit_findings.csv"
    findings.to_csv(out_path, index=False, date_format="%Y-%m-%d")
    print(f"Saved {len(findings)} rows to {out_path}")
