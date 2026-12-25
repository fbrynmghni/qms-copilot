"""Synthetic controlled documents (SOP / work instructions / forms) for the fictional plant "Plant G".

Each document has one or more revisions. The LAST revision is `current`, earlier ones are `obsolete`.
Obsolete revisions deliberately differ in specific values (temperature range, intervals, deadlines),
so a retriever that ignores revision status will quote outdated numbers.

Outputs (data/documents/):
  <doc_id>_rev<N>.md   one markdown file per revision
  doc_register.csv     metadata, including status (current / obsolete)
  qa_pairs.csv         questions with the expected current answer (and the obsolete answer, if any)
All content is original text written for this project; no ISO standard text is reproduced.
"""

# %% Imports & config
from pathlib import Path

import pandas as pd

DOCS_DIR = Path(__file__).resolve().parents[3] / "data" / "documents"


# %% Document definitions
def _doc(doc_id, title, doc_type, owner, body, revisions, qa):
    return {"doc_id": doc_id, "title": title, "doc_type": doc_type, "owner": owner,
            "body": body.strip(), "revisions": revisions, "qa": qa}


DOCS = [
    _doc("SOP-DC-001", "Document Control", "sop", "Document Control", """
## 1. Purpose and scope
Defines how controlled documents are created, approved, distributed, reviewed and withdrawn at Plant G.

## 2. Procedure
1. Every controlled document has a unique ID, a title, a revision number and an effective date.
2. New or changed documents are approved by the {approver} before release.
3. Controlled documents are reviewed at least every {review_years} years.
4. Obsolete revisions are removed from all points of use within {removal_days} working days after a new revision is released.
5. Obsolete revisions are kept in the archive for {archive_years} years.
6. Printed copies carry a CONTROLLED COPY stamp and are logged in the distribution list.

## 3. Records
Document register, distribution list.
""", [
        {"rev": 3, "effective": "2023-02-01", "change": "Annual review", "params": dict(approver="QA Manager", review_years=2, removal_days=5, archive_years=3)},
        {"rev": 4, "effective": "2025-06-01", "change": "Review cycle extended, approver changed, shorter withdrawal time", "params": dict(approver="Document Control Manager", review_years=3, removal_days=2, archive_years=5)},
    ], [
        ("How often must controlled documents be reviewed?", "{review_years} years"),
        ("Within how many working days must obsolete revisions be removed from points of use?", "{removal_days} working days"),
        ("How long are obsolete document revisions kept in the archive?", "{archive_years} years"),
        ("Who approves new or changed controlled documents?", "{approver}"),
    ]),

    _doc("SOP-QA-001", "Control of Nonconforming Product", "sop", "Quality Assurance", """
## 1. Purpose and scope
Prevents nonconforming galvanized product from being delivered to customers.

## 2. Procedure
1. Any employee who finds nonconforming product attaches a {tag_colour} hold tag and informs QC.
2. QC raises an NCR (Nonconformance Report) within {ncr_hours} hours.
3. Nonconforming product is moved to the marked segregation area.
4. The {review_board} decide the disposition: accept with customer concession, repair, re-dip, strip and re-galvanize, or reject.
5. Repaired or reworked product is re-inspected by QC before the hold tag is removed.

## 3. Records
NCR form, hold tag log.
""", [
        {"rev": 3, "effective": "2024-01-15", "change": "Added re-dip as a disposition option", "params": dict(tag_colour="red", ncr_hours=24, review_board="QA Manager and Production Manager")},
    ], [
        ("What colour is the hold tag for nonconforming product?", "{tag_colour}"),
        ("Within how many hours must QC raise an NCR?", "{ncr_hours} hours"),
        ("Who decides the disposition of nonconforming product?", "{review_board}"),
    ]),

    _doc("SOP-QA-002", "Corrective Action", "sop", "Quality Assurance", """
## 1. Purpose and scope
Defines how corrective actions (CAPA) are raised, carried out and verified for nonconformities, complaints and audit findings.

## 2. Procedure
1. The finding owner opens a CAPA record and defines containment actions.
2. The root cause is analysed using {rca_method}.
3. The corrective action must be completed within {due_days} days of opening.
4. QA verifies effectiveness {effect_days} days after the action is completed.
5. If the same problem recurs, the CAPA is reopened and escalated to the QA Manager.

## 3. Records
CAPA log, root cause analysis worksheet.
""", [
        {"rev": 1, "effective": "2022-05-01", "change": "Initial release", "params": dict(rca_method="the 5-Why method", due_days=45, effect_days=30)},
        {"rev": 2, "effective": "2025-03-01", "change": "Shorter deadline, 8D for customer complaints, longer effectiveness check", "params": dict(rca_method="the 5-Why method or a fishbone diagram (8D is required for customer complaints)", due_days=30, effect_days=90)},
    ], [
        ("Within how many days must a corrective action be completed?", "{due_days} days"),
        ("How many days after completion does QA verify the effectiveness of a corrective action?", "{effect_days} days"),
        ("Which root cause analysis method is used for corrective actions?", "{rca_method}"),
    ]),

    _doc("SOP-QA-003", "Internal Audit", "sop", "Quality Assurance", """
## 1. Purpose and scope
Defines how internal audits of the quality management system are planned and carried out.

## 2. Procedure
1. Every process is audited at least once every {cycle_months} months according to the annual audit programme.
2. Auditors must be independent and must not audit their own work area.
3. Findings are graded Major, Minor or OFI (opportunity for improvement).
4. The auditee responds with a corrective action plan within {response_days} days of the audit report.
5. Audit results are reported to top management at the management review.

## 3. Records
Audit programme, audit report, finding log.
""", [
        {"rev": 2, "effective": "2024-09-01", "change": "Added OFI grade", "params": dict(cycle_months=12, response_days=14)},
    ], [
        ("How often must every process be audited?", "every {cycle_months} months"),
        ("Within how many days must the auditee respond to an audit report?", "{response_days} days"),
    ]),

    _doc("SOP-QA-004", "Calibration of Measuring Equipment", "sop", "Quality Control", """
## 1. Purpose and scope
Ensures inspection and process measuring equipment is accurate and traceable.

## 2. Procedure
1. Each instrument has a unique ID and a calibration label showing the due date.
2. Coating thickness gauges are calibrated every {gauge_months} months by an accredited laboratory.
3. Bath thermometers and thermocouples are calibrated every {thermo_months} months.
4. Coating thickness gauges are verified with reference foils {verify_freq}.
5. Instruments past their due date or found out of tolerance are tagged and removed from use immediately.

## 3. Records
Calibration register, calibration certificates, verification log.
""", [
        {"rev": 2, "effective": "2023-04-01", "change": "Annual review", "params": dict(gauge_months=12, thermo_months=12, verify_freq="once a week")},
        {"rev": 3, "effective": "2025-01-15", "change": "Thermometer interval halved, daily gauge verification introduced", "params": dict(gauge_months=12, thermo_months=6, verify_freq="at the start of every shift")},
    ], [
        ("How often are bath thermometers calibrated?", "every {thermo_months} months"),
        ("How often are coating thickness gauges verified with reference foils?", "{verify_freq}"),
    ]),

    _doc("WI-PRD-001", "Surface Preparation", "work_instruction", "Production", """
## 1. Purpose and scope
Describes degreasing, pickling and fluxing of steel before galvanizing.

## 2. Procedure
1. Degrease the steel for at least {degrease_min} minutes and rinse with clean water.
2. Pickle in hydrochloric acid at {hcl_low} to {hcl_high} percent concentration until the surface is free of scale.
3. Rinse thoroughly to prevent acid carry-over into the flux tank.
4. Immerse in the flux solution at {flux_temp_low} to {flux_temp_high} degrees Celsius.
5. Dry the steel completely before it enters the zinc bath. Wet steel must not be dipped.

## 3. Records
Pretreatment tank analysis log.
""", [
        {"rev": 2, "effective": "2024-05-01", "change": "Updated pickling concentration range", "params": dict(degrease_min=15, hcl_low=12, hcl_high=16, flux_temp_low=60, flux_temp_high=70)},
    ], [
        ("What hydrochloric acid concentration is used for pickling?", "{hcl_low} to {hcl_high} percent"),
        ("What is the flux solution temperature?", "{flux_temp_low} to {flux_temp_high} degrees Celsius"),
    ]),

    _doc("WI-PRD-004", "Zinc Bath Temperature Control", "work_instruction", "Production", """
## 1. Purpose and scope
Keeps the zinc bath within the temperature window that gives consistent coating quality.

## 2. Procedure
1. The operating temperature of the zinc bath is {temp_low} to {temp_high} degrees Celsius.
2. The operator reads the bath thermometer every {interval_h} hours and records the value on the log sheet.
3. If the temperature is outside the window, the operator informs the shift supervisor immediately.
4. If the temperature stays outside the window for more than {max_min} minutes, production at that kettle is stopped until the QC engineer releases it.

## 3. Records
Bath temperature log sheet.
""", [
        {"rev": 2, "effective": "2023-03-01", "change": "Initial window", "params": dict(temp_low=450, temp_high=460, interval_h=4, max_min=60)},
        {"rev": 3, "effective": "2025-09-01", "change": "Narrower window and shorter reading interval", "params": dict(temp_low=445, temp_high=450, interval_h=2, max_min=30)},
    ], [
        ("What is the allowed zinc bath operating temperature?", "{temp_low} to {temp_high} degrees Celsius"),
        ("How often must the operator read and record the zinc bath temperature?", "every {interval_h} hours"),
        ("After how many minutes outside the temperature window must production at the kettle be stopped?", "{max_min} minutes"),
    ]),

    _doc("WI-PRD-005", "Immersion and Withdrawal", "work_instruction", "Production", """
## 1. Purpose and scope
Defines how steel is dipped into and withdrawn from the zinc bath.

## 2. Procedure
1. Lower the steel into the bath at a controlled speed so that venting and drainage holes fill freely.
2. Keep the steel immersed until zinc bubbling stops, and for at least {min_immersion_s} seconds.
3. Withdraw the steel at a maximum speed of {max_speed} metres per minute to avoid runs and drips.
4. Remove excess zinc from edges and holes while the zinc is still liquid.
5. Cool in air or by quenching, according to the product type.

## 3. Records
Batch process sheet.
""", [
        {"rev": 1, "effective": "2022-08-01", "change": "Initial release", "params": dict(min_immersion_s=45, max_speed="2.0")},
        {"rev": 2, "effective": "2024-11-01", "change": "Lower withdrawal speed limit to reduce runs and drips", "params": dict(min_immersion_s=60, max_speed="1.7")},
    ], [
        ("What is the maximum withdrawal speed from the zinc bath?", "{max_speed} metres per minute"),
        ("What is the minimum immersion time?", "{min_immersion_s} seconds"),
    ]),

    _doc("WI-QC-001", "Coating Thickness Measurement", "work_instruction", "Quality Control", """
## 1. Purpose and scope
Describes how the zinc coating thickness of galvanized items is measured.

## 2. Procedure
1. Verify the gauge with reference foils before use (see SOP-QA-004).
2. Divide the item into reference areas. Take {readings} readings in each reference area.
3. The local coating thickness is the mean of the readings in one reference area.
4. The mean coating thickness is the mean of all local values.
5. Record the lowest local value and the mean value on the inspection sheet.
6. Compare both values with the required minimum for the steel thickness class.

## 3. Records
Inspection sheet.
""", [
        {"rev": 2, "effective": "2023-06-01", "change": "Clarified reference areas", "params": dict(readings=3)},
        {"rev": 3, "effective": "2025-04-01", "change": "Increased readings per reference area", "params": dict(readings=5)},
    ], [
        ("How many coating thickness readings are taken in each reference area?", "{readings} readings"),
    ]),

    _doc("WI-QC-002", "Visual Inspection and Defect Acceptance", "work_instruction", "Quality Control", """
## 1. Purpose and scope
Defines visual inspection of galvanized items and the acceptance limits for uncoated areas.

## 2. Procedure
1. Inspect every item under adequate lighting.
2. Uncoated areas (bare spots) are acceptable for repair if each spot is at most {bare_single} square centimetres and the total is at most {bare_total} percent of the surface area.
3. Bare spots beyond these limits are rejected, and the item is stripped and re-galvanized unless the customer agrees otherwise.
4. Cosmetic conditions such as roughness, light runs, dross inclusions and white rust are recorded but do not cause rejection unless they affect function.
5. Flux residue must be removed and the item re-inspected.

## 3. Records
Inspection sheet, NCR form.
""", [
        {"rev": 2, "effective": "2024-02-01", "change": "Aligned bare spot limits with the galvanizing standard", "params": dict(bare_single=10, bare_total="0.5")},
    ], [
        ("What is the maximum size of a single bare spot that can be repaired?", "{bare_single} square centimetres"),
        ("What is the maximum total bare spot area as a percentage of the surface area?", "{bare_total} percent"),
    ]),

    _doc("WI-QC-003", "Repair of Bare Spots", "work_instruction", "Quality Control", """
## 1. Purpose and scope
Describes repair of bare spots that are within the acceptance limits.

## 2. Procedure
1. Clean the area to bare metal by blasting or grinding and remove all dirt and rust.
2. Repair using zinc-rich paint, zinc solder or thermal spraying.
3. The repair coating must reach a minimum thickness of {repair_um} micrometres.
4. Measure the repair thickness and record it on the inspection sheet.
5. Repairs are done only by trained personnel listed in the competence matrix.

## 3. Records
Repair record.
""", [
        {"rev": 2, "effective": "2024-02-01", "change": "Added thermal spraying", "params": dict(repair_um=100)},
    ], [
        ("What is the minimum thickness of a bare spot repair?", "{repair_um} micrometres"),
        ("Which methods may be used to repair bare spots?", "zinc-rich paint, zinc solder or thermal spraying"),
    ]),

    _doc("WI-QC-004", "Re-dip Rework", "work_instruction", "Quality Control", """
## 1. Purpose and scope
Describes rework of items whose coating is thinner than required.

## 2. Procedure
1. QC marks the item as under-thickness and raises an NCR.
2. {reflux_step}
3. Immerse the item in the zinc bath for an additional {extra_min} minutes.
4. Measure the coating thickness again after cooling and record both measurements.
5. An item may be re-dipped only once. If it is still under-thickness, it is stripped and re-galvanized.

## 3. Records
NCR form, inspection sheet.
""", [
        {"rev": 1, "effective": "2023-09-01", "change": "Initial release", "params": dict(reflux_step="Dry the item. Re-fluxing is not required.", extra_min=2)},
        {"rev": 2, "effective": "2025-02-01", "change": "Re-flux required, longer additional immersion", "params": dict(reflux_step="Flux the item again and dry it completely before re-dipping.", extra_min=3)},
    ], [
        ("How many additional minutes is an under-thickness item immersed during re-dip?", "{extra_min} minutes"),
        ("Is re-fluxing required before re-dipping an under-thickness item?", "{reflux_yes}"),
    ]),

    _doc("SOP-PUR-001", "Supplier Evaluation", "sop", "Purchasing", """
## 1. Purpose and scope
Defines how suppliers of zinc, steel and chemicals are approved and evaluated.

## 2. Procedure
1. Suppliers are evaluated once a year on quality ({w_quality} percent), delivery ({w_delivery} percent) and service ({w_service} percent).
2. A score of {approved_min} or higher means the supplier is approved.
3. A score from {conditional_min} to below {approved_min} means conditionally approved, and a corrective action is requested.
4. A score below {conditional_min} means the supplier is disapproved.
5. Purchasing maintains the approved supplier list.

## 3. Records
Supplier evaluation sheet, approved supplier list.
""", [
        {"rev": 2, "effective": "2024-07-01", "change": "Added service criterion", "params": dict(w_quality=50, w_delivery=30, w_service=20, approved_min=80, conditional_min=60)},
    ], [
        ("What score makes a supplier approved?", "{approved_min} or higher"),
        ("What is the weight of the quality criterion in supplier evaluation?", "{w_quality} percent"),
    ]),

    _doc("SOP-WH-001", "Identification and Traceability", "sop", "Warehouse", """
## 1. Purpose and scope
Ensures every galvanized lot can be traced to its customer order and process records.

## 2. Procedure
1. At receiving, each lot is tagged with the customer order number and the steel heat number.
2. A batch ID is assigned when the lot enters production and is written on the batch process sheet.
3. Items waiting for inspection are placed in the yellow area, and inspected items in the green area.
4. Traceability records are kept for {retention_years} years.

## 3. Records
Receiving log, batch process sheet.
""", [
        {"rev": 2, "effective": "2024-04-01", "change": "Added inspection status areas", "params": dict(retention_years=5)},
    ], [
        ("How long are traceability records kept?", "{retention_years} years"),
    ]),

    _doc("SOP-HR-001", "Training and Competence", "sop", "Human Resources", """
## 1. Purpose and scope
Defines how competence of employees is determined, developed and recorded.

## 2. Procedure
1. Each position has required competence listed in the competence matrix.
2. A new inspector works under supervision for {supervised_days} days before inspecting independently.
3. Competence of inspectors is reviewed every {review_months} months.
4. Training records are kept in the employee file.

## 3. Records
Competence matrix, training records.
""", [
        {"rev": 2, "effective": "2024-01-10", "change": "Added supervision period for inspectors", "params": dict(supervised_days=30, review_months=12)},
    ], [
        ("For how many days does a new inspector work under supervision?", "{supervised_days} days"),
    ]),

    _doc("SOP-MNT-001", "Preventive Maintenance of the Zinc Kettle", "sop", "Maintenance", """
## 1. Purpose and scope
Prevents unplanned kettle failure and protects product quality.

## 2. Procedure
1. The kettle wall thickness is measured every {wall_months} months and recorded.
2. Burners and temperature controllers are inspected every {burner_days} days.
3. Dross is removed from the bath at least once per {dross_shifts} shifts.
4. Any abnormal reading is reported to the Maintenance Manager the same day.

## 3. Records
Maintenance log.
""", [
        {"rev": 1, "effective": "2024-08-01", "change": "Initial release", "params": dict(wall_months=6, burner_days=30, dross_shifts=2)},
    ], [
        ("How often is the kettle wall thickness measured?", "every {wall_months} months"),
    ]),

    _doc("SOP-MR-001", "Management Review", "sop", "Management", """
## 1. Purpose and scope
Defines how top management reviews the quality management system.

## 2. Procedure
1. Management review is held every {freq_months} months.
2. Inputs include audit results, customer complaints, rejection rates, CAPA status, supplier performance and the status of actions from the previous review.
3. Outputs are decisions on improvement, resource needs and changes to the quality system.
4. Minutes are issued within {minutes_days} days.

## 3. Records
Management review minutes.
""", [
        {"rev": 2, "effective": "2024-10-01", "change": "Added supplier performance as input", "params": dict(freq_months=3, minutes_days=7)},
    ], [
        ("How often is the management review held?", "every {freq_months} months"),
    ]),

    _doc("SOP-HSE-001", "Chemical Handling", "sop", "HSE", """
## 1. Purpose and scope
Defines safe storage and handling of hydrochloric acid, flux and zinc ash.

## 2. Procedure
1. Personnel handling acid wear chemical-resistant gloves, face shield and apron.
2. Acid and flux are stored in labelled containers in the bunded chemical store.
3. Spill kits are checked every {spill_check_days} days.
4. The eyewash station is tested every {eyewash_days} days.
5. Zinc ash and dross are stored in covered containers and disposed of by an approved contractor.

## 3. Records
Chemical inventory, inspection checklist.
""", [
        {"rev": 2, "effective": "2024-06-01", "change": "Added eyewash testing frequency", "params": dict(spill_check_days=30, eyewash_days=7)},
    ], [
        ("How often is the eyewash station tested?", "every {eyewash_days} days"),
    ]),
]


# %% Rendering
def _render(doc: dict, rev: dict, all_revs: list) -> str:
    params = dict(rev["params"])
    body = doc["body"].format(**params)
    history = "\n".join(
        f"| {r['rev']} | {r['effective']} | {r['change']} |" for r in all_revs if r["rev"] <= rev["rev"]
    )
    return (
        f"# {doc['doc_id']}: {doc['title']}\n\n"
        f"| Field | Value |\n|---|---|\n"
        f"| Revision | {rev['rev']} |\n| Effective date | {rev['effective']} |\n"
        f"| Document type | {doc['doc_type']} |\n| Owner | {doc['owner']} |\n\n"
        f"{body}\n\n## 4. Revision history\n| Rev | Date | Change |\n|---|---|---|\n{history}\n"
    )


def _answer(template: str, params: dict) -> str:
    # special-case: yes/no question for re-flux
    p = dict(params)
    p["reflux_yes"] = "No" if "not required" in p.get("reflux_step", "") else "Yes"
    return template.format(**p)


def build_documents():
    register_rows, qa_rows = [], []
    for doc in DOCS:
        revs = doc["revisions"]
        for i, rev in enumerate(revs):
            is_current = i == len(revs) - 1
            file_name = f"{doc['doc_id']}_rev{rev['rev']}.md"
            (DOCS_DIR / file_name).write_text(_render(doc, rev, revs), encoding="utf-8")
            register_rows.append({
                "doc_id": doc["doc_id"], "title": doc["title"], "doc_type": doc["doc_type"],
                "owner_dept": doc["owner"], "revision": rev["rev"], "effective_date": rev["effective"],
                "status": "current" if is_current else "obsolete",
                "obsolete_date": "" if is_current else revs[i + 1]["effective"],
                "supersedes": "" if i == 0 else revs[i - 1]["rev"],
                "file": file_name,
            })
        cur = revs[-1]["params"]
        old = revs[-2]["params"] if len(revs) > 1 else None
        for q, tmpl in doc["qa"]:
            cur_ans = _answer(tmpl, cur)
            old_ans = _answer(tmpl, old) if old else ""
            qa_rows.append({
                "doc_id": doc["doc_id"], "question": q, "expected_revision": revs[-1]["rev"],
                "expected_answer": cur_ans,
                "obsolete_answer": old_ans if old_ans != cur_ans else "",
            })
    qa = pd.DataFrame(qa_rows)
    qa.insert(0, "qa_id", [f"Q{i:03d}" for i in range(1, len(qa) + 1)])
    return pd.DataFrame(register_rows), qa


# %% Run
if __name__ == "__main__":
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    register, qa = build_documents()
    register.to_csv(DOCS_DIR / "doc_register.csv", index=False)
    qa.to_csv(DOCS_DIR / "qa_pairs.csv", index=False)
    print(f"{register['doc_id'].nunique()} documents, {len(register)} revisions "
          f"({(register['status'] == 'obsolete').sum()} obsolete), {len(qa)} Q&A pairs")
    print(register[["doc_id", "revision", "status", "effective_date"]].to_string(index=False))
    print(f"Saved to {DOCS_DIR}")
