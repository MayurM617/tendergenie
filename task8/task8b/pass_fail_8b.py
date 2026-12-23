import json
from pathlib import Path

REPORT_PATH = Path("/content/task8b_work/task8/results/task8b_exact_match_v2.json")
if not REPORT_PATH.exists():
    REPORT_PATH = Path("/content/task8b_work/task8/results/task8b_exact_match.json")

data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
before = data["before_lora"]
after = data["after_lora"]

gates = [
    ("valid_json_rate", before["valid_json_rate"], after["valid_json_rate"], 0.90),
]
for field in ("tender_number", "bid_end_date", "emd_amount", "organisation"):
    gates.append((
        field,
        before["per_field_exact_match"][field],
        after["per_field_exact_match"][field],
        0.80,
    ))

print(f"Report: {REPORT_PATH}")
print("| Metric / Field | Before | After | Delta | Gate | Status |")
print("| --- | --- | --- | --- | --- | --- |")

overall_pass = True
for name, bv, av, gate in gates:
    delta = av - bv
    passed = av >= gate
    overall_pass = overall_pass and passed
    status = "PASS" if passed else "FAIL"
    print(f"| {name} | {bv:.2%} | {av:.2%} | {delta:+.2%} | >={gate:.0%} | {status} |")

print("\nOVERALL:", "PASS" if overall_pass else "FAIL")
