import json
from pathlib import Path

REPORT_PATH = Path("/content/task8_work/task8/results/task8b_exact_match.json")
if not REPORT_PATH.exists():
    REPORT_PATH = Path("/content/task8_work/task8/task8b/results/task8b_exact_match.json")

data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
before = data["base"]["metrics"]
after = data["post_lora"]["metrics"]

print("=== Task 8b Performance Metrics ===")
for field in ["tender_number", "bid_end_date", "emd_amount", "organisation", "all_4_fields_exact_match"]:
    b_val = before.get(field, 0.0)
    a_val = after.get(field, 0.0)
    delta = a_val - b_val
    print(f"{field:25} | Base: {b_val:.4f} | Post-LoRA: {a_val:.4f} | Delta: {delta:+.4f}")

# Quick validation criteria check
pass_gate = after.get("all_4_fields_exact_match", 0.0) >= 0.05
print(f"\nEvaluation Status: {'PASS' if pass_gate else 'FAIL'}")
