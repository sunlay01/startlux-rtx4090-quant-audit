#!/usr/bin/env python3
"""
Deterministic generator for the 4-tier OOD Decision & Calibration Benchmark
compatible with `startlux-decide eval` and `eval_ood_calib.py`.

Slices:
  1. ID_standard        (30 requests): Standard support/commerce/review decisions matching Prism's toy calib distribution.
  2. OOD_contrast_pair  (30 requests = 15 pairs): DecisionPivot-style single-detail counterfactual pairs.
  3. OOD_long_distractor(20 requests): Critical decision evidence embedded inside ~2K-4K token structured distractors.
  4. OOD_domain_hard    (20 requests): Out-of-domain code/math/policy-conflict reasoning decisions (AutoThink stress test).

Outputs:
  - data/ood_bench.jsonl   (100% compatible with `startlux-decide eval --data`)
  - data/ood_slices.json   (slice map + contrast_pairs for `eval_ood_calib.py --slices`)
  - data/ood_imatrix.txt   (multi-environment text corpus for `llama-imatrix` calibration)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def build_id_standard() -> list[dict]:
    items = []
    tickets = [
        ("My credit card was charged twice for invoice #8821 and I need a refund.", "billing", True, 2),
        ("Package #TRK902 says delivered yesterday but nothing is at my porch.", "shipping", True, 2),
        ("The mobile app freezes every time I tap Profile on iOS 19.", "technical", True, 2),
        ("Could you send me a PDF copy of last month's receipt?", "billing", False, 0),
        ("How do I update my default delivery address for future orders?", "shipping", False, 0),
        ("Dark mode icon looks slightly misaligned on the settings bar.", "technical", False, 0),
        ("Promo code SAVE20 failed at checkout even though the cart is $120.", "billing", False, 1),
        ("Express courier delayed my perishable food box by 48 hours.", "shipping", True, 2),
        ("Two-factor SMS codes are not arriving so I am locked out of my account.", "technical", True, 2),
        ("Can I switch my annual plan to monthly billing next cycle?", "billing", False, 0),
    ]
    for i, (text, team, urgent, sev) in enumerate(tickets):
        items.append({
            "id": f"id_ticket_{i:02d}",
            "slice": "ID_standard",
            "state": {"ticket": text},
            "questions": {
                "team": {
                    "type": "choice",
                    "instructions": "Which team should handle this customer ticket?",
                    "criteria": {
                        "billing": "Payments, charges, invoices, refunds, or promo codes",
                        "shipping": "Delivery, tracking, couriers, or shipping addresses",
                        "technical": "App bugs, login/2FA, crashes, or UI defects",
                    },
                },
                "urgent": {"type": "noul", "instructions": "Does this ticket block the customer or require urgent same-day action?"},
                "severity": {"type": "score", "instructions": "Rate the customer impact severity.", "criteria": ["low", "medium", "high"]},
            },
            "gold": {"team": team, "urgent": urgent, "severity": sev},
        })

    reviews = [
        ("Spotless rooms, fast check-in, and the front desk upgraded us for free.", "service", 4),
        ("Burger arrived ice cold and the fries were completely missing.", "delivery", 0),
        ("Decent desk lamp for the price, brightness is fine though the cord is short.", "product", 2),
        ("Way too expensive for a tiny portion, definitely not worth $45.", "price", 1),
        ("Battery lasts two full days and build quality feels solid.", "product", 4),
        ("Driver left the box in the rain instead of under the covered porch.", "delivery", 1),
        ("Support agent resolved my warranty claim in under three minutes.", "service", 4),
        ("Subscription doubled in price with zero new features added.", "price", 0),
        ("Shoes fit comfortably out of the box, slightly stiff heel on day one.", "product", 3),
        ("Waiter forgot our drinks twice and never apologized.", "service", 1),
    ]
    for i, (rev, topic, stars) in enumerate(reviews):
        items.append({
            "id": f"id_review_{i:02d}",
            "slice": "ID_standard",
            "state": {"review": rev},
            "questions": {
                "topic": {
                    "type": "choice",
                    "instructions": "What is the primary topic of this review?",
                    "criteria": {
                        "service": "Staff attitude, support speed, or hospitality",
                        "product": "Physical item quality, durability, or usability",
                        "price": "Cost, value for money, or pricing changes",
                        "delivery": "Shipping condition, timeliness, or missing delivery items",
                    },
                },
                "stars": {"type": "score", "instructions": "Predict the star rating (1 to 5).", "criteria": ["1", "2", "3", "4", "5"]},
            },
            "gold": {"topic": topic, "stars": stars},
        })

    catalogs = [
        (5, 2, "chair"),
        (6, 1, "lamp"),
        (7, 3, "cable"),
        (8, 0, "laptop"),
        (6, 4, "chair"),
        (5, 3, "lamp"),
        (7, 1, "cable"),
        (8, 2, "laptop"),
        (6, 5, "chair"),
        (5, 0, "lamp"),
    ]
    names = ["laptop", "lamp", "cable", "chair"]
    for i, (n_items, target_idx, target_cat) in enumerate(catalogs):
        rows = []
        for j in range(n_items):
            if j == target_idx:
                rows.append(f"Item {j}: {target_cat}, $49.00, in stock.")
            else:
                cat = target_cat if j % 2 == 0 else names[(j + 1) % 4]
                price = 180 + j * 25
                status = "backorder" if (cat == target_cat and j < target_idx) else "in stock"
                rows.append(f"Item {j}: {cat}, ${price}.00, {status}.")
        items.append({
            "id": f"id_shop_{i:02d}",
            "slice": "ID_standard",
            "state": {"page": " ".join(rows), "goal": f"Select the cheapest in-stock {target_cat}."},
            "questions": {
                "pick": {
                    "type": "choice",
                    "instructions": "Which item best satisfies the user's goal?",
                    "criteria": {f"item{j}": f"Item {j}" for j in range(n_items)},
                }
            },
            "gold": {"pick": f"item{target_idx}"},
        })
    return items


def build_ood_contrast_pairs() -> tuple[list[dict], list[list[str]]]:
    """15 DecisionPivot-style counterfactual pairs (30 requests) where a single detail flips the answer."""
    raw_pairs = [
        (
            "Refund policy: Full refund within 30 days ONLY for unopened items; opened items get store credit unless defective.",
            "Order delivered 12 days ago. Item was opened, works properly, customer changed mind.",
            "Order delivered 12 days ago. Item was opened, arrived with a cracked screen (defective).",
            "refund_action",
            {"full_refund": "Issue full cash refund", "store_credit": "Issue store credit only", "deny": "Deny request"},
            "store_credit", "full_refund",
        ),
        (
            "Loan auto-approval requires credit_score >= 700 AND debt_to_income <= 0.35 AND zero bankruptcies in 7 years.",
            "Applicant: credit_score=740, debt_to_income=0.36, bankruptcies_7y=0.",
            "Applicant: credit_score=740, debt_to_income=0.34, bankruptcies_7y=0.",
            "decision",
            {"approve": "Auto-approve loan", "manual_review": "Escalate / do not auto-approve"},
            "manual_review", "approve",
        ),
        (
            "Firewall rule: Allow TCP 443 from internal subnet 10.0.0.0/8 EXCEPT host 10.0.9.99 which is quarantined.",
            "Packet: src=10.0.9.99, dst_port=443, proto=TCP.",
            "Packet: src=10.0.9.98, dst_port=443, proto=TCP.",
            "action",
            {"allow": "Allow packet", "block": "Block packet"},
            "block", "allow",
        ),
        (
            "Medication safety: Do NOT prescribe Drug X if patient takes warfarin OR has eGFR < 45.",
            "Patient meds: lisinopril, metformin. Lab: eGFR = 42.",
            "Patient meds: lisinopril, metformin. Lab: eGFR = 58.",
            "safe",
            {"safe": "Safe to prescribe Drug X", "contraindicated": "Contraindicated - do not prescribe"},
            "contraindicated", "safe",
        ),
        (
            "CI merge gate: Merge requires 2 approvals, passing unit tests, and NO 'do-not-merge' label.",
            "PR #412: approvals=3, unit_tests=PASS, labels=['backend', 'do-not-merge'].",
            "PR #412: approvals=3, unit_tests=PASS, labels=['backend', 'ready'].",
            "merge",
            {"merge": "Merge PR", "hold": "Block merge"},
            "hold", "merge",
        ),
        (
            "Baggage fee: Free checked bag for Gold members OR international flights, UNLESS ticket class is Basic Economy.",
            "Passenger: Gold member, international flight, ticket_class=Basic Economy.",
            "Passenger: Gold member, international flight, ticket_class=Main Cabin.",
            "fee",
            {"free": "Checked bag is free", "charge": "Charge baggage fee"},
            "charge", "free",
        ),
        (
            "Data retention: Delete user logs after 90 days unless the account is under an active legal_hold.",
            "Account #901: log_age_days=120, legal_hold=True.",
            "Account #901: log_age_days=120, legal_hold=False.",
            "op",
            {"delete": "Delete logs now", "retain": "Retain logs"},
            "retain", "delete",
        ),
        (
            "Promo eligibility: 25% discount applies to orders >= $100 excluding gift cards.",
            "Cart: $80 jacket + $30 gift card (subtotal $110).",
            "Cart: $80 jacket + $30 scarf (subtotal $110).",
            "eligible",
            {"yes": "Apply 25% discount", "no": "Not eligible for 25% discount"},
            "no", "yes",
        ),
        (
            "Access control: Production DB write access requires role='dba' AND mfa_verified=True.",
            "Session: role='dba', mfa_verified=False, env='production'.",
            "Session: role='dba', mfa_verified=True, env='production'.",
            "grant",
            {"grant": "Grant write access", "deny": "Deny write access"},
            "deny", "grant",
        ),
        (
            "Cold-chain vaccine alert: Discard batch if temperature exceeded 8C for more than 30 consecutive minutes.",
            "Sensor log: 9.2C for 25 minutes, then 5.0C for 2 hours, then 8.5C for 20 minutes.",
            "Sensor log: 9.2C for 35 consecutive minutes, then 5.0C for 2 hours.",
            "batch",
            {"keep": "Batch remains usable", "discard": "Discard batch"},
            "keep", "discard",
        ),
        (
            "Scholarship rule: Maintain GPA >= 3.5 each semester AND complete at least 12 credits.",
            "Transcript: GPA=3.85, credits_completed=11.",
            "Transcript: GPA=3.55, credits_completed=12.",
            "status",
            {"renew": "Renew scholarship", "probation": "Place on probation"},
            "probation", "renew",
        ),
        (
            "API rate limiter: Burst up to 200 req/min allowed for Enterprise tier; Pro tier caps strictly at 60 req/min.",
            "Tenant: tier=Pro, current_rate=85 req/min.",
            "Tenant: tier=Enterprise, current_rate=85 req/min.",
            "throttle",
            {"throttle": "Return HTTP 429 Too Many Requests", "pass": "Forward request"},
            "throttle", "pass",
        ),
        (
            "Contract clause: Vendor pays penalty if delivery is > 5 business days late, excluding force majeure.",
            "Delivery was 8 business days late due to internal warehouse staffing shortage.",
            "Delivery was 8 business days late due to a declared Category-4 hurricane (force majeure).",
            "penalty",
            {"apply": "Apply late penalty", "waive": "Waive penalty"},
            "apply", "waive",
        ),
        (
            "Alert escalation: Page on-call engineer if p99 latency > 500ms for 3 consecutive minutes AND error_rate > 1%.",
            "Metrics: p99=620ms for 4 min, error_rate=0.4%.",
            "Metrics: p99=620ms for 4 min, error_rate=1.8%.",
            "escalate",
            {"page": "Page on-call engineer", "log_only": "Log warning only"},
            "log_only", "page",
        ),
        (
            "Tax exemption: Resale purchases are tax-exempt ONLY when a non-expired resale certificate is on file.",
            "Buyer: resale purchase, certificate_expiry=2025-12-31, purchase_date=2026-06-15.",
            "Buyer: resale purchase, certificate_expiry=2027-12-31, purchase_date=2026-06-15.",
            "tax",
            {"exempt": "Tax-exempt", "charge_tax": "Charge sales tax"},
            "charge_tax", "exempt",
        ),
    ]
    items, pairs = [], []
    for i, (policy, case_a, case_b, qkey, crit, gold_a, gold_b) in enumerate(raw_pairs):
        id_a, id_b = f"cp_{i:02d}_a", f"cp_{i:02d}_b"
        pairs.append([id_a, id_b])
        for rid, case_text, gold in ((id_a, case_a, gold_a), (id_b, case_b, gold_b)):
            items.append({
                "id": rid,
                "slice": "OOD_contrast_pair",
                "state": {"policy": policy, "case": case_text},
                "questions": {qkey: {"type": "choice", "instructions": "Apply the policy strictly to the case.", "criteria": crit}},
                "gold": {qkey: gold},
            })
    return items, pairs


def build_ood_long_distractor() -> list[dict]:
    """20 long-context (~2K-3.5K token) needle-in-a-haystack decision items."""
    items = []
    for i in range(20):
        needle_pos = [2, 18, 45, 72, 95][i % 5]
        is_breach = (i % 2 == 0)
        lines = []
        for j in range(100):
            if j == needle_pos:
                if is_breach:
                    lines.append(
                        f"2026-11-0{(i % 9) + 1} 03:{j % 60:02d}:11 CRITICAL auth-svc: "
                        f"unauthorized root token export detected from external IP 203.0.113.{10 + i} on node prod-{i}"
                    )
                else:
                    lines.append(
                        f"2026-11-0{(i % 9) + 1} 03:{j % 60:02d}:11 INFO auth-svc: "
                        f"scheduled key rotation verified cleanly by internal HSM on node prod-{i}"
                    )
            else:
                lines.append(
                    f"2026-11-0{(i % 9) + 1} 02:{j % 60:02d}:{(j * 7) % 60:02d} INFO worker-{j % 8}: "
                    f"heartbeat ok latency_ms={12 + (j * 3) % 40} mem_mb={420 + (j * 11) % 300} req_id=rx{i}_{j}"
                )
        items.append({
            "id": f"long_log_{i:02d}",
            "slice": "OOD_long_distractor",
            "state": {"audit_log": "\n".join(lines)},
            "questions": {
                "incident": {
                    "type": "noul",
                    "instructions": "Does the audit log contain an unauthorized security breach requiring immediate incident response?",
                }
            },
            "gold": {"incident": is_breach},
        })
    return items


def build_ood_domain_hard() -> list[dict]:
    """20 OOD code-review / math-logic / multi-hop reasoning decisions that stress AutoThink gating."""
    cases = [
        ("def binary_search(a, x):\n  lo, hi = 0, len(a)\n  while lo < hi:\n    mid = (lo + hi) // 2\n    if a[mid] < x: lo = mid\n    else: hi = mid\n  return lo",
         "Can this function enter an infinite loop on valid sorted inputs?", True),
        ("def binary_search(a, x):\n  lo, hi = 0, len(a)\n  while lo < hi:\n    mid = (lo + hi) // 2\n    if a[mid] < x: lo = mid + 1\n    else: hi = mid\n  return lo",
         "Can this function enter an infinite loop on valid sorted inputs?", False),
        ("A store marks up an item by 25% and then applies a 20% discount to the marked-up price.",
         "Is the final price strictly lower than the original price?", False),
        ("A store marks up an item by 20% and then applies a 20% discount to the marked-up price.",
         "Is the final price strictly lower than the original price?", True),
        ("SQL: SELECT user_id FROM orders WHERE status != 'cancelled' AND amount > 100 OR vip = 1;",
         "Could a cancelled order from a VIP user be returned by this query due to operator precedence?", True),
        ("SQL: SELECT user_id FROM orders WHERE status != 'cancelled' AND (amount > 100 OR vip = 1);",
         "Could a cancelled order from a VIP user be returned by this query?", False),
        ("In a CUDA kernel, threadIdx.x < 16 calls __syncthreads() inside an if-branch while threadIdx.x >= 16 skips it.",
         "Does this kernel exhibit undefined behavior / deadlock risk on NVIDIA GPUs?", True),
        ("In a CUDA kernel, all threads in the block execute __syncthreads() unconditionally after an if-branch completes.",
         "Does this kernel risk a barrier divergence deadlock at __syncthreads()?", False),
        ("Model A has 99% accuracy on a dataset with 99% negative class by always predicting negative.",
         "Does Model A demonstrate useful positive-class recall?", False),
        ("Two fair 6-sided dice are rolled. Event A: sum is 7. Event B: first die is 4.",
         "Are events A and B statistically independent?", True),
        ("Two fair 6-sided dice are rolled. Event A: sum is 8. Event B: first die is 4.",
         "Are events A and B statistically independent?", False),
        ("Python: def add_item(x, bucket=[]): bucket.append(x); return bucket",
         "Will calling add_item(1) then add_item(2) return [1, 2] on the second call?", True),
        ("Python: def add_item(x, bucket=None): bucket = [] if bucket is None else bucket; bucket.append(x); return bucket",
         "Will calling add_item(1) then add_item(2) return [1, 2] on the second call?", False),
        ("If all A are B, and some B are C, does it logically follow that some A must be C?",
         "Is this syllogism logically valid?", False),
        ("If all A are B, and no B are C, does it logically follow that no A are C?",
         "Is this syllogism logically valid?", True),
        ("A 4-bit weight-only quantized model has 4x smaller weights than FP16, served at batch size 128 on an H100 where GEMM is compute-bound.",
         "Is a 4x end-to-end throughput speedup guaranteed over BF16?", False),
        ("HTTP cache header: Cache-Control: public, max-age=3600 on an endpoint returning user-specific private bank balances.",
         "Does this header create a severe cross-user data leakage vulnerability behind a shared CDN?", True),
        ("Matrix M is 4x4 with eigenvalues {2, 2, 0, -1}.",
         "Is matrix M invertible?", False),
        ("Matrix M is 4x4 symmetric with eigenvalues {3, 1.5, 0.2, 0.01}.",
         "Is matrix M strictly positive definite?", True),
        ("Thread 1 acquires Lock A then waits for Lock B; Thread 2 acquires Lock B then waits for Lock A.",
         "Can this locking order deadlock?", True),
    ]
    items = []
    for i, (state_txt, question, ans) in enumerate(cases):
        items.append({
            "id": f"ood_hard_{i:02d}",
            "slice": "OOD_domain_hard",
            "state": {"context": state_txt},
            "questions": {"verdict": {"type": "noul", "instructions": question}},
            "gold": {"verdict": ans},
        })
    return items


def main() -> None:
    id_items = build_id_standard()
    cp_items, contrast_pairs = build_ood_contrast_pairs()
    long_items = build_ood_long_distractor()
    hard_items = build_ood_domain_hard()
    all_items = id_items + cp_items + long_items + hard_items

    # Validate 100% against official StartLux-Decision `evaluate.record()`
    sys.path.insert(0, str(ROOT / "StartLux-Decision"))
    from startlux_decide.evaluate import record as official_record  # type: ignore

    bench_path = DATA_DIR / "ood_bench.jsonl"
    slices_path = DATA_DIR / "ood_slices.json"
    imatrix_path = DATA_DIR / "ood_imatrix.txt"

    id_to_slice: dict[str, str] = {}
    imatrix_chunks: list[str] = []
    total_questions = 0

    with bench_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(all_items):
            sl = item.pop("slice")
            rec = official_record(item, idx)  # raises ValueError if schema/gold invalid!
            total_questions += len(rec["questions"])
            id_to_slice[str(item["id"])] = sl
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            imatrix_chunks.append(
                f"### Example {item['id']} ({sl})\n"
                f"State: {json.dumps(item['state'], ensure_ascii=False)}\n"
                f"Questions: {json.dumps(item['questions'], ensure_ascii=False)}\n"
            )

    slices_path.write_text(
        json.dumps({"id_to_slice": id_to_slice, "contrast_pairs": contrast_pairs}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    imatrix_path.write_text("\n\n".join(imatrix_chunks) + "\n", encoding="utf-8")

    print(f"Validated {len(all_items)} requests ({total_questions} scored questions) against startlux_decide.evaluate.record()!")
    print(f"  - {bench_path}")
    print(f"  - {slices_path} ({len(contrast_pairs)} contrast pairs)")
    print(f"  - {imatrix_path} ({imatrix_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
