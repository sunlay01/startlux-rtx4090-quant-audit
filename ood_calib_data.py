#!/usr/bin/env python3
"""
Generate strictly DISJOINT multi-environment OOD calibration corpora (ZERO overlap with data/ood_bench.jsonl):
  1. data/ood_calib_imatrix.txt     -> for `llama-imatrix` (GGUF Q4_K / Q6_K importance matrix)
  2. data/ood_smoothquant_calib.json -> for `StartLux-Prism` W8A8 SmoothQuant activation range calibration
                                        (replacing the 17 tiny toy requests in `startlux_prism/calibration.py`)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def build_disjoint_ood_calibration() -> list[tuple[dict, dict]]:
    """32 multi-domain calibration (state, questions) pairs covering ID, contrast-pairs, long logs, code & math."""
    pairs: list[tuple[dict, dict]] = []

    # Env 1: General structured triage (8 items, distinct from ood_bench.jsonl)
    for t in (
        "My annual enterprise invoice #4409 has the wrong VAT number.",
        "Courier left the fragile glass monitor at the wrong building entrance.",
        "SSO login redirects in an infinite loop on Firefox 132.",
        "Please add a second billing contact email to our workspace.",
        "Tracking number has been stuck at customs clearance for 9 days.",
        "Export to CSV produces garbled UTF-8 characters for Japanese names.",
        "Need a prorated refund after downgrading from 20 seats to 5 seats.",
        "Webhook retries are firing 10 times per second after a 502 response.",
    ):
        pairs.append((
            {"ticket": t},
            {
                "team": {
                    "type": "choice",
                    "instructions": "Route the ticket to the right team.",
                    "criteria": {"billing": "Invoices/refunds", "shipping": "Delivery/customs", "technical": "Bugs/SSO/webhooks"},
                },
                "urgent": {"type": "noul", "instructions": "Requires urgent same-day action?"},
            },
        ))

    # Env 2: Counterfactual / policy contrast pairs (8 items)
    policies = [
        ("Warranty covers manufacturing defects for 24 months excluding water damage.",
         "Device is 10 months old, speaker stopped working, liquid indicator is clean."),
        ("Warranty covers manufacturing defects for 24 months excluding water damage.",
         "Device is 10 months old, speaker stopped working, liquid indicator turned red."),
        ("Deploy freeze: No production releases on Fridays after 15:00 UTC unless severity-0 hotfix.",
         "Release requested Friday 16:30 UTC for a minor UI copy update."),
        ("Deploy freeze: No production releases on Fridays after 15:00 UTC unless severity-0 hotfix.",
         "Release requested Friday 16:30 UTC for a severity-0 auth bypass hotfix."),
        ("Expense approval: Meals over $75 require VP sign-off unless client attendees >= 2.",
         "Receipt: $92 dinner, 0 client attendees, manager approved only."),
        ("Expense approval: Meals over $75 require VP sign-off unless client attendees >= 2.",
         "Receipt: $92 dinner, 3 client attendees, manager approved."),
        ("Parking permit: Valid in Garage B only on weekdays; weekends require Garage C.",
         "Driver parked in Garage B on Saturday afternoon."),
        ("Parking permit: Valid in Garage B only on weekdays; weekends require Garage C.",
         "Driver parked in Garage B on Wednesday morning."),
    ]
    for pol, case in policies:
        pairs.append((
            {"policy": pol, "case": case},
            {"decision": {"type": "choice", "instructions": "Apply policy strictly.", "criteria": {"allow": "Approve/cover", "deny": "Reject/block"}}},
        ))

    # Env 3: Long-context noisy logs (~2K-3K tokens each, 8 items)
    for k in range(8):
        pos = [5, 25, 55, 85][k % 4]
        lines = []
        for j in range(90):
            if j == pos:
                lines.append(f"2026-10-12 04:{j % 60:02d}:00 ERROR db-replica-{k}: checksum mismatch on shard {k}, replication halted")
            else:
                lines.append(f"2026-10-12 04:{j % 60:02d}:{(j * 13) % 60:02d} INFO proxy-{j % 6}: status=200 rtt_ms={8 + j % 25} bytes={1024 + j * 17}")
        pairs.append((
            {"cluster_log": "\n".join(lines)},
            {"degraded": {"type": "noul", "instructions": "Is any database replica halted or corrupted?"}},
        ))

    # Env 4: Code / math / logic OOD (8 items)
    hard = [
        ("C++: int* p = new int[10]; delete p;", "Does this mismatch new[] with scalar delete causing undefined behavior?"),
        ("Rust: let s1 = String::from(\"hi\"); let s2 = s1; println!(\"{}\", s1);", "Will this Rust snippet fail to compile due to a moved value?"),
        ("A fair coin is flipped 3 times. Given the first flip is Heads, what is P(all 3 Heads) = 1/4?", "Is 1/4 the correct conditional probability?"),
        ("Hash table with load factor 0.99 and linear probing.", "Will average unsuccessful lookup probes stay O(1) with tiny constant?"),
        ("Gradient accumulation over 4 microbatches with BatchNorm vs LayerNorm.", "Does LayerNorm match full-batch statistics identically under gradient accumulation?"),
        ("Floating point: (1e16 + 1.0) - 1e16 in IEEE-754 float64.", "Does this evaluate to 0.0 due to catastrophic cancellation / precision loss?"),
        ("Distributed lock implemented solely with Redis SETNX without TTL.", "Can a crashed client hold the lock forever?"),
        ("Attention complexity O(L^2 d) vs linear attention O(L d^2) when L=128k, d=128.", "Is linear attention asymptotically cheaper in FLOPs at this sequence length?"),
    ]
    for ctx, q in hard:
        pairs.append((
            {"problem": ctx},
            {"verdict": {"type": "noul", "instructions": q}},
        ))
    return pairs


def main() -> None:
    pairs = build_disjoint_ood_calibration()

    # Verify zero overlap with ood_bench.jsonl
    bench_path = DATA_DIR / "ood_bench.jsonl"
    if bench_path.exists():
        bench_states = {json.dumps(json.loads(l)["state"], sort_keys=True) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        calib_states = {json.dumps(st, sort_keys=True) for st, _ in pairs}
        overlap = bench_states & calib_states
        assert not overlap, f"LEAKAGE DETECTED: {len(overlap)} overlapping states!"

    # Validate questions format via official StartLux-Decision `record()`
    sys.path.insert(0, str(ROOT / "StartLux-Decision"))
    from startlux_decide.evaluate import record as official_record  # type: ignore
    for i, (st, qs) in enumerate(pairs):
        official_record({"id": f"calib_{i:02d}", "state": st, "questions": qs, "gold": {}}, i)

    sq_path = DATA_DIR / "ood_smoothquant_calib.json"
    sq_path.write_text(json.dumps(pairs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    im_path = DATA_DIR / "ood_calib_imatrix.txt"
    chunks = [
        f"### Calib {i:02d}\nState: {json.dumps(st, ensure_ascii=False)}\nQuestions: {json.dumps(qs, ensure_ascii=False)}\n"
        for i, (st, qs) in enumerate(pairs)
    ]
    im_path.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")

    # Remove old leaky file if present
    old_im = DATA_DIR / "ood_imatrix.txt"
    if old_im.exists():
        old_im.unlink()

    print(f"Generated {len(pairs)} strictly disjoint OOD calibration requests (0 leakage vs ood_bench.jsonl)!")
    print(f"  - {sq_path}")
    print(f"  - {im_path} ({im_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
