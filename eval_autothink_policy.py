#!/usr/bin/env python3
"""
Test-Time Accuracy & Compute Optimization for StartLux-Decision AutoThink:
  1. Type-Aware Gate: disable overthinking on subjective ordinal `score` questions (where CoT
     hedging degrades accuracy and wastes 1,000-2,450 tokens), keeping AutoThink on `choice`/`noul`.
  2. Pure-Think Readout (`mix=1.0` vs default `mix=0.75`): prevent overconfident `first_pass`
     probabilities (p0) from dragging corrected `after_thought` probabilities (p1) back across
     the decision boundary on hard OOD reasoning items (e.g., `ood_hard_07`).

Usage:
  python3 eval_autothink_policy.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from eval_ood_calib import _load_jsonl, _single_metrics  # noqa: E402


def eval_policy(jsonl_path: Path, slices: dict[str, str], score_think: bool = True, mix_val: float = 0.75) -> tuple[dict, dict]:
    rows = []
    for rec in _load_jsonl(jsonl_path):
        if rec.get("status") != "ok":
            continue
        for key, q in rec["questions"].items():
            if q["gold"] is None:
                continue
            ans = rec["answers"][key]
            det = ans.get("details") or {}
            fp = (det.get("first_pass") or {}).get("probabilities")
            at = (det.get("after_thought") or {}).get("probabilities")
            th = det.get("thought") or {}
            used_think = bool(th.get("used"))

            if q["type"] == "score" and not score_think:
                probs = fp if fp else ans.get("probabilities", {})
                used_think = False
                toks = 0
            elif used_think and fp and at:
                probs = {k: (1.0 - mix_val) * fp.get(k, 0.0) + mix_val * at.get(k, 0.0) for k in set(fp) | set(at)}
                toks = int(th.get("tokens", 0))
            else:
                if q["type"] in ("noul", "bool"):
                    p = float(ans["noul"])
                    probs = {"true": p, "false": 1.0 - p}
                else:
                    probs = {str(k): float(v) for k, v in ans["probabilities"].items()}
                toks = int(th.get("tokens", 0)) if used_think else 0

            if q["type"] in ("noul", "bool") and "yes" in probs:
                probs = {"true": probs["yes"], "false": probs.get("no", 1.0 - probs["yes"])}
            pred = max(probs, key=probs.get)
            rows.append({
                "id": str(rec["id"]),
                "key": key,
                "type": q["type"],
                "gold": str(q["gold"]),
                "pred": pred,
                "probs": probs,
                "conf": probs[pred],
                "correct": pred == str(q["gold"]),
                "thought": used_think,
                "tokens": toks,
                "timing_ms": None,
            })
    overall = _single_metrics(rows)
    ood_hard = _single_metrics([r for r in rows if slices.get(r["id"]) == "OOD_domain_hard"])
    return overall, ood_hard


def main() -> None:
    res = ROOT / "results_4090"
    slices = json.loads((ROOT / "data" / "ood_slices.json").read_text(encoding="utf-8"))["id_to_slice"]
    summary = {}
    for name, fn in [
        ("BF16", "bf16_ref_g09.jsonl"),
        ("Q8_0_W8A8", "ctrl_q8_cuda4090_g09.jsonl"),
        ("Q4_K_M_W4A8", "ctrl_q4km_g09.jsonl"),
    ]:
        p = res / fn
        m_def, o_def = eval_policy(p, slices, score_think=True, mix_val=0.75)
        m_m10, o_m10 = eval_policy(p, slices, score_think=True, mix_val=1.00)
        m_ta1, o_ta1 = eval_policy(p, slices, score_think=False, mix_val=1.00)
        summary[name] = {
            "default_g09_mix075": {"overall": m_def, "ood_hard": o_def},
            "pure_think_mix100": {"overall": m_m10, "ood_hard": o_m10},
            "type_aware_pure_think": {"overall": m_ta1, "ood_hard": o_ta1},
        }
        print(f"=== {name} ===")
        print(f"  Default (g=0.9, mix=0.75)       : Acc={m_def['accuracy_pct']:5.2f}% | OOD_Hard={o_def['accuracy_pct']:5.1f}% | Brier={m_def['brier']:.4f} | Tok={m_def['mean_thought_tokens']:5.1f}")
        print(f"  + Pure-Think (mix=1.00)         : Acc={m_m10['accuracy_pct']:5.2f}% | OOD_Hard={o_m10['accuracy_pct']:5.1f}% | Brier={m_m10['brier']:.4f} | Tok={m_m10['mean_thought_tokens']:5.1f}")
        print(f"  + TypeAware + Pure-Think (Ours) : Acc={m_ta1['accuracy_pct']:5.2f}% | OOD_Hard={o_ta1['accuracy_pct']:5.1f}% | Brier={m_ta1['brier']:.4f} | Tok={m_ta1['mean_thought_tokens']:5.1f}")

    out_path = res / "autothink_policy_ablation.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved ablation JSON to {out_path}")


if __name__ == "__main__":
    main()
