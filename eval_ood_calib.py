#!/usr/bin/env python3
"""
Stage-0 OOD Calibration & AutoThink Gate Diagnostic Evaluator for StartLux-Decision.

100% compatible with the JSONL prediction files emitted by `startlux-decide eval`:
  python eval_ood_calib.py --base bf16.jsonl --quant q4km.jsonl [--slices slices.json] [--out report.json]

Adds four OOD & inference-reliability diagnostics missing from upstream `evaluate.py`:
  1. Distribution-level KL(P_base || P_quant) (mean, P95, max).
  2. Dual-shift confidence diagnostics: mean confidence delta on correct vs incorrect answers.
  3. AutoThink Gate Confusion Matrix (both_think, both_instant, false_skip, false_trigger),
     including accuracy drop caused specifically by false skips and extra tokens/ms from false triggers.
  4. Optional slice/environment breakdown (ID vs Contrast-Pair vs Long-Context vs Domain-OOD)
     and paired Contrast-Pair consistency (both items in a pair answered correctly).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

EPS = 1e-7
ECE_BINS = 10


def _prediction(q_type: str, ans: dict[str, Any]) -> tuple[str, dict[str, float]]:
    if q_type in ("noul", "bool"):
        p = float(ans["noul"])
        return ("true" if p >= 0.5 else "false"), {"true": p, "false": 1.0 - p}
    probs = {str(k): float(v) for k, v in ans["probabilities"].items()}
    if q_type == "score":
        return max(probs, key=probs.get), probs
    return str(ans["choice"]), probs


def _extract_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for rec in records:
        if rec.get("status") != "ok":
            continue
        timing_ms = rec.get("timing_ms")
        if isinstance(timing_ms, dict):
            timing_val = timing_ms.get("wall", timing_ms.get("total", timing_ms.get("total_ms")))
        else:
            timing_val = timing_ms
        for key, q in (rec.get("questions") or {}).items():
            if q.get("gold") is None:
                continue
            ans = rec["answers"][key]
            pred, probs = _prediction(q["type"], ans)
            thought = (ans.get("details") or {}).get("thought") or {}
            rows.append({
                "id": str(rec["id"]),
                "key": str(key),
                "type": q["type"],
                "gold": str(q["gold"]),
                "pred": pred,
                "probs": probs,
                "conf": probs.get(pred, 0.0),
                "correct": pred == str(q["gold"]),
                "thought": thought.get("used"),
                "tokens": int(thought.get("tokens", 0) or 0),
                "timing_ms": float(timing_val) if timing_val is not None else None,
            })
    return rows


def _kl(p: dict[str, float], q: dict[str, float]) -> float:
    keys = set(p) | set(q)
    total = 0.0
    for k in keys:
        pk = max(min(p.get(k, 0.0), 1.0), EPS)
        qk = max(min(q.get(k, 0.0), 1.0), EPS)
        total += pk * math.log(pk / qk)
    return max(0.0, total)


def _single_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    bins = [[0, 0.0, 0.0] for _ in range(ECE_BINS)]
    brier = 0.0
    nll = 0.0
    for r in rows:
        b = bins[min(int(r["conf"] * ECE_BINS), ECE_BINS - 1)]
        b[0] += 1
        b[1] += r["conf"]
        b[2] += 1.0 if r["correct"] else 0.0
        brier += sum((p - (1.0 if lbl == r["gold"] else 0.0)) ** 2 for lbl, p in r["probs"].items())
        if r["gold"] not in r["probs"]:
            brier += 1.0
        nll += -math.log(max(r["probs"].get(r["gold"], 0.0), EPS))

    correct_confs = [r["conf"] for r in rows if r["correct"]]
    wrong_confs = [r["conf"] for r in rows if not r["correct"]]
    gated = [r for r in rows if r["thought"] is not None]
    out = {
        "n": n,
        "accuracy_pct": round(100.0 * sum(r["correct"] for r in rows) / n, 3),
        "ece_pct": round(100.0 * sum(abs(c - k) for _, c, k in bins) / n, 3),
        "brier": round(brier / n, 5),
        "nll": round(nll / n, 5),
        "mean_conf_correct": round(sum(correct_confs) / len(correct_confs), 4) if correct_confs else None,
        "mean_conf_wrong": round(sum(wrong_confs) / len(wrong_confs), 4) if wrong_confs else None,
    }
    if gated:
        thinking = [r for r in gated if r["thought"]]
        out["thought_rate_pct"] = round(100.0 * len(thinking) / len(gated), 2)
        out["mean_thought_tokens"] = round(sum(r["tokens"] for r in gated) / len(gated), 2)
    # Deduplicate request-level wall time by request id (avoid double-counting multi-question requests)
    seen_req_ms: dict[str, float] = {}
    for r in rows:
        if r["timing_ms"] is not None and r["id"] not in seen_req_ms:
            seen_req_ms[r["id"]] = r["timing_ms"]
    if seen_req_ms:
        out["mean_req_ms"] = round(sum(seen_req_ms.values()) / len(seen_req_ms), 2)
    return out


def _paired_diagnostics(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"paired_n": 0}
    kls = sorted(_kl(a["probs"], b["probs"]) for a, b in pairs)
    dps = [
        max(abs(a["probs"].get(k, 0.0) - b["probs"].get(k, 0.0)) for k in set(a["probs"]) | set(b["probs"]))
        for a, b in pairs
    ]
    out: dict[str, Any] = {
        "paired_n": n,
        "base": _single_metrics([a for a, _ in pairs]),
        "quant": _single_metrics([b for _, b in pairs]),
        "label_agreement_pct": round(100.0 * sum(a["pred"] == b["pred"] for a, b in pairs) / n, 3),
        "mean_kl": round(sum(kls) / n, 6),
        "p95_kl": round(kls[min(int(0.95 * n), n - 1)], 6),
        "max_kl": round(kls[-1], 6),
        "mean_max_abs_dp": round(sum(dps) / n, 5),
        "max_abs_dp": round(max(dps), 5),
    }

    # AutoThink Gate Confusion Matrix (Base = ground-truth gate behavior)
    gated = [(a, b) for a, b in pairs if a["thought"] is not None and b["thought"] is not None]
    if gated:
        both_think = [(a, b) for a, b in gated if a["thought"] and b["thought"]]
        both_instant = [(a, b) for a, b in gated if (not a["thought"]) and (not b["thought"])]
        false_skip = [(a, b) for a, b in gated if a["thought"] and (not b["thought"])]
        false_trigger = [(a, b) for a, b in gated if (not a["thought"]) and b["thought"]]
        base_think_n = len(both_think) + len(false_skip)
        base_inst_n = len(both_instant) + len(false_trigger)
        out["autothink_gate"] = {
            "gated_n": len(gated),
            "gate_agreement_pct": round(100.0 * (len(both_think) + len(both_instant)) / len(gated), 2),
            "both_think": len(both_think),
            "both_instant": len(both_instant),
            "false_skip_count": len(false_skip),
            "false_skip_rate_given_base_think_pct": round(100.0 * len(false_skip) / base_think_n, 2) if base_think_n else 0.0,
            "false_skip_acc_base_pct": round(100.0 * sum(a["correct"] for a, _ in false_skip) / len(false_skip), 2) if false_skip else None,
            "false_skip_acc_quant_pct": round(100.0 * sum(b["correct"] for _, b in false_skip) / len(false_skip), 2) if false_skip else None,
            "false_trigger_count": len(false_trigger),
            "false_trigger_rate_given_base_instant_pct": round(100.0 * len(false_trigger) / base_inst_n, 2) if base_inst_n else 0.0,
            "false_trigger_extra_tokens": sum(b["tokens"] - a["tokens"] for a, b in false_trigger),
        }
    return out


def evaluate_files(base_records: list[dict[str, Any]], quant_records: list[dict[str, Any]],
                   slice_map: dict[str, str] | None = None,
                   contrast_pairs: list[list[str]] | None = None) -> dict[str, Any]:
    base_map = {(r["id"], r["key"]): r for r in _extract_rows(base_records)}
    pairs = []
    for qb in _extract_rows(quant_records):
        ba = base_map.get((qb["id"], qb["key"]))
        if ba is not None and ba["gold"] == qb["gold"]:
            pairs.append((ba, qb))

    report: dict[str, Any] = {"overall": _paired_diagnostics(pairs)}
    if slice_map:
        by_slice: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for ba, qb in pairs:
            by_slice[slice_map.get(ba["id"], "unassigned")].append((ba, qb))
        report["by_slice"] = {s: _paired_diagnostics(ps) for s, ps in sorted(by_slice.items())}

    if contrast_pairs:
        by_id_base = defaultdict(list)
        by_id_quant = defaultdict(list)
        for ba, qb in pairs:
            by_id_base[ba["id"]].append(ba["correct"])
            by_id_quant[qb["id"]].append(qb["correct"])
        valid, base_both, quant_both = 0, 0, 0
        for id1, id2 in contrast_pairs:
            id1, id2 = str(id1), str(id2)
            if id1 in by_id_base and id2 in by_id_base:
                valid += 1
                if all(by_id_base[id1]) and all(by_id_base[id2]):
                    base_both += 1
                if all(by_id_quant[id1]) and all(by_id_quant[id2]):
                    quant_both += 1
        report["contrast_pair_consistency"] = {
            "pairs": valid,
            "base_both_correct_pct": round(100.0 * base_both / valid, 2) if valid else None,
            "quant_both_correct_pct": round(100.0 * quant_both / valid, 2) if valid else None,
        }
    return report


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _self_test() -> None:
    base = [
        {"id": "p1_a", "status": "ok", "timing_ms": 20.0,
         "questions": {"q": {"type": "choice", "gold": "A"}},
         "answers": {"q": {"choice": "A", "probabilities": {"A": 0.94, "B": 0.06},
                           "details": {"thought": {"used": False, "tokens": 0}}}}},
        {"id": "p1_b", "status": "ok", "timing_ms": 180.0,
         "questions": {"q": {"type": "choice", "gold": "B"}},
         "answers": {"q": {"choice": "B", "probabilities": {"A": 0.25, "B": 0.75},
                           "details": {"thought": {"used": True, "tokens": 42}}}}},
    ]
    quant = [
        {"id": "p1_a", "status": "ok", "timing_ms": 160.0,
         "questions": {"q": {"type": "choice", "gold": "A"}},
         "answers": {"q": {"choice": "A", "probabilities": {"A": 0.85, "B": 0.15},
                           "details": {"thought": {"used": True, "tokens": 35}}}}},
        {"id": "p1_b", "status": "ok", "timing_ms": 18.0,
         "questions": {"q": {"type": "choice", "gold": "B"}},
         "answers": {"q": {"choice": "A", "probabilities": {"A": 0.92, "B": 0.08},
                           "details": {"thought": {"used": False, "tokens": 0}}}}},
    ]
    rep = evaluate_files(base, quant, slice_map={"p1_a": "ID", "p1_b": "OOD_contrast"}, contrast_pairs=[["p1_a", "p1_b"]])
    assert rep["overall"]["autothink_gate"]["false_skip_count"] == 1
    assert rep["overall"]["autothink_gate"]["false_trigger_count"] == 1
    assert rep["contrast_pair_consistency"]["base_both_correct_pct"] == 100.0
    assert rep["contrast_pair_consistency"]["quant_both_correct_pct"] == 0.0
    print("SELF-TEST PASSED:\n" + json.dumps(rep, ensure_ascii=False, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="OOD Calibration & AutoThink Gate Evaluator for StartLux-Decision")
    ap.add_argument("--base", type=Path, help="Baseline (BF16) JSONL from `startlux-decide eval`")
    ap.add_argument("--quant", type=Path, help="Quantized build JSONL from `startlux-decide eval`")
    ap.add_argument("--slices", type=Path, default=None, help="Optional JSON: {\"id_to_slice\": {...}, \"contrast_pairs\": [[id1, id2], ...]}")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test")
    args = ap.parse_args()

    if args.self_test:
        _self_test()
        return
    if not args.base or not args.quant:
        ap.error("--base and --quant are required unless --self-test is set")

    slice_map, contrast_pairs = None, None
    if args.slices:
        sdata = json.loads(args.slices.read_text(encoding="utf-8"))
        slice_map = sdata.get("id_to_slice")
        contrast_pairs = sdata.get("contrast_pairs")

    rep = evaluate_files(_load_jsonl(args.base), _load_jsonl(args.quant), slice_map, contrast_pairs)
    text = json.dumps(rep, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
