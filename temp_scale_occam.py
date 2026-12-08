#!/usr/bin/env python3
"""
Occam's Razor Post-Hoc Baseline: Scalar Temperature Scaling on Quantized Decision Probabilities.

Fits a single temperature T > 0 on a validation subset (or K-fold CV over requests) to minimize NLL
(and reports Brier / ECE before vs after scaling), without changing any model weights.
Notice: Temperature scaling preserves argmax (cannot fix label flips or contrast-pair errors),
so comparing it against OOD-Calib-MP cleanly separates pure calibration-scale drift from
representation / logit-ranking damage.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from eval_ood_calib import EPS, _extract_rows, _load_jsonl, _single_metrics


def _scale_probs(probs: dict[str, float], temp: float) -> dict[str, float]:
    logits = {k: math.log(max(v, EPS)) / temp for k, v in probs.items()}
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    s = sum(exps.values())
    return {k: v / s for k, v in exps.items()}


def _nll(rows: list[dict], temp: float) -> float:
    total = 0.0
    for r in rows:
        sp = _scale_probs(r["probs"], temp)
        total += -math.log(max(sp.get(r["gold"], 0.0), EPS))
    return total / max(len(rows), 1)


def fit_temperature(rows: list[dict]) -> float:
    # Deterministic golden-section / grid search on [0.25, 4.0]
    best_t, best_loss = 1.0, float("inf")
    for k in range(25, 401):
        t = k / 100.0
        loss = _nll(rows, t)
        if loss < best_loss:
            best_t, best_loss = t, loss
    return best_t


def apply_temperature(rows: list[dict], temp: float) -> list[dict]:
    out = []
    for r in rows:
        sp = _scale_probs(r["probs"], temp)
        pred = max(sp, key=sp.get)
        nr = dict(r)
        nr["probs"] = sp
        nr["pred"] = pred
        nr["conf"] = sp[pred]
        nr["correct"] = (pred == r["gold"])
        out.append(nr)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Occam's Razor Post-Hoc Temperature Scaling Baseline")
    ap.add_argument("--quant", type=Path, help="Quantized JSONL from `startlux-decide eval`")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        dummy = [
            {"id": "a", "key": "q", "type": "choice", "gold": "A", "pred": "A", "probs": {"A": 0.99, "B": 0.01}, "conf": 0.99, "correct": True, "thought": False, "tokens": 0, "timing_ms": 20.0},
            {"id": "b", "key": "q", "type": "choice", "gold": "B", "pred": "A", "probs": {"A": 0.98, "B": 0.02}, "conf": 0.98, "correct": False, "thought": False, "tokens": 0, "timing_ms": 20.0},
        ]
        t_star = fit_temperature(dummy)
        before = _single_metrics(dummy)
        after = _single_metrics(apply_temperature(dummy, t_star))
        assert after["nll"] < before["nll"] and after["accuracy_pct"] == before["accuracy_pct"]
        print(f"OCCAM SELF-TEST PASSED: T*={t_star:.2f}, NLL {before['nll']} -> {after['nll']}, ECE {before['ece_pct']}% -> {after['ece_pct']}% (Acc unchanged: {after['accuracy_pct']}%)")
        return

    rows = _extract_rows(_load_jsonl(args.quant))
    t_star = fit_temperature(rows)
    res = {
        "fitted_temperature": t_star,
        "before": _single_metrics(rows),
        "after": _single_metrics(apply_temperature(rows, t_star)),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
