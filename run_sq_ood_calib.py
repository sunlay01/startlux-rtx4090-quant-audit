#!/usr/bin/env python3
"""
Compute a SmoothQuant activation-range calibration file (`--calib`) for StartLux-Prism W8A8
using our strictly disjoint 32-request Multi-Environment OOD calibration set
(`data/ood_smoothquant_calib.json`), instead of Prism's built-in 17 tiny toy requests.

Usage on RTX 4090:
  python3 run_sq_ood_calib.py <Q8_0.gguf> <model_dir> <out_calib.pt>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "StartLux-Prism"))


def main() -> None:
    if len(sys.argv) < 4:
        sys.exit("Usage: run_sq_ood_calib.py <Q8_0.gguf> <model_dir> <out_calib.pt> [--union]")
    gguf_path, model_dir, out_calib = sys.argv[1:4]
    use_union = "--union" in sys.argv[4:]

    import startlux_prism.calibration as prism_calib  # type: ignore
    from startlux_prism import progress as P  # type: ignore
    from startlux_prism.engine.model import CALIB_TOKENS, Engine, Options  # type: ignore

    ood_pairs = json.loads((ROOT / "data" / "ood_smoothquant_calib.json").read_text(encoding="utf-8"))
    if use_union:
        prism_calib.CALIBRATION = list(prism_calib.CALIBRATION) + [(st, qs) for st, qs in ood_pairs]
        print(f"Injected UNION calibration: {len(prism_calib.CALIBRATION)} requests (17 default + {len(ood_pairs)} OOD)", flush=True)
    else:
        prism_calib.CALIBRATION = [(st, qs) for st, qs in ood_pairs]
        print(f"Injected {len(prism_calib.CALIBRATION)} disjoint OOD calibration requests (vs 17 default toy requests)", flush=True)

    P.on()
    t0 = time.perf_counter()
    Engine(gguf_path, model_dir, Options(precision="int8", calib=out_calib, max_tokens=CALIB_TOKENS, prefix_cache=0))
    print(f"Saved OOD SmoothQuant activation ranges to {out_calib} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
