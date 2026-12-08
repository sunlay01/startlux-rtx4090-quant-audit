#!/usr/bin/env python3
"""
Fusion-Aware Mixed-Precision GGUF Recipe Generator for StartLux-Prism (W4A8 path).

Respects two verified source-code invariants of `StartLux-Prism/startlux_prism/kernels/w4a8.py`:
  1. Whitelist: Only `Q4_K` and `Q6_K` are accepted by `w4a8.py:repack()` (Q8_0/Q5_K raise ValueError!).
  2. Fusion groups (`segments()`):
       - MLP gate+up:     `blk.{i}.ffn_gate.weight` + `blk.{i}.ffn_up.weight` (fused GEMM)
       - MLP down:        `blk.{i}.ffn_down.weight` (standalone GEMM)
       - Full-Attn QKV:   `blk.{i}.attn_q.weight` + `attn_k.weight` + `attn_v.weight` (fused GEMM)
       - Full-Attn O:     `blk.{i}.attn_output.weight` (standalone GEMM)
       - GDN (Linear) In: `blk.{i}.attn_qkv.weight` + `attn_gate.weight` + `ssm_beta.weight` + `ssm_alpha.weight` (fused GEMM)
       - GDN Out:         `blk.{i}.ssm_out.weight` (standalone GEMM)
     Promoting an entire fused group together to `q6_k` preserves single-kernel fusion with ZERO extra GEMM launches!

Usage:
  python build_mp_recipe.py --n-layers 32 --preset full_attn_q6k --bf16-gguf model-BF16.gguf --out-gguf model-OOD-MP.gguf --imatrix data/ood_calib.imatrix
  python build_mp_recipe.py --n-layers 32 --sensitivity sensitivity.json --budget-groups 12 --bf16-gguf ... --out-gguf ...
"""
from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path

PRISM_W4A8_ALLOWED = {"q4_k", "q6_k"}


def fused_groups(n_layers: int, attn_interval: int = 4) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for i in range(n_layers):
        is_attn = ((i + 1) % attn_interval == 0)
        groups[f"L{i:02d}_ffn_gu"] = [f"blk\\.{i}\\.ffn_gate\\.weight", f"blk\\.{i}\\.ffn_up\\.weight"]
        groups[f"L{i:02d}_ffn_down"] = [f"blk\\.{i}\\.ffn_down\\.weight"]
        if is_attn:
            groups[f"L{i:02d}_attn_qkv"] = [
                f"blk\\.{i}\\.attn_q\\.weight",
                f"blk\\.{i}\\.attn_k\\.weight",
                f"blk\\.{i}\\.attn_v\\.weight",
            ]
            groups[f"L{i:02d}_attn_o"] = [f"blk\\.{i}\\.attn_output\\.weight"]
        else:
            groups[f"L{i:02d}_gdn_in"] = [
                f"blk\\.{i}\\.attn_qkv\\.weight",
                f"blk\\.{i}\\.attn_gate\\.weight",
                f"blk\\.{i}\\.ssm_beta\\.weight",
                f"blk\\.{i}\\.ssm_alpha\\.weight",
            ]
            groups[f"L{i:02d}_gdn_out"] = [f"blk\\.{i}\\.ssm_out\\.weight"]
    return groups


def select_preset(preset: str, n_layers: int, attn_interval: int = 4) -> list[str]:
    attn_layers = [i for i in range(n_layers) if (i + 1) % attn_interval == 0]
    if preset == "full_attn_q6k":
        # Protect all Full-Attention layers (bidirectional prompt & final readout layers) + their ffn_down
        sel = []
        for i in attn_layers:
            sel.extend([f"L{i:02d}_attn_qkv", f"L{i:02d}_attn_o", f"L{i:02d}_ffn_down"])
        return sel
    if preset == "bookend_readout_q6k":
        # Protect first 2 layers, last 2 layers (incl. final full-attn readout), and all full-attn outputs
        sel = []
        for i in sorted({0, 1, n_layers - 2, n_layers - 1}):
            sel.extend([f"L{i:02d}_ffn_gu", f"L{i:02d}_ffn_down"])
            if (i + 1) % attn_interval == 0:
                sel.extend([f"L{i:02d}_attn_qkv", f"L{i:02d}_attn_o"])
            else:
                sel.extend([f"L{i:02d}_gdn_in", f"L{i:02d}_gdn_out"])
        for i in attn_layers:
            g = f"L{i:02d}_attn_o"
            if g not in sel:
                sel.append(g)
        return sel
    raise ValueError(f"Unknown preset: {preset}")


def build_command(
    bf16_gguf: str,
    out_gguf: str,
    selected_groups: list[str],
    all_groups: dict[str, list[str]],
    imatrix: str | None = None,
    llama_quantize: str = "llama-quantize",
    promote_type: str = "q6_k",
) -> list[str]:
    if promote_type not in PRISM_W4A8_ALLOWED:
        raise ValueError(f"promote_type {promote_type!r} violates StartLux-Prism W4A8 whitelist {PRISM_W4A8_ALLOWED}")
    cmd = [llama_quantize]
    if imatrix:
        cmd += ["--imatrix", imatrix]
    # Promote selected fused groups to q6_k while keeping base quant Q4_K_S (all remaining projections Q4_K)
    for g in selected_groups:
        if g not in all_groups:
            raise KeyError(f"Unknown fused group {g!r}")
        for pat in all_groups[g]:
            cmd += ["--tensor-type", f"{pat}={promote_type}"]
    # Note: output.weight / token_embd are loaded via `as_q8()` or `dequant()` in Prism, so Q6_K is also safe
    cmd += ["--tensor-type", f"output\\.weight={promote_type}"]
    cmd += [bf16_gguf, out_gguf, "Q4_K_S"]
    return cmd


def main() -> None:
    ap = argparse.ArgumentParser(description="Build StartLux-Prism-compatible fusion-aware GGUF mixed-precision command")
    ap.add_argument("--n-layers", type=int, default=32, help="Number of transformer/GDN blocks (check config.json)")
    ap.add_argument("--attn-interval", type=int, default=4, help="Full-attention interval (default 4 for qwen35)")
    ap.add_argument("--preset", choices=["full_attn_q6k", "bookend_readout_q6k"], default="full_attn_q6k")
    ap.add_argument("--sensitivity", type=Path, default=None, help="Optional JSON {group_id: score} to select Top-K groups")
    ap.add_argument("--budget-groups", type=int, default=16, help="Top-K fused groups when using --sensitivity")
    ap.add_argument("--bf16-gguf", default="model-BF16.gguf")
    ap.add_argument("--out-gguf", default="model-OOD-MP.gguf")
    ap.add_argument("--imatrix", default=None)
    ap.add_argument("--llama-quantize", default="llama-quantize")
    args = ap.parse_args()

    all_g = fused_groups(args.n_layers, args.attn_interval)
    if args.sensitivity:
        scores = json.loads(args.sensitivity.read_text(encoding="utf-8"))
        ranked = sorted(scores.items(), key=lambda kv: float(kv[1]), reverse=True)
        sel = [k for k, _ in ranked[: args.budget_groups] if k in all_g]
    else:
        sel = select_preset(args.preset, args.n_layers, args.attn_interval)

    cmd = build_command(args.bf16_gguf, args.out_gguf, sel, all_g, args.imatrix, args.llama_quantize)
    print(f"# Selected {len(sel)}/{len(all_g)} fused groups -> Q6_K (0 broken Prism GEMM fusions)")
    print(" ".join(shlex.quote(c) for c in cmd))


if __name__ == "__main__":
    main()
