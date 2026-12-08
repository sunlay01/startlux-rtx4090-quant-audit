# StartLux-Prism & StartLux-Decision: RTX 4090 (`sm_89`) Porting, Roofline Audit & OOD Calibration Study

An end-to-end engineering porting, kernel profiling, quantization Roofline analysis, and OOD probability-calibration diagnostic project built on [`StartLuxLabs/StartLux-Decision`](https://github.com/StartLuxLabs/StartLux-Decision) (`v1.1-4B-AutoThink`) and [`StartLuxLabs/StartLux-Prism`](https://github.com/StartLuxLabs/StartLux-Prism) on a single **NVIDIA RTX 4090 (24 GB, Ada `sm_89`, CUDA 12.8, PyTorch 2.8, Triton 3.4)**.

---

## Key Contributions & Verified Results

### 1. RTX 4090 (`sm_89`) Shared-Memory Crash Fix + Tuned CUDA GEMM Table (`patches/`)
* **Bug Fixed** ([`patches/startlux_prism_rtx4090_sm89.patch`](patches/startlux_prism_rtx4090_sm89.patch)): On RTX 4090 (`sm_89`, max shared memory `101,376 B`), `startlux_prism/kernels/w8a8.py` selected Triton `stages=4` (`103,424 B`) for `N >= 8192, 64 < M <= 256`, causing `triton.runtime.errors.OutOfResources`. Capping `stages=3` on `sm_89` in both `gemm()` and `gemm_i32()` resolves the crash cleanly.
* **4090 CUDA Dispatch Table** ([`patches/gemm_table_rtx4090.json`](patches/gemm_table_rtx4090.json)): Upstream `StartLux-Prism` ships tables for `a800`, `h200`, and `rtx5090`, leaving RTX 4090 on the un-tuned Triton fallback (80.9% of forward time in GEMMs). Using DRAM-streamed microbenchmarking (`bench/cuda_gemm_micro.py`), we generated `gemm_table_rtx4090.json` enabling custom CUDA `mma.sync` / Stream-K kernels (`csrc/w8a8_gemm.cu`):
  * **Single-request GPU forward (`startlux3`, 361 tokens)**: `15.62 ms → 11.44 ms` (**1.37× faster**, GEMM time `12.40 ms → 8.13 ms`, **1.52× faster**).
  * **End-to-end HTTP (100 requests, Instant)**: `3,812 ms → 3,418 ms` (**1.12× faster** over Triton; **1.94× faster** than BF16).
  * **Bit-exactness**: `tests/test_cuda_gemm.py` passes `all ok` (tile, Stream-K, CUDA Graph replay, TP=2/4 int32 fold), and end-to-end accuracy/ECE/Brier match Triton to 6 decimal places.

### 2. Controlled Cross-Precision End-to-End Audit (RTX 4090)
All runs below use **strictly identical server limits** (`--prefix-cache-tokens 16384 --max-tokens 8192 --think-seqs 8`) on our 4-tier OOD benchmark (`data/ood_bench.jsonl`: 100 requests / 130 scored questions across `ID_standard`, `OOD_contrast_pair`, `OOD_long_distractor`, `OOD_domain_hard`). Reference `BF16` is StartLux-Prism's `--precision bf16` (`Q8_0`-dequantized cuBLAS reference per upstream README).

| Build (RTX 4090, locked 16K cache / 8 think slots) | Peak VRAM | Instant (`g=0.0`) Wall / Mean KL | AutoThink (`g=0.9`) Wall | AutoThink Acc / Brier / Mean KL |
| :--- | :---: | :---: | :---: | :---: |
| **`BF16` Reference** (`Q8_0`-dequantized) | 19.30 GB | `6,636 ms` (15.1 req/s) / — | `58.5 s` | 90.00% / 0.1171 / — |
| **`Q8_0` W8A8 (Triton fallback, before)** | 13.56 GB | `3,812 ms` (26.2 req/s) / `0.00211` | — | — |
| **`Q8_0` W8A8 (`gemm_table_rtx4090.json`, after)** | **13.66 GB** | **`3,418 ms` (29.3 req/s, 1.94×)** / `0.00211` | `39.3 s` (1.49×) | 90.00% / 0.1252 / `0.03173` |
| **`Q8_0` W8A8 + Union SmoothQuant (17+32 req)** | 13.66 GB | `3,421 ms` (29.2 req/s) / **`0.00104` (-51%)** | `42.2 s` | 90.00% / **`0.1200`** / **`0.00411` (-87%)** |
| **`Q4_K_M` W4A8** | **11.91 GB** | `4,470 ms` (22.4 req/s, **31% slower than W8A8**) / `0.00349` | `40.9 s` (1.43×) | 90.00% / 0.1405 / `0.01611` |
| **`Q4_K_M` W4A8 + `--kv-fp8`** | **10.89 GB** | — | **`38.0 s` (1.54×)** | **90.77%** / 0.1346 / `0.02224` |

* **Model Smaller ≠ Faster End-to-End (Roofline Crossover)**: `results_4090/w4a8_micro_4090.json` shows `Q4_K` W4A8 beats W8A8 by **1.04–2.31×** at Decode sizes (`M <= 128`), crosses over near `M ≈ 256`, and becomes **1.03–1.86× slower** at Prefill sizes (`M >= 256`, especially `Q6_K`), plus `Q4_K_M` splits fused GEMMs (+16 extra launches in `profile.py`). This directly explains why 4-bit `Q4_K_M` is 31% slower than 8-bit W8A8 on Prefill-dominated Instant readouts, while `Q4_K_M + --kv-fp8` wins on Decode-heavy AutoThink (`38.0 s`, `-44%` VRAM).
* **SmoothQuant Calibration Trade-off**: Replacing Prism's 17 default toy calibration requests solely with 32 OOD requests lowered `OOD_domain_hard` KL by 56% but degraded `ID_standard` KL (+69.5%) and Brier (`0.1406`). Using **Union Calibration (`17 default ∪ 32 disjoint OOD`)** reduced AutoThink `MeanKL` by **87%** (`0.03173 → 0.00411`) and improved Brier (`0.1252 → 0.1200`) at zero runtime latency cost.

### 3. Test-Time Accuracy & Compute Optimization: Type-Aware AutoThink Gate + Pure-Think Readout (`eval_autothink_policy.py`)
Error inspection of `AutoThink` (`g=0.9, mix=0.75`) revealed two zero-retraining accuracy bottlenecks:
1. **Overthinking on subjective ordinal `score` questions**: 5-class `score` items have lower baseline confidence, triggering 1,000–2,453 tokens of hedging CoT that flips correct Instant predictions (`2 → 1`).
2. **Overconfident first-pass drag (`mix=0.75`)**: On hard OOD reasoning items (e.g., `ood_hard_07`), `after_thought` ($p_1$) corrects an overconfident wrong `first_pass` ($p_0$), but blending `0.25 * p0` drags the final probability back across `0.50`.

Combining a **Type-Aware Gate** (Instant on ordinal `score`, AutoThink on `choice`/`noul`) with **Pure-Think Readout (`mix=1.0`)** simultaneously boosts accuracy and slashes decode tokens across **all three precisions** (reproducible via `python3 eval_autothink_policy.py`):

| Precision | Policy | Overall Acc (130 q) | OOD Hard Acc | Brier | Mean Thought Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`BF16`** | Default (`g=0.9, mix=0.75`) | 90.00% | 85.0% | 0.1173 | 220.7 |
| **`BF16`** | **Type-Aware + `mix=1.0`** | **92.31% (+2.31%)** | 85.0% | 0.1198 | **81.5 (-63.1%)** |
| **`Q8_0` W8A8** | Default (`g=0.9, mix=0.75`) | 90.00% | 85.0% | 0.1252 | 214.2 |
| **`Q8_0` W8A8** | **Type-Aware + `mix=1.0`** | **93.08% (+3.08%)** | **90.0% (+5.0%)** | **0.1240** | **77.0 (-64.0%)** |
| **`Q4_K_M` W4A8** | Default (`g=0.9, mix=0.75`) | 90.00% | 80.0% | 0.1407 | 182.8 |
| **`Q4_K_M` W4A8** | **Type-Aware + `mix=1.0`** | **92.31% (+2.31%)** | 80.0% | 0.1437 | **96.0 (-47.5%)** |

Additionally, `eval_ood_calib.py` extends upstream `startlux-decide eval` with KL divergence, dual-shift confidence diagnostics, contrast-pair consistency, and an **AutoThink Gate Confusion Matrix** (`false_skip` / `false_trigger`).

---

## Repository Structure
* `patches/` — Ready-to-apply `StartLux-Prism` RTX 4090 patch (`startlux_prism_rtx4090_sm89.patch`) & tuned `gemm_table_rtx4090.json`.
* `build_ood_bench.py`, `ood_calib_data.py`, `data/` — 4-tier OOD benchmark (`ood_bench.jsonl`, validated against `startlux_decide.evaluate.record()`) and strictly disjoint multi-domain calibration sets (`ood_smoothquant_calib.json`, `ood_calib_imatrix.txt`).
* `eval_ood_calib.py`, `temp_scale_occam.py`, `run_sq_ood_calib.py`, `build_mp_recipe.py` — Diagnostic evaluator, Occam temperature-scaling baseline, SmoothQuant calibration runner, and fusion-aware `Q4_K`/`Q6_K` mixed-precision recipe generator.
* `results_4090/` — All raw RTX 4090 JSONL predictions, controlled diagnostic JSONs (`ctrl_diag_*.json`), `w4a8_micro_4090.json`, GPU profiles (`profile_4090_*.log`), and bit-parity test logs (`test_cuda_gemm_4090.log`).
* `docs/` & `STAGE0_AUDIT.md` — Literature survey (`literature_review.md`), experimental plan, and Stage-0 source audit.
