#!/usr/bin/env bash
# ==============================================================================
# Turnkey RTX 4090 (24GB) Experiment Runner for StartLux-Decision x OOD Quantization
# Covers:
#   Stage 1: Baseline Reproduction (BF16 vLLM vs StartLux-Prism Q8_0 W8A8 vs Q4_K_M W4A8) + nsys Profiling
#   Stage 2: 4-Tier OOD Calibration & AutoThink Gate Failure Diagnosis
#   Stage 3: OOD-Calib-MP (Disjoint OOD imatrix + Fusion-Aware Q4_K/Q6_K Mixed-Precision GGUF)
#            + Occam's Razor Temperature Scaling Baseline
#
# Run on rented Linux RTX 4090 box (CUDA 12.6/13 + Python 3.12) after syncing this folder.
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${MODELS_DIR:-$HOME/models/startlux}"
RESULTS_DIR="${RESULTS_DIR:-$ROOT_DIR/results_4090}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp}"
MODEL_NAME="${MODEL_NAME:-StartLux-Decision-v1.1-4B-AutoThink}"
GATE="${GATE:-0.9}"

mkdir -p "$MODELS_DIR" "$RESULTS_DIR"

echo "=== [Step 1] Download 4B BF16 + GGUF (Q8_0, Q4_K_M) ==="
# Uncomment on 4090 machine:
# hf download "startlux-models/${MODEL_NAME}" --local-dir "$MODELS_DIR/${MODEL_NAME}"
# hf download "startlux-models/${MODEL_NAME}-GGUF" "${MODEL_NAME}-Q8_0.gguf" --local-dir "$MODELS_DIR/${MODEL_NAME}-GGUF"
# hf download "startlux-models/${MODEL_NAME}-GGUF" "${MODEL_NAME}-Q4_K_M.gguf" --local-dir "$MODELS_DIR/${MODEL_NAME}-GGUF"
# cp "$MODELS_DIR/${MODEL_NAME}"/*.json "$MODELS_DIR/${MODEL_NAME}"/*.jinja "$MODELS_DIR/${MODEL_NAME}-GGUF/" 2>/dev/null || true

run_eval() {
  local tag="$1"
  local url="$2"
  echo ">>> Evaluating [$tag] at $url (gate=$GATE) ..."
  startlux-decide eval \
    --url "$url" \
    --data "$ROOT_DIR/data/ood_bench.jsonl" \
    --out "$RESULTS_DIR/${tag}.jsonl"
}

echo "=== [Step 2] Evaluate BF16 (vLLM), Q8_0 (Prism W8A8), Q4_K_M (Prism W4A8) ==="
# 1) Start vLLM BF16 on port 8090:
#    startlux-decide launch-vllm --model "$MODELS_DIR/${MODEL_NAME}" --gpus 0 --port 8090
#    run_eval "bf16_vllm" "http://127.0.0.1:8090"
#
# 2) Start StartLux-Prism Q8_0 (W8A8) on port 8091 (with nsys profiling for Stage 1):
#    nsys profile -o "$RESULTS_DIR/prism_q8_w8a8" --trace=cuda,nvtx,osrt \
#      python -m startlux_prism.server --gguf "$MODELS_DIR/${MODEL_NAME}-GGUF/${MODEL_NAME}-Q8_0.gguf" \
#      --model-dir "$MODELS_DIR/${MODEL_NAME}-GGUF" --port 8091
#    run_eval "q8_0_prism" "http://127.0.0.1:8091"
#
# 3) Start StartLux-Prism Q4_K_M (W4A8) on port 8092 (with nsys profiling):
#    nsys profile -o "$RESULTS_DIR/prism_q4km_w4a8" --trace=cuda,nvtx,osrt \
#      python -m startlux_prism.server --gguf "$MODELS_DIR/${MODEL_NAME}-GGUF/${MODEL_NAME}-Q4_K_M.gguf" \
#      --model-dir "$MODELS_DIR/${MODEL_NAME}-GGUF" --port 8092
#    run_eval "q4_km_prism" "http://127.0.0.1:8092"

echo "=== [Step 3] Stage 3: Build OOD imatrix + Fusion-Aware Mixed-Precision GGUF (Q4_K + Q6_K) ==="
# 1) Convert BF16 HF -> BF16 GGUF once:
#    python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$MODELS_DIR/${MODEL_NAME}" --outtype bf16 --outfile "$MODELS_DIR/model-BF16.gguf"
#
# 2) Compute strictly disjoint Multi-Environment OOD imatrix:
#    "$LLAMA_CPP_DIR/build/bin/llama-imatrix" -m "$MODELS_DIR/model-BF16.gguf" \
#      -f "$ROOT_DIR/data/ood_calib_imatrix.txt" -o "$MODELS_DIR/ood_calib.imatrix" -ngl 99
#
# 3) Generate & run Fusion-Aware Mixed-Precision GGUF (check config.json for num_hidden_layers, e.g., 32):
#    eval "$(python "$ROOT_DIR/build_mp_recipe.py" --n-layers 32 --preset full_attn_q6k \
#      --bf16-gguf "$MODELS_DIR/model-BF16.gguf" \
#      --out-gguf "$MODELS_DIR/${MODEL_NAME}-GGUF/${MODEL_NAME}-OOD-MP.gguf" \
#      --imatrix "$MODELS_DIR/ood_calib.imatrix" \
#      --llama-quantize "$LLAMA_CPP_DIR/build/bin/llama-quantize" | tail -n 1)"
#
# 4) Serve OOD-MP on StartLux-Prism (W4A8, zero engine modification!) & evaluate:
#    python -m startlux_prism.server --gguf "$MODELS_DIR/${MODEL_NAME}-GGUF/${MODEL_NAME}-OOD-MP.gguf" \
#      --model-dir "$MODELS_DIR/${MODEL_NAME}-GGUF" --port 8093
#    run_eval "ood_mp_prism" "http://127.0.0.1:8093"

echo "=== [Step 4] Run OOD Calibration & AutoThink Diagnostics + Occam Baseline ==="
# python "$ROOT_DIR/eval_ood_calib.py" --base "$RESULTS_DIR/bf16_vllm.jsonl" --quant "$RESULTS_DIR/q4_km_prism.jsonl" \
#   --slices "$ROOT_DIR/data/ood_slices.json" --out "$RESULTS_DIR/diag_q4km.json"
# python "$ROOT_DIR/eval_ood_calib.py" --base "$RESULTS_DIR/bf16_vllm.jsonl" --quant "$RESULTS_DIR/ood_mp_prism.jsonl" \
#   --slices "$ROOT_DIR/data/ood_slices.json" --out "$RESULTS_DIR/diag_ood_mp.json"
# python "$ROOT_DIR/temp_scale_occam.py" --quant "$RESULTS_DIR/q4_km_prism.jsonl" > "$RESULTS_DIR/occam_temp_q4km.json"

echo "Ready! Uncomment the blocks sequentially on your RTX 4090 box."
