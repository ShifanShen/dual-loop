#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <local_model_path> [model_style] [max_problems]" >&2
  echo "Example: $0 /models/Qwen2.5-Coder-7B-Instruct CodeQwenInstruct 1055" >&2
  exit 2
fi

LOCAL_MODEL_PATH="$1"
MODEL_STYLE="${2:-CodeQwenInstruct}"
MAX_PROBLEMS="${3:-1055}"
UV_BIN="${UV_BIN:-$(type -P uv || echo uv)}"
TP_SIZE="${TP_SIZE:-1}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
RELEASE_VERSION="${RELEASE_VERSION:-release_v6}"
SUITE_OUTPUT_ROOT="${SUITE_OUTPUT_ROOT:-output/neurips27_v2_suite}"

echo "============================================================"
echo "NeurIPS 2027 Dual-Loop v2 Full Compute-Matched Master Suite"
echo "Model:        $LOCAL_MODEL_PATH ($MODEL_STYLE)"
echo "Benchmark:    $RELEASE_VERSION (max_problems=$MAX_PROBLEMS)"
echo "Output Root:  $SUITE_OUTPUT_ROOT"
echo "============================================================"

"$UV_BIN" run python scripts/run_dual_loop_rq_suite.py \
  --local_model_path "$LOCAL_MODEL_PATH" \
  --model_style "$MODEL_STYLE" \
  --release_version "$RELEASE_VERSION" \
  --max_problems "$MAX_PROBLEMS" \
  --suite_output_root "$SUITE_OUTPUT_ROOT" \
  --tensor_parallel_size "$TP_SIZE" \
  --max_model_len "$MAX_MODEL_LEN" \
  --enable_prefix_caching \
  --spec_max_iters 3 \
  --repair_max_iters 3 \
  --spec_score_threshold 90 \
  --attribution_mode conservative \
  --attribution_sas_threshold 78 \
  --attribution_spec_margin 3 \
  --codegen_num_candidates 2 \
  --repair_num_candidates 3 \
  --contract_search_population_size 1 \
  --contract_search_rounds 0 \
  --include_pipeline_ablations \
  --include_neurips27_v2_ablations
