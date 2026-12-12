#!/usr/bin/env bash
# ==============================================================================
# NeurIPS 2027 Dual-Loop v2 — Single RTX 4090 (24 GB) Unattended Master Runner
# ==============================================================================
# Features:
#   1. Dynamic cross-problem wavefront batching on GPU + parallel CPU verifier
#   2. Safe deterministic (temperature=0) SAL/Judge disk cache reuse across runs
#   3. Atomic per-problem (traces_checkpoint.jsonl) & per-run auto-resume:
#      if interrupted at ANY point, re-running the exact same command resumes
#      from the exact unfinished problem without losing progress.
#   4. Isolated OS process per model/stage so 24 GB VRAM is 100% freed between
#      7B/8B/16B-MoE (bf16) and 32B-AWQ / R1-14B-AWQ runs.
#
# Usage:
#   # Full unattended production run (recommended inside tmux / nohup):
#   nohup bash scripts/run_neurips27_single4090_all.sh /models > neurips27_4090.log 2>&1 &
#
#   # 3-minute pre-flight smoke check (4 problems per stage) before full run:
#   SMOKE_TEST=1 bash scripts/run_neurips27_single4090_all.sh /models
# ==============================================================================

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODELS_DIR="${1:-${MODELS_DIR:-/models}}"
MASTER_DIR="${MASTER_DIR:-$ROOT_DIR/output/neurips27_master}"
DATASETS_DIR="${DATASETS_DIR:-$ROOT_DIR/cache/neurips27_datasets}"
GPU_ID="${GPU_ID:-0}"
UV_BIN="${UV_BIN:-$(type -P uv || echo uv)}"
NUM_EVAL_WORKERS="${NUM_EVAL_WORKERS:-8}"
SMOKE_TEST="${SMOKE_TEST:-0}"
AUTO_DOWNLOAD_MODELS="${AUTO_DOWNLOAD_MODELS:-0}"
MODEL_DOWNLOAD_SOURCE="${MODEL_DOWNLOAD_SOURCE:-huggingface}"
SKIP_MISSING_OPTIONAL_MODELS="${SKIP_MISSING_OPTIONAL_MODELS:-1}"

first_existing_dir() {
  for cand in "$@"; do
    if [[ -n "$cand" && -d "$cand" ]]; then
      echo "$cand"
      return 0
    fi
  done
  echo "$1"
}

# Primary & optional model paths (auto-probes common folder names on server)
QWEN_7B_PATH="${QWEN_7B_PATH:-$(first_existing_dir "$MODELS_DIR/Qwen2.5-Coder-7B-Instruct" "$MODELS_DIR/Qwen_Qwen2.5-Coder-7B-Instruct")}"
LLAMA_8B_PATH="${LLAMA_8B_PATH:-$(first_existing_dir "$MODELS_DIR/Llama-3.1-8B-Instruct" "$MODELS_DIR/Meta-Llama-3.1-8B-Instruct")}"
DEEPSEEK_LITE_PATH="${DEEPSEEK_LITE_PATH:-$(first_existing_dir "$MODELS_DIR/DeepSeek-Coder-V2-Lite-Instruct" "$MODELS_DIR/deepseek-coder-6.7b-instruct")}"
QWEN_32B_AWQ_PATH="${QWEN_32B_AWQ_PATH:-$(first_existing_dir "$MODELS_DIR/Qwen2.5-Coder-32B-Instruct-AWQ")}"
R1_14B_AWQ_PATH="${R1_14B_AWQ_PATH:-$(first_existing_dir "$MODELS_DIR/DeepSeek-R1-Distill-Qwen-14B-AWQ" "$MODELS_DIR/deepseek-r1-distill-qwen-14b-awq")}"

DEFAULT_LCB_DISK="$HOME/datasets/livecodebench/code_generation_lite_release_v6"
if [[ -z "${LCB_V6_DATASET_PATH:-}" && -z "${DATASET_PATH:-}" && -d "$DEFAULT_LCB_DISK" ]]; then
  LCB_V6_DATASET_PATH="$DEFAULT_LCB_DISK"
else
  LCB_V6_DATASET_PATH="${LCB_V6_DATASET_PATH:-${DATASET_PATH:-}}"
fi

# Stage toggles (set any to 0 to skip)
RUN_STAGE1_LCB_FULL="${RUN_STAGE1_LCB_FULL:-1}"
RUN_STAGE2_SECONDARY_BENCHMARKS="${RUN_STAGE2_SECONDARY_BENCHMARKS:-1}"
RUN_STAGE3_CROSS_FAMILY="${RUN_STAGE3_CROSS_FAMILY:-1}"
RUN_STAGE4_SCALE_AND_REASONING="${RUN_STAGE4_SCALE_AND_REASONING:-1}"
RUN_STAGE5_POSTPROCESS="${RUN_STAGE5_POSTPROCESS:-1}"

if [[ "$SMOKE_TEST" == "1" ]]; then
  LCB_FULL_N=4
  LCB_STRAT_N=4
  LCB_HARD_N=4
  BCB_HARD_N=4
  MBPP_N=4
  HE_N=4
  WAVEFRONT_7B=4
  WAVEFRONT_32B=2
else
  LCB_FULL_N="${LCB_FULL_N:-1055}"
  LCB_STRAT_N="${LCB_STRAT_N:-300}"
  LCB_HARD_N="${LCB_HARD_N:-200}"
  BCB_HARD_N="${BCB_HARD_N:-148}"
  MBPP_N="${MBPP_N:-399}"
  HE_N="${HE_N:-162}"
  WAVEFRONT_7B="${WAVEFRONT_7B:-24}"
  WAVEFRONT_32B="${WAVEFRONT_32B:-8}"
fi

mkdir -p "$MASTER_DIR/logs" "$MASTER_DIR/stages" "$MASTER_DIR/subsets" "$DATASETS_DIR"

export CUDA_VISIBLE_DEVICES="$GPU_ID"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM="false"
export PYTHONUNBUFFERED="1"

log() {
  printf "[%s] %s\n" "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

resolve_or_prepare_model() {
  local local_path="$1"
  local hf_repo="$2"
  local required="$3"

  if [[ -d "$local_path" ]]; then
    echo "$local_path"
    return 0
  fi
  if [[ "$AUTO_DOWNLOAD_MODELS" == "1" ]]; then
    log "Downloading $hf_repo -> $local_path (source=$MODEL_DOWNLOAD_SOURCE) ..." >&2
    "$UV_BIN" run python -m lcb_runner.dual_loop.model_download \
      --source "$MODEL_DOWNLOAD_SOURCE" \
      --model_id "$hf_repo" \
      --output_dir "$local_path" >&2
    echo "$local_path"
    return 0
  fi
  if [[ "$required" == "1" ]]; then
    log "ERROR: Required primary model directory not found: $local_path"
    log "Pass your models root directory or export QWEN_7B_PATH=/path/to/Qwen2.5-Coder-7B-Instruct (or AUTO_DOWNLOAD_MODELS=1)."
    exit 1
  fi
  return 1
}

run_suite_stage() {
  local stage_name="$1"
  shift
  local stage_dir="$MASTER_DIR/stages/$stage_name"
  local log_file="$MASTER_DIR/logs/${stage_name}.log"
  log ">>> Starting stage: $stage_name (dir: $stage_dir)"
  "$UV_BIN" run python scripts/run_dual_loop_rq_suite.py \
    --suite_dir "$stage_dir" \
    --output_root "$MASTER_DIR/raw_runs" \
    --tensor_parallel_size 1 \
    --num_process_evaluate "$NUM_EVAL_WORKERS" \
    --enable_prefix_caching \
    --use_cache \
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
    "$@" 2>&1 | tee -a "$log_file"
  log "<<< Finished stage: $stage_name"
}

log "======================================================================"
log "NeurIPS 2027 Single-4090 Master Pipeline Initialized"
log "Master Dir : $MASTER_DIR"
log "GPU ID     : $GPU_ID | Smoke Mode: $SMOKE_TEST"
log "======================================================================"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
fi

# ------------------------------------------------------------------------------
# Step 0: Dataset Preparation & Deterministic Subset Selection
# ------------------------------------------------------------------------------
LCB_DATASET_ARGS=()
if [[ -n "$LCB_V6_DATASET_PATH" ]]; then
  LCB_DATASET_ARGS=(--dataset_path "$LCB_V6_DATASET_PATH")
fi

STRAT_300_JSON="$MASTER_DIR/subsets/lcb_v6_stratified_${LCB_STRAT_N}.json"
HARD_200_JSON="$MASTER_DIR/subsets/lcb_v6_hard_${LCB_HARD_N}.json"
if [[ ! -f "$STRAT_300_JSON" ]]; then
  log "Preparing deterministic stratified LCB subset (N=$LCB_STRAT_N)..."
  "$UV_BIN" run python scripts/select_stratified_lcb_subset.py \
    --release_version release_v6 \
    --count "$LCB_STRAT_N" \
    --output_json "$STRAT_300_JSON" \
    "${LCB_DATASET_ARGS[@]}"
fi
if [[ ! -f "$HARD_200_JSON" ]]; then
  log "Preparing deterministic hard LCB subset (N=$LCB_HARD_N)..."
  "$UV_BIN" run python scripts/select_stratified_lcb_subset.py \
    --release_version release_v6 \
    --count "$LCB_HARD_N" \
    --hard_only \
    --output_json "$HARD_200_JSON" \
    "${LCB_DATASET_ARGS[@]}"
fi

STRAT_QIDS="$("$UV_BIN" run python -c "import json; print(json.load(open('$STRAT_300_JSON'))['question_ids_csv'])" | tail -n 1)"
HARD_QIDS="$("$UV_BIN" run python -c "import json; print(json.load(open('$HARD_200_JSON'))['question_ids_csv'])" | tail -n 1)"

HE_DIR="$DATASETS_DIR/humaneval_plus_lcb"
if [[ -d "$HOME/datasets/mbpp_plus_lcb_compatible" && -f "$HOME/datasets/mbpp_plus_lcb_compatible/dataset_dict.json" ]]; then
  MBPP_DIR="$HOME/datasets/mbpp_plus_lcb_compatible"
else
  MBPP_DIR="$DATASETS_DIR/mbpp_plus_lcb"
fi
BCB_HARD_DIR="$DATASETS_DIR/bigcodebench_hard_lcb"

if [[ "$RUN_STAGE2_SECONDARY_BENCHMARKS" == "1" || "$RUN_STAGE3_CROSS_FAMILY" == "1" || "$RUN_STAGE4_SCALE_AND_REASONING" == "1" ]]; then
  if [[ ! -f "$HE_DIR/dataset_dict.json" || ! -s "$HE_DIR/test/data-00000-of-00001.arrow" ]]; then
    log "Preparing HumanEval+ dataset -> $HE_DIR"
    "$UV_BIN" run python scripts/prepare_humaneval_plus_dataset.py --output_dir "$HE_DIR" --force || log "WARN: HumanEval+ preparation skipped (install evalplus if needed)."
  fi
  if [[ ! -f "$MBPP_DIR/dataset_dict.json" || ! -s "$MBPP_DIR/test/data-00000-of-00001.arrow" ]]; then
    log "Preparing MBPP+ dataset -> $MBPP_DIR"
    "$UV_BIN" run python scripts/prepare_mbpp_plus_dataset.py --output_dir "$MBPP_DIR" --force || log "WARN: MBPP+ preparation skipped (install evalplus if needed)."
  fi
  if [[ ! -f "$BCB_HARD_DIR/dataset_dict.json" || ! -s "$BCB_HARD_DIR/test/data-00000-of-00001.arrow" ]]; then
    log "Preparing BigCodeBench-Hard dataset -> $BCB_HARD_DIR"
    "$UV_BIN" run python scripts/prepare_bigcodebench_dataset.py --subset hard --output_dir "$BCB_HARD_DIR" --force || log "WARN: BigCodeBench-Hard preparation skipped."
  fi
fi

# ------------------------------------------------------------------------------
# Stage 1: Primary LCB release_v6 Full 1,055 + All Ablations + Best-of-24 Pool
# ------------------------------------------------------------------------------
if [[ "$RUN_STAGE1_LCB_FULL" == "1" ]]; then
  PRIMARY_MODEL="$(resolve_or_prepare_model "$QWEN_7B_PATH" "Qwen/Qwen2.5-Coder-7B-Instruct" "1")"
  run_suite_stage "s1_lcb_v6_full_qwen7b" \
    --local_model_path "$PRIMARY_MODEL" \
    --model_style CodeQwenInstruct \
    --model_repr Qwen2.5-Coder-7B-Instruct \
    --release_version release_v6 \
    --max_problems "$LCB_FULL_N" \
    --max_model_len 8192 \
    --gpu_memory_utilization 0.92 \
    --wavefront_batch_size "$WAVEFRONT_7B" \
    --include_pipeline_ablations \
    --include_neurips27_v2_ablations \
    "${LCB_DATASET_ARGS[@]}"
fi

# ------------------------------------------------------------------------------
# Stage 2: Spec/API-Heavy & Classic Benchmarks (BigCodeBench-Hard, MBPP+, HE+)
# ------------------------------------------------------------------------------
if [[ "$RUN_STAGE2_SECONDARY_BENCHMARKS" == "1" ]]; then
  PRIMARY_MODEL="$(resolve_or_prepare_model "$QWEN_7B_PATH" "Qwen/Qwen2.5-Coder-7B-Instruct" "1")"
  if [[ -f "$BCB_HARD_DIR/dataset_dict.json" ]]; then
    run_suite_stage "s2a_bcb_hard_qwen7b" \
      --local_model_path "$PRIMARY_MODEL" \
      --model_style CodeQwenInstruct \
      --model_repr Qwen2.5-Coder-7B-BCBHard \
      --dataset_path "$BCB_HARD_DIR" \
      --release_version bigcodebench_hard \
      --max_problems "$BCB_HARD_N" \
      --max_model_len 8192 \
      --wavefront_batch_size "$WAVEFRONT_7B" \
      --suite_preset compact_cross_benchmark
  fi
  if [[ -f "$MBPP_DIR/dataset_dict.json" ]]; then
    run_suite_stage "s2b_mbpp_plus_qwen7b" \
      --local_model_path "$PRIMARY_MODEL" \
      --model_style CodeQwenInstruct \
      --model_repr Qwen2.5-Coder-7B-MBPPPlus \
      --dataset_path "$MBPP_DIR" \
      --release_version mbpp_plus \
      --max_problems "$MBPP_N" \
      --max_model_len 8192 \
      --wavefront_batch_size "$WAVEFRONT_7B" \
      --suite_preset compact_cross_benchmark
  fi
  if [[ -f "$HE_DIR/dataset_dict.json" ]]; then
    run_suite_stage "s2c_humaneval_plus_qwen7b" \
      --local_model_path "$PRIMARY_MODEL" \
      --model_style CodeQwenInstruct \
      --model_repr Qwen2.5-Coder-7B-HEPlus \
      --dataset_path "$HE_DIR" \
      --release_version humaneval_plus \
      --max_problems "$HE_N" \
      --max_model_len 8192 \
      --wavefront_batch_size "$WAVEFRONT_7B" \
      --suite_preset compact_cross_benchmark
  fi
fi

# ------------------------------------------------------------------------------
# Stage 3: Cross-Family Backbones (Llama-3.1-8B & DeepSeek-Coder-V2-Lite)
# ------------------------------------------------------------------------------
if [[ "$RUN_STAGE3_CROSS_FAMILY" == "1" ]]; then
  if LLAMA_MODEL="$(resolve_or_prepare_model "$LLAMA_8B_PATH" "meta-llama/Llama-3.1-8B-Instruct" "0")"; then
    run_suite_stage "s3a_lcb300_llama8b" \
      --local_model_path "$LLAMA_MODEL" \
      --model_style LLaMa3 \
      --model_repr Llama-3.1-8B-Instruct \
      --release_version release_v6 \
      --question_ids "$STRAT_QIDS" \
      --max_problems "$LCB_STRAT_N" \
      --max_model_len 8192 \
      --wavefront_batch_size "$WAVEFRONT_7B" \
      --suite_preset cross_model \
      "${LCB_DATASET_ARGS[@]}"
    if [[ -f "$BCB_HARD_DIR/dataset_dict.json" ]]; then
      run_suite_stage "s3b_bcb_hard_llama8b" \
        --local_model_path "$LLAMA_MODEL" \
        --model_style LLaMa3 \
        --model_repr Llama-3.1-8B-BCBHard \
        --dataset_path "$BCB_HARD_DIR" \
        --release_version bigcodebench_hard \
        --max_problems "$BCB_HARD_N" \
        --max_model_len 8192 \
        --wavefront_batch_size "$WAVEFRONT_7B" \
        --suite_preset cross_model
    fi
  elif [[ "$SKIP_MISSING_OPTIONAL_MODELS" != "1" ]]; then
    log "ERROR: Llama-3.1-8B not found at $LLAMA_8B_PATH"; exit 1
  else
    log "SKIP Stage 3a: Llama-3.1-8B not present at $LLAMA_8B_PATH (set LLAMA_8B_PATH or AUTO_DOWNLOAD_MODELS=1)."
  fi

  if DS_MODEL="$(resolve_or_prepare_model "$DEEPSEEK_LITE_PATH" "deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct" "0")"; then
    run_suite_stage "s3c_lcb300_deepseek_v2_lite" \
      --local_model_path "$DS_MODEL" \
      --model_style DeepSeekCodeInstruct \
      --model_repr DeepSeek-Coder-V2-Lite \
      --trust_remote_code \
      --release_version release_v6 \
      --question_ids "$STRAT_QIDS" \
      --max_problems "$LCB_STRAT_N" \
      --max_model_len 8192 \
      --wavefront_batch_size "$WAVEFRONT_7B" \
      --suite_preset cross_model \
      "${LCB_DATASET_ARGS[@]}"
    if [[ -f "$BCB_HARD_DIR/dataset_dict.json" ]]; then
      run_suite_stage "s3d_bcb_hard_deepseek_v2_lite" \
        --local_model_path "$DS_MODEL" \
        --model_style DeepSeekCodeInstruct \
        --model_repr DeepSeek-Coder-V2-Lite-BCBHard \
        --trust_remote_code \
        --dataset_path "$BCB_HARD_DIR" \
        --release_version bigcodebench_hard \
        --max_problems "$BCB_HARD_N" \
        --max_model_len 8192 \
        --wavefront_batch_size "$WAVEFRONT_7B" \
        --suite_preset cross_model
    fi
  else
    log "SKIP Stage 3c: DeepSeek-Coder-V2-Lite not present at $DEEPSEEK_LITE_PATH."
  fi
fi

# ------------------------------------------------------------------------------
# Stage 4: 24 GB 4090 Scale-Up (Qwen2.5-Coder-32B-AWQ) & Reasoning (R1-14B-AWQ)
# ------------------------------------------------------------------------------
if [[ "$RUN_STAGE4_SCALE_AND_REASONING" == "1" ]]; then
  if Q32_MODEL="$(resolve_or_prepare_model "$QWEN_32B_AWQ_PATH" "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ" "0")"; then
    run_suite_stage "s4a_lcb300_qwen32b_awq" \
      --local_model_path "$Q32_MODEL" \
      --model_style CodeQwenInstruct \
      --model_repr Qwen2.5-Coder-32B-AWQ \
      --quantization auto \
      --kv_cache_dtype fp8 \
      --gpu_memory_utilization 0.93 \
      --max_model_len 6144 \
      --wavefront_batch_size "$WAVEFRONT_32B" \
      --release_version release_v6 \
      --question_ids "$STRAT_QIDS" \
      --max_problems "$LCB_STRAT_N" \
      --suite_preset cross_model \
      "${LCB_DATASET_ARGS[@]}"
    if [[ -f "$BCB_HARD_DIR/dataset_dict.json" ]]; then
      run_suite_stage "s4b_bcb_hard_qwen32b_awq" \
        --local_model_path "$Q32_MODEL" \
        --model_style CodeQwenInstruct \
        --model_repr Qwen2.5-Coder-32B-AWQ-BCBHard \
        --quantization auto \
        --kv_cache_dtype fp8 \
        --gpu_memory_utilization 0.93 \
        --max_model_len 6144 \
        --wavefront_batch_size "$WAVEFRONT_32B" \
        --dataset_path "$BCB_HARD_DIR" \
        --release_version bigcodebench_hard \
        --max_problems "$BCB_HARD_N" \
        --suite_preset cross_model
    fi
  else
    log "SKIP Stage 4a: Qwen2.5-Coder-32B-AWQ not present at $QWEN_32B_AWQ_PATH."
  fi

  if R1_MODEL="$(resolve_or_prepare_model "$R1_14B_AWQ_PATH" "casperhansen/deepseek-r1-distill-qwen-14b-awq" "0")"; then
    run_suite_stage "s4c_lcb_hard200_r1_14b_awq" \
      --local_model_path "$R1_MODEL" \
      --model_style DeepSeekR1 \
      --model_repr DeepSeek-R1-Distill-Qwen-14B-AWQ \
      --quantization auto \
      --gpu_memory_utilization 0.92 \
      --max_model_len 12288 \
      --spec_max_tokens 3072 \
      --judge_max_tokens 3072 \
      --codegen_max_tokens 4096 \
      --wavefront_batch_size 12 \
      --release_version release_v6 \
      --question_ids "$HARD_QIDS" \
      --max_problems "$LCB_HARD_N" \
      --suite_preset reasoning_model \
      "${LCB_DATASET_ARGS[@]}"
  else
    log "SKIP Stage 4c: DeepSeek-R1-Distill-Qwen-14B-AWQ not present at $R1_14B_AWQ_PATH."
  fi
fi

# ------------------------------------------------------------------------------
# Stage 5: Offline Pareto Slicing, Blinded Audit Pack, & Master Table Export
# ------------------------------------------------------------------------------
if [[ "$RUN_STAGE5_POSTPROCESS" == "1" ]]; then
  S1_DIR="$MASTER_DIR/stages/s1_lcb_v6_full_qwen7b"
  BON24_TRACES="$S1_DIR/mirrored_outputs/best_of_24_token_matched/traces.json"
  if [[ -f "$BON24_TRACES" ]]; then
    log "Slicing Best-of-K Token-Scaling Pareto curve (K=1,2,4,8,11,16,24)..."
    "$UV_BIN" run python scripts/slice_best_of_n_pareto.py \
      --traces_path "$BON24_TRACES" \
      --output_dir "$MASTER_DIR/pareto" \
      --release_version release_v6 \
      --num_process_evaluate "$NUM_EVAL_WORKERS" \
      "${LCB_DATASET_ARGS[@]}"
  fi

  if [[ -f "$S1_DIR/run_manifest.json" ]]; then
    log "Running SAS-failure correlation & preparing deduplicated blinded 90-sample audit pack..."
    "$UV_BIN" run python scripts/analyze_sas_failure_correlation.py \
      --suite_dir "$S1_DIR" \
      --output_dir "$MASTER_DIR/sas_analysis" || true
    "$UV_BIN" run python scripts/prepare_manual_audit_pack.py \
      --suite_dir "$S1_DIR" \
      --per_label 30 \
      --output_dir "$MASTER_DIR/blinded_human_audit_90" || true
  fi

  log "Aggregating all completed stages into MASTER_SUMMARY.md..."
  "$UV_BIN" run python scripts/aggregate_neurips27_master.py --master_dir "$MASTER_DIR"
fi

log "======================================================================"
log "ALL CONFIGURED NEURIPS 2027 STAGES COMPLETED SUCCESSFULLY!"
log "Master Summary : $MASTER_DIR/MASTER_SUMMARY.md"
log "Master CSV     : $MASTER_DIR/master_all_runs.csv"
log "Audit Pack     : $MASTER_DIR/blinded_human_audit_90/"
log "======================================================================"
