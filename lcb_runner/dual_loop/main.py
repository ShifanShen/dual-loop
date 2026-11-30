import argparse
import json
import os
from pathlib import Path


def get_args():
    parser = argparse.ArgumentParser(
        description="Dual-loop experiments on LiveCodeBench with one model for all roles."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name registered in lcb_runner/lm_styles.py; if omitted with --local_model_path, infer from the local directory name",
    )
    parser.add_argument(
        "--local_model_path",
        type=str,
        default=None,
        help="Optional local model path for vLLM-backed runs",
    )
    parser.add_argument(
        "--model_style",
        type=str,
        default=None,
        help="Override LMStyle for arbitrary local models, e.g. CodeQwenInstruct or LLaMa3",
    )
    parser.add_argument(
        "--model_repr",
        type=str,
        default=None,
        help="Optional short name used in output folders for arbitrary local models",
    )
    parser.add_argument(
        "--pipeline_mode",
        type=str,
        default="full",
        choices=[
            "baseline",
            "best_of_n",
            "decomposition",
            "loop_a",
            "loop_b",
            "self_refine",
            "reflexion",
            "full",
            "reopenable_full",
        ],
        help="Ablation or baseline mode for the dual-loop pipeline",
    )
    parser.add_argument(
        "--release_version",
        type=str,
        default="release_latest",
        help="LiveCodeBench release version",
    )
    parser.add_argument("--start_date", type=str, default=None)
    parser.add_argument("--end_date", type=str, default=None)
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Optional local LiveCodeBench dataset directory created by save_to_disk or a local dataset path",
    )
    parser.add_argument(
        "--feedback_test_scope",
        choices=["public", "all"],
        default="public",
        help=(
            "Tests exposed to candidate selection and repair. Use 'public' for the "
            "held-out protocol; 'all' is retained only for legacy reproduction."
        ),
    )
    parser.add_argument(
        "--final_test_scope",
        choices=["private", "all"],
        default="private",
        help=(
            "Tests used to compute final pass@1 after generation and repair finish. "
            "The held-out protocol uses 'private'."
        ),
    )
    parser.add_argument("--question_ids", type=str, default=None)
    parser.add_argument("--max_problems", type=int, default=10)
    parser.add_argument("--output_root", type=str, default="output/dual_loop")
    parser.add_argument(
        "--cwd_output_dir",
        type=str,
        default=None,
        help="Optional directory used for mirrored summary.json and traces.json outputs.",
    )
    parser.add_argument(
        "--run_tag",
        type=str,
        default=None,
        help="Optional tag appended to the output directory name for multi-run experiment suites.",
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--max_model_len", type=int, default=0)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.92)
    parser.add_argument("--quantization", type=str, default="auto")
    parser.add_argument("--kv_cache_dtype", type=str, default="auto")
    parser.add_argument(
        "--wavefront_batch_size",
        type=int,
        default=24,
        help="Number of concurrent problems batched together on GPU during a wavefront.",
    )
    parser.add_argument("--batch_coalesce_ms", type=int, default=18)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--no_resume", action="store_true")
    parser.add_argument("--enable_prefix_caching", action="store_true")
    parser.add_argument("--use_cache", action="store_true")
    parser.add_argument("--cache_batch_size", type=int, default=32)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_tokens", type=int, default=2048)
    parser.add_argument("--stop", type=str, default="###")
    parser.add_argument("--multiprocess", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=6)
    parser.add_argument("--num_process_evaluate", type=int, default=8)

    parser.add_argument("--spec_max_iters", type=int, default=3)
    parser.add_argument("--repair_max_iters", type=int, default=3)
    parser.add_argument("--spec_score_threshold", type=int, default=80)
    parser.add_argument("--spec_min_improvement", type=int, default=1)
    parser.add_argument("--spec_precision_floor", type=int, default=85)
    parser.add_argument(
        "--spec_max_rejected_refines",
        type=int,
        default=1,
        help="Stop SAL after this many consecutive skipped/rejected refine attempts.",
    )
    parser.add_argument(
        "--spec_skip_ambiguity_only",
        dest="spec_skip_ambiguity_only",
        action="store_true",
        help="Skip SAL refine when the judge only reports minor ambiguity.",
    )
    parser.add_argument(
        "--no_spec_skip_ambiguity_only",
        dest="spec_skip_ambiguity_only",
        action="store_false",
        help="Allow SAL to refine ambiguity-only critiques.",
    )
    parser.set_defaults(spec_skip_ambiguity_only=True)
    parser.add_argument("--disable_counterexample_repair", action="store_true")
    parser.add_argument("--disable_rewrite_repair", action="store_true")
    parser.add_argument(
        "--disable_example_grounded_sal",
        action="store_true",
        help="Disable visible-example walkthrough grounding in the SAL judge (ablation).",
    )
    parser.add_argument(
        "--disable_acceptance_gate",
        action="store_true",
        help="Accept any parseable material SAL patch without Safe/Improve gating (ablation).",
    )
    parser.add_argument(
        "--disable_property_feedback",
        action="store_true",
        help="Disable compiled property-clause and executable-assertion feedback during IRL (ablation).",
    )
    parser.add_argument(
        "--enable_executable_contract_oracle",
        action="store_true",
        help="Compile and public-validate Python post-condition assertions and contract probes after SAL.",
    )
    parser.add_argument(
        "--enable_contract_probes",
        dest="enable_contract_probes",
        action="store_true",
        help="Synthesize boundary and scale-stress probes when executable contract oracle is enabled.",
    )
    parser.add_argument(
        "--disable_contract_probes",
        dest="enable_contract_probes",
        action="store_false",
        help="Disable boundary and scale-stress probe synthesis.",
    )
    parser.set_defaults(enable_contract_probes=True)
    parser.add_argument(
        "--best_of_n_candidates",
        type=int,
        default=11,
        help="Number of candidate programs sampled in best_of_n mode.",
    )
    parser.add_argument(
        "--best_of_n_stop_early",
        action="store_true",
        help="Stop best_of_n sampling as soon as a candidate passes public feedback.",
    )
    parser.add_argument(
        "--attribution_mode",
        choices=["legacy", "conservative", "counterexample_v2"],
        default="conservative",
    )
    parser.add_argument(
        "--attribution_sas_threshold",
        type=int,
        default=78,
        help="Decoupled SAS cutoff for failure attribution (independent of spec_score_threshold).",
    )
    parser.add_argument(
        "--attribution_spec_margin",
        type=int,
        default=3,
        help="Confidence margin around attribution_sas_threshold.",
    )
    parser.add_argument("--spec_temperature", type=float, default=0.0)
    parser.add_argument("--judge_temperature", type=float, default=0.0)
    parser.add_argument("--codegen_temperature", type=float, default=0.2)
    parser.add_argument(
        "--codegen_num_candidates",
        type=int,
        default=1,
        help="Number of spec-conditioned code candidates to generate before selecting the best one.",
    )
    parser.add_argument(
        "--repair_num_candidates",
        type=int,
        default=1,
        help="Number of spec-guided repair candidates to generate and verify per repair iteration.",
    )
    parser.add_argument(
        "--post_failure_sal_max_iters",
        type=int,
        default=0,
        help="Optional verifier-triggered spec refinement/regeneration attempts after IRL fails.",
    )
    parser.add_argument(
        "--contract_search_population_size",
        type=int,
        default=1,
        help="Number of semantic contract candidates retained during optional SAL candidate search.",
    )
    parser.add_argument(
        "--contract_search_rounds",
        type=int,
        default=0,
        help="Number of optional semantic contract mutation rounds after SAL.",
    )
    parser.add_argument(
        "--contract_search_top_k",
        type=int,
        default=1,
        help="Number of top contract candidates used as mutation parents in each search round.",
    )
    parser.add_argument(
        "--contract_search_codegen_top_k",
        type=int,
        default=1,
        help="Number of top contract candidates used for cross-spec code generation and verifier selection.",
    )
    parser.add_argument(
        "--contract_search_temperature",
        type=float,
        default=0.35,
        help="Sampling temperature for optional semantic contract mutations.",
    )
    parser.add_argument("--repair_temperature", type=float, default=0.1)
    parser.add_argument("--spec_max_tokens", type=int, default=1400)
    parser.add_argument("--judge_max_tokens", type=int, default=1200)
    parser.add_argument("--codegen_max_tokens", type=int, default=2200)

    args = parser.parse_args()
    args.stop = args.stop.split(",")
    if args.local_model_path:
        inferred_name = Path(args.local_model_path).name or "LocalModel"
        if args.model is None:
            args.model = inferred_name
        if args.model_repr is None:
            args.model_repr = inferred_name
    elif args.model is None:
        args.model = "Qwen/Qwen2.5-Coder-7B-Instruct"

    if args.tensor_parallel_size == -1:
        import torch

        args.tensor_parallel_size = torch.cuda.device_count()
    if args.multiprocess == -1:
        args.multiprocess = os.cpu_count()
    return args


def main():
    args = get_args()
    from lcb_runner.dual_loop.pipeline import DualLoopPipeline

    summary = DualLoopPipeline(args).run()
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
