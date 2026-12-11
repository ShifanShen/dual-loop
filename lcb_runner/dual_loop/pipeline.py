import json
import os
import threading
import time
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from lcb_runner.dual_loop.prompts import (
    build_code_block_repair_prompt,
    build_code_from_spec_prompt,
    build_contract_probe_prompt,
    build_counterexample_attribution_prompt,
    build_counterexample_repair_prompt,
    build_direct_codegen_prompt,
    build_executable_assertion_prompt,
    build_repair_prompt,
    build_reflexion_prompt,
    build_reflexion_repair_prompt,
    build_rewrite_from_counterexample_prompt,
    build_post_failure_spec_refine_prompt,
    build_spec_draft_prompt,
    build_spec_json_repair_prompt,
    build_spec_patch_json_repair_prompt,
    build_self_refine_repair_prompt,
    build_spec_refine_prompt,
    build_spec_search_mutation_prompt,
    build_spec_score_prompt,
    build_spec_score_json_repair_prompt,
)
from lcb_runner.dual_loop.property_oracle import (
    compile_property_clauses,
    evaluate_candidate_on_probes,
    evaluate_executable_assertions,
    evaluate_property_clauses,
    parse_contract_probes,
    parse_executable_assertions,
    validate_assertions_on_public_tests,
)
from lcb_runner.dual_loop.spec import SpecPatch, SpecScore, StructuredSpec, VerifierFeedback
from lcb_runner.lm_styles import LMStyle
from lcb_runner.lm_styles import resolve_language_model
from lcb_runner.runner.runner_utils import build_runner
from lcb_runner.utils.extraction_utils import extract_code

if TYPE_CHECKING:
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem


_SCHEMA_META_LITERALS = (
    "edge_cases",
    "corner_triggers",
    "must_not_assume",
    "checkable_properties",
    "complexity_bounds",
    "example_consistent",
    "example_mismatches",
    "tie_break",
    "reference_strategy",
    "algorithmic_notes",
    "non_checkable_notes",
    "parse_ok",
    "parse_source",
)

_SCHEMA_META_DISPLAY_TERMS = (
    "corner triggers",
    "must not assume",
    "checkable properties",
    "complexity bounds",
    "tie break",
    "reference strategy",
    "algorithmic notes",
    "non-checkable notes",
)

_HARD_SPEC_ISSUE_TYPES = {
    "missing_constraint",
    "missing_edge_case",
    "unsupported_assumption",
    "unsupported_constraint",
    "weak_output_protocol",
    "example_walkthrough_mismatch",
}

_AMBIGUITY_SPEC_ISSUE_TYPES = {"ambiguity", "ambiguous_decision_rule"}


@dataclass
class ProblemTrace:
    question_id: str
    question_title: str
    pipeline_mode: str
    raw_problem: str
    spec_initial: dict[str, Any] | None = None
    spec_final: dict[str, Any] | None = None
    initial_spec_score: dict[str, Any] | None = None
    final_spec_score: dict[str, Any] | None = None
    property_clauses: list[dict[str, Any]] = field(default_factory=list)
    executable_assertions: list[dict[str, Any]] = field(default_factory=list)
    contract_probes: list[dict[str, Any]] = field(default_factory=list)
    spec_scores: list[dict[str, Any]] = field(default_factory=list)
    spec_issue_types: list[str] = field(default_factory=list)
    residual_spec_issue_types: list[str] = field(default_factory=list)
    code_initial: str = ""
    final_code: str = ""
    verifier_feedbacks: list[dict[str, Any]] = field(default_factory=list)
    transition_path: str = "no_loop_state_change"
    failure_attribution: str = "unknown"
    failure_sub_attribution: str = ""
    failure_reason_tags: list[str] = field(default_factory=list)
    failure_attribution_confidence: float = 0.0
    failure_attribution_evidence: list[str] = field(default_factory=list)
    llm_calls: int = 0
    spec_calls: int = 0
    judge_calls: int = 0
    codegen_calls: int = 0
    repair_calls: int = 0
    loop_b_iterations: int = 0
    loop_a_iterations: int = 0
    token_usage: dict[str, int] = field(default_factory=dict)
    stage_times: dict[str, float] = field(default_factory=dict)
    raw_spec_outputs: list[str] = field(default_factory=list)
    raw_score_outputs: list[str] = field(default_factory=list)
    raw_codegen_output: str = ""
    raw_repair_outputs: list[str] = field(default_factory=list)
    effectiveness: dict[str, Any] = field(default_factory=dict)
    passed: bool = False
    repair_iterations: int = 0
    elapsed_seconds: float = 0.0


@dataclass
class _PendingLLMRequest:
    prompt: str
    formatted_prompt: Any
    role: str
    temperature: float | None
    max_tokens: int | None
    event: threading.Event = field(default_factory=threading.Event)
    output: str = ""
    usage: dict[str, int | str] = field(default_factory=dict)
    error: BaseException | None = None


class LLMAdapter:
    def __init__(self, args):
        self.args = args
        self.model = resolve_language_model(
            args.model,
            local_model_path=args.local_model_path,
            model_style_override=getattr(args, "model_style", None),
            model_repr_override=getattr(args, "model_repr", None),
        )
        self.runner = build_runner(args, self.model)
        self.total_call_count = 0
        self._gpu_lock = threading.Lock()
        self._queue_lock = threading.Lock()
        self._pending_queue: list[_PendingLLMRequest] = []
        self._max_batch_size = max(1, int(getattr(args, "wavefront_batch_size", 1) or 1))
        self._coalesce_ms = max(0, int(getattr(args, "batch_coalesce_ms", 18) or 0))

    def _build_usage_record(
        self,
        *,
        role: str,
        prompt: str,
        output: str,
        token_stat: dict[str, Any] | None,
        call_index: int,
    ) -> dict[str, int | str]:
        if isinstance(token_stat, dict) and (
            token_stat.get("prompt_tokens") or token_stat.get("completion_tokens")
        ):
            prompt_tokens = int(token_stat.get("prompt_tokens", 0) or 0)
            completion_tokens = int(token_stat.get("completion_tokens", 0) or 0)
            token_source = str(token_stat.get("token_source", "runner_exact"))
        else:
            prompt_tokens = max(1, (len(prompt) + 3) // 4) if prompt else 0
            completion_tokens = max(1, (len(output) + 3) // 4) if output else 0
            token_source = "char_approx"
        return {
            "role": role,
            "prompt_chars": len(prompt),
            "completion_chars": len(output),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "token_source": token_source,
            "call_index": call_index,
        }

    def generate_many(
        self,
        prompts: list[str],
        *,
        role: str = "generic",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> list[tuple[str, dict[str, int | str]]]:
        if not prompts:
            return []
        if len(prompts) == 1:
            return [
                self.generate(
                    prompts[0],
                    role=role,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            ]
        formatted_prompts = [self._format_prompt(p) for p in prompts]
        with self._gpu_lock:
            self._apply_sampling_overrides(temperature=temperature, max_tokens=max_tokens)
            raw_batch = self.runner.run_batch(formatted_prompts)
            batch_token_stats = getattr(self.runner, "last_batch_token_stats", None)
            results: list[tuple[str, dict[str, int | str]]] = []
            for idx, prompt in enumerate(prompts):
                self.total_call_count += 1
                output = raw_batch[idx][0] if idx < len(raw_batch) and raw_batch[idx] else ""
                stat = (
                    batch_token_stats[idx]
                    if isinstance(batch_token_stats, list) and idx < len(batch_token_stats)
                    else None
                )
                usage = self._build_usage_record(
                    role=role,
                    prompt=prompt,
                    output=output,
                    token_stat=stat,
                    call_index=self.total_call_count,
                )
                results.append((output, usage))
            return results

    def generate(
        self,
        prompt: str,
        *,
        role: str = "generic",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> tuple[str, dict[str, int | str]]:
        formatted_prompt = self._format_prompt(prompt)
        if self._max_batch_size <= 1:
            with self._gpu_lock:
                self._apply_sampling_overrides(temperature=temperature, max_tokens=max_tokens)
                self.total_call_count += 1
                call_idx = self.total_call_count
                output = self.runner.run_batch([formatted_prompt])[0][0]
                batch_token_stats = getattr(self.runner, "last_batch_token_stats", None)
                stat = (
                    batch_token_stats[0]
                    if isinstance(batch_token_stats, list) and batch_token_stats
                    else None
                )
                return output, self._build_usage_record(
                    role=role,
                    prompt=prompt,
                    output=output,
                    token_stat=stat,
                    call_index=call_idx,
                )

        req = _PendingLLMRequest(
            prompt=prompt,
            formatted_prompt=formatted_prompt,
            role=role,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        with self._queue_lock:
            self._pending_queue.append(req)

        while not req.event.is_set():
            acquired = self._gpu_lock.acquire(timeout=0.05)
            if not acquired:
                req.event.wait(timeout=0.02)
                continue
            try:
                if req.event.is_set():
                    break
                if self._coalesce_ms > 0:
                    deadline = time.perf_counter() + (self._coalesce_ms / 1000.0)
                    while time.perf_counter() < deadline:
                        with self._queue_lock:
                            if len(self._pending_queue) >= self._max_batch_size:
                                break
                        time.sleep(0.003)

                with self._queue_lock:
                    if not self._pending_queue:
                        break
                    head = self._pending_queue[0]
                    head_key = (
                        round(float(head.temperature), 4) if head.temperature is not None else None,
                        int(head.max_tokens) if head.max_tokens is not None else None,
                    )
                    batch: list[_PendingLLMRequest] = []
                    leftover: list[_PendingLLMRequest] = []
                    for item in self._pending_queue:
                        item_key = (
                            round(float(item.temperature), 4) if item.temperature is not None else None,
                            int(item.max_tokens) if item.max_tokens is not None else None,
                        )
                        if item_key == head_key and len(batch) < self._max_batch_size:
                            batch.append(item)
                        else:
                            leftover.append(item)
                    self._pending_queue = leftover

                try:
                    self._apply_sampling_overrides(
                        temperature=batch[0].temperature,
                        max_tokens=batch[0].max_tokens,
                    )
                    raw_outputs = self.runner.run_batch([item.formatted_prompt for item in batch])
                    batch_token_stats = getattr(self.runner, "last_batch_token_stats", None)
                    for idx, item in enumerate(batch):
                        self.total_call_count += 1
                        out_text = (
                            raw_outputs[idx][0]
                            if idx < len(raw_outputs) and raw_outputs[idx]
                            else ""
                        )
                        stat = (
                            batch_token_stats[idx]
                            if isinstance(batch_token_stats, list) and idx < len(batch_token_stats)
                            else None
                        )
                        item.output = out_text
                        item.usage = self._build_usage_record(
                            role=item.role,
                            prompt=item.prompt,
                            output=out_text,
                            token_stat=stat,
                            call_index=self.total_call_count,
                        )
                        item.event.set()
                except BaseException as exc:
                    for item in batch:
                        item.error = exc
                        item.event.set()
            finally:
                self._gpu_lock.release()

        if req.error is not None:
            raise req.error
        return req.output, req.usage

    def save_cache(self) -> None:
        saver = getattr(self.runner, "save_cache", None)
        if callable(saver):
            with self._gpu_lock:
                saver()

    def extract_code(self, output: str) -> str:
        cleaned = output.split("</think>")[-1] if "</think>" in output else output
        code = extract_code(cleaned, self.model.model_style).strip()
        return code or cleaned.strip()

    def _format_prompt(self, prompt: str) -> str | list[dict[str, str]] | tuple[str, list[dict[str, str]]]:
        style = self.model.model_style

        if style in {
            LMStyle.OpenAIChat,
            LMStyle.DeepSeekAPI,
            LMStyle.MistralWeb,
            LMStyle.TogetherAI,
            LMStyle.CohereCommand,
        }:
            return [{"role": "user", "content": prompt}]

        if style in {LMStyle.OpenAIReasonPreview, LMStyle.OpenAIReason, LMStyle.Grok}:
            return [{"role": "user", "content": prompt}]

        if style in {LMStyle.Claude3, LMStyle.Claude3Thinking}:
            return ("You are a helpful assistant.", [{"role": "user", "content": prompt}])

        if style == LMStyle.CodeQwenInstruct:
            return (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n{prompt.rstrip()}\n<|im_end|>\n"
                "<|im_start|>assistant\n"
            )

        if style == LMStyle.QwQ:
            return (
                "<|im_start|>system\n"
                "You are a helpful and harmless assistant. You are Qwen developed by Alibaba. "
                "You should think step-by-step.<|im_end|>\n"
                f"<|im_start|>user\n{prompt.rstrip()}\n<|im_end|>\n"
                "<|im_start|>assistant\n"
            )

        if style == LMStyle.LLaMa3:
            return (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                "You are a helpful assistant.<|eot_id|>"
                "<|start_header_id|>user<|end_header_id|>\n\n"
                f"{prompt.rstrip()}<|eot_id|>"
                "<|start_header_id|>assistant<|end_header_id|>\n\n"
            )

        if style == LMStyle.DeepSeekCodeInstruct:
            model_id_lower = (
                f"{getattr(self.model, 'model_name', '')} {getattr(self.model, 'model_repr', '')}".lower()
            )
            if "v2" in model_id_lower:
                return f"<｜begin▁of▁sentence｜>User: {prompt.rstrip()}\n\nAssistant:"
            return f"### Instruction:\n{prompt.rstrip()}\n\n### Response:\n"

        if style == LMStyle.DeepSeekR1:
            return f"<｜begin▁of▁sentence｜><｜User｜>{prompt.rstrip()}<｜Assistant｜>"

        return prompt

    def _apply_sampling_overrides(
        self,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        sampling_params = getattr(self.runner, "sampling_params", None)
        if sampling_params is None:
            return
        if temperature is not None:
            sampling_params.temperature = temperature
        if max_tokens is not None:
            sampling_params.max_tokens = max_tokens


class DualLoopPipeline:
    def __init__(self, args, llm: LLMAdapter | None = None):
        self.args = args
        self.llm = llm or LLMAdapter(args)
        self.output_dir = self._make_output_dir()
        self._tls = threading.local()
        self._checkpoint_lock = threading.Lock()
        max_eval_workers = max(1, int(getattr(args, "num_process_evaluate", 8) or 8))
        self._verifier_semaphore = threading.BoundedSemaphore(max_eval_workers)

    def _checkpoint_file_path(self) -> str | None:
        if bool(getattr(self.args, "disable_checkpoint", False)):
            return None
        ckpt_dir = getattr(self.args, "checkpoint_dir", None) or getattr(
            self.args, "cwd_output_dir", None
        )
        if not ckpt_dir:
            return None
        os.makedirs(ckpt_dir, exist_ok=True)
        return os.path.join(str(ckpt_dir), "traces_checkpoint.jsonl")

    @staticmethod
    def _load_checkpoint_traces(ckpt_path: str | None) -> dict[str, ProblemTrace]:
        restored: dict[str, ProblemTrace] = {}
        if not ckpt_path or not os.path.exists(ckpt_path):
            return restored
        valid_fields = set(ProblemTrace.__dataclass_fields__.keys())
        with open(ckpt_path, "r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    raw = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                qid = str(raw.get("question_id", "")).strip()
                if not qid:
                    continue
                filtered = {k: v for k, v in raw.items() if k in valid_fields}
                restored[qid] = ProblemTrace(**filtered)
        return restored

    def _append_checkpoint_trace(self, ckpt_path: str | None, trace: ProblemTrace) -> None:
        if not ckpt_path:
            return
        line = json.dumps(asdict(trace), ensure_ascii=True) + "\n"
        with self._checkpoint_lock:
            with open(ckpt_path, "a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())

    def _execute_problem_timed(self, problem: "CodeGenerationProblem", ckpt_path: str | None) -> ProblemTrace:
        started_at = datetime.now()
        trace = self._run_problem(problem)
        trace.elapsed_seconds = (datetime.now() - started_at).total_seconds()
        self._append_checkpoint_trace(ckpt_path, trace)
        return trace

    def run(self, benchmark: list["CodeGenerationProblem"] | None = None) -> dict[str, Any]:
        benchmark = benchmark or self._load_benchmark()
        ckpt_path = self._checkpoint_file_path()
        resume_enabled = not bool(getattr(self.args, "no_resume", False))
        restored_by_qid = (
            self._load_checkpoint_traces(ckpt_path) if resume_enabled else {}
        )

        traces_by_qid: dict[str, ProblemTrace] = dict(restored_by_qid)
        pending_problems = [
            problem
            for problem in benchmark
            if str(problem.question_id) not in traces_by_qid
        ]

        wavefront = max(1, int(getattr(self.args, "wavefront_batch_size", 1) or 1))
        if wavefront <= 1 or len(pending_problems) <= 1:
            for idx, problem in enumerate(pending_problems, start=1):
                trace = self._execute_problem_timed(problem, ckpt_path)
                traces_by_qid[str(problem.question_id)] = trace
                if idx % 16 == 0 and hasattr(self.llm, "save_cache"):
                    self.llm.save_cache()
        else:
            for start_idx in range(0, len(pending_problems), wavefront):
                wave = pending_problems[start_idx : start_idx + wavefront]
                with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                    wave_traces = list(
                        pool.map(
                            lambda prob: self._execute_problem_timed(prob, ckpt_path),
                            wave,
                        )
                    )
                for prob, trace in zip(wave, wave_traces):
                    traces_by_qid[str(prob.question_id)] = trace
                if hasattr(self.llm, "save_cache"):
                    self.llm.save_cache()

        if hasattr(self.llm, "save_cache"):
            self.llm.save_cache()

        traces: list[ProblemTrace] = [
            traces_by_qid[str(problem.question_id)] for problem in benchmark
        ]
        generations: list[list[str]] = [[trace.final_code] for trace in traces]

        metrics = self._compute_metrics(benchmark, generations)
        self._apply_final_evaluation_to_traces(traces, metrics)
        summary = self._build_summary(benchmark, traces, metrics)
        self._write_outputs(summary, traces)
        return summary

    def _run_problem(self, problem: "CodeGenerationProblem") -> ProblemTrace:
        trace = ProblemTrace(
            question_id=problem.question_id,
            question_title=problem.question_title,
            pipeline_mode=self.args.pipeline_mode,
            raw_problem=problem.question_content,
        )

        if self.args.pipeline_mode == "best_of_n":
            best_result = self._run_best_of_n_baseline(problem)
            trace.code_initial = best_result["initial_code"]
            trace.final_code = best_result["code"]
            trace.raw_codegen_output = best_result["raw_output"]
            trace.effectiveness["codegen"] = self._build_codegen_effectiveness(
                raw_output=trace.raw_codegen_output,
                code=trace.final_code,
                strategy="best_of_n_codegen",
                candidate_count=best_result["candidate_count"],
                selected_candidate_index=best_result["selected_candidate_index"],
                selected_error_type=best_result["feedback"].error_type,
            )
            trace.effectiveness["best_of_n"] = best_result["summary"]
            for usage in best_result["usages"]:
                self._record_usage(trace, usage, "codegen")
            self._record_stage_time(trace, "codegen", float(best_result["stage_time"]))
            trace.verifier_feedbacks.append(asdict(best_result["feedback"]))
            trace.passed = bool(best_result["feedback"].passed)
            self._finalize_trace(trace)
            return trace

        if self.args.pipeline_mode in {"baseline", "self_refine", "reflexion"}:
            initial_code = self._generate_code_baseline(problem)
            b_meta = self._get_baseline_meta()
            trace.code_initial = initial_code
            trace.raw_codegen_output = str(b_meta.get("output", ""))
            trace.effectiveness["codegen"] = self._build_codegen_effectiveness(
                raw_output=trace.raw_codegen_output,
                code=initial_code,
                strategy=f"{self.args.pipeline_mode}_codegen",
                candidate_count=int(b_meta.get("candidate_count", 1) or 1),
                selected_candidate_index=int(b_meta.get("selected_index", 1) or 1),
            )
            self._record_usage(trace, b_meta.get("usage"), "codegen")
            for extra_usage in b_meta.get("extra_usages", []):
                self._record_usage(trace, extra_usage, "codegen")
            self._record_stage_time(
                trace,
                "codegen",
                float(b_meta.get("stage_time", 0.0) or 0.0),
            )
            if self.args.pipeline_mode == "baseline":
                trace.final_code = initial_code
                cached_fb = b_meta.get("feedback")
                feedback = cached_fb if cached_fb is not None else self._verify(problem, initial_code)
                trace.verifier_feedbacks.append(asdict(feedback))
                trace.passed = feedback.passed
                self._finalize_trace(trace)
                return trace
            repaired_code, feedback_trace, repair_meta = self._repair_direct_code(
                problem,
                initial_code,
                strategy=self.args.pipeline_mode,
            )
            trace.repair_iterations = max(0, len(feedback_trace) - 1)
            trace.loop_a_iterations = len(feedback_trace)
            trace.verifier_feedbacks.extend(feedback_trace)
            trace.raw_repair_outputs.extend(repair_meta["raw_repair_outputs"])
            for usage in repair_meta["repair_usages"]:
                self._record_usage(trace, usage, "repair")
            for duration in repair_meta["stage_times"]:
                self._record_stage_time(trace, "repair", float(duration))
            trace.effectiveness["repair_steps"] = list(repair_meta["effectiveness_steps"])
            if repair_meta["reflections"]:
                trace.effectiveness["reflections"] = list(repair_meta["reflections"])
            trace.final_code = repaired_code
            trace.passed = bool(feedback_trace[-1]["passed"]) if feedback_trace else False
            self._finalize_trace(trace)
            return trace

        spec = self._draft_spec(problem)
        trace.spec_initial = asdict(spec)
        trace.effectiveness["spec_draft"] = self._build_spec_draft_effectiveness(spec)
        trace.raw_spec_outputs.extend(
            getattr(spec, "_raw_attempt_outputs", [getattr(spec, "_raw_output", "")])
        )
        self._record_usage(trace, getattr(spec, "_usage", None), "spec")
        for extra_usage in getattr(spec, "_extra_usages", []):
            self._record_usage(trace, extra_usage, "spec")
        self._record_stage_time(trace, "spec_draft", getattr(spec, "_stage_time", 0.0))
        initial_score = self._score_spec(problem, spec)
        trace.initial_spec_score = asdict(initial_score)
        trace.spec_scores.append(asdict(initial_score))
        trace.raw_score_outputs.extend(
            getattr(
                initial_score,
                "_raw_attempt_outputs",
                [getattr(initial_score, "_raw_output", "")],
            )
        )
        trace.spec_issue_types.extend(self._extract_spec_issue_types(initial_score))
        trace.effectiveness["spec_score_initial"] = self._build_spec_score_effectiveness(
            initial_score
        )
        self._record_usage(trace, getattr(initial_score, "_usage", None), "judge")
        for extra_usage in getattr(initial_score, "_extra_usages", []):
            self._record_usage(trace, extra_usage, "judge")
        self._record_stage_time(
            trace, "spec_score_initial", getattr(initial_score, "_stage_time", 0.0)
        )
        if self.args.pipeline_mode in {"loop_b", "full", "reopenable_full"}:
            should_run_sal, sal_reason = self._should_run_semantic_loop(initial_score)
            if should_run_sal:
                spec, score_trace, refine_meta = self._refine_spec(problem, spec)
                trace.spec_scores.extend(score_trace)
                trace.loop_b_iterations = len(score_trace)
                trace.raw_score_outputs.extend(refine_meta["raw_score_outputs"])
                trace.raw_spec_outputs.extend(refine_meta["raw_spec_outputs"])
                for usage in refine_meta["judge_usages"]:
                    self._record_usage(trace, usage, "judge")
                for usage in refine_meta["spec_usages"]:
                    self._record_usage(trace, usage, "spec")
                for stage_name, duration in refine_meta["stage_times"].items():
                    self._record_stage_time(trace, stage_name, duration)
                trace.effectiveness["spec_refine_steps"] = refine_meta.get(
                    "effectiveness_steps", []
                )
            else:
                trace.effectiveness["spec_refine_steps"] = [
                    self._build_spec_refine_effectiveness(
                        previous_spec=spec,
                        candidate_spec=spec,
                        score_before=initial_score,
                        candidate_score=None,
                        attempt_index=0,
                        effect="skipped",
                        reason=sal_reason,
                        accepted=False,
                        patch_source="none",
                    )
                ]

        contract_candidates: list[dict[str, Any]] = []
        if self.args.pipeline_mode in {"loop_b", "full", "reopenable_full"} and self._contract_search_enabled():
            spec, contract_candidates, search_meta = self._search_contract_population(
                problem, spec
            )
            trace.spec_scores.extend(search_meta["score_trace"])
            trace.raw_score_outputs.extend(search_meta["raw_score_outputs"])
            trace.raw_spec_outputs.extend(search_meta["raw_spec_outputs"])
            for usage in search_meta["judge_usages"]:
                self._record_usage(trace, usage, "judge")
            for usage in search_meta["spec_usages"]:
                self._record_usage(trace, usage, "spec")
            for stage_name, duration in search_meta["stage_times"].items():
                self._record_stage_time(trace, stage_name, duration)
            trace.effectiveness["contract_search"] = search_meta["effectiveness"]

        precomputed_code: str | None = None
        if (
            self.args.pipeline_mode in {"decomposition", "loop_b", "loop_a", "full", "reopenable_full"}
            and contract_candidates
            and self._contract_codegen_top_k() > 1
        ):
            spec, precomputed_code, codegen_search_meta = (
                self._generate_code_from_contract_candidates(problem, contract_candidates)
            )
            trace.effectiveness["contract_codegen_search"] = codegen_search_meta

        trace.spec_final = asdict(spec)
        final_score = self._score_spec(problem, spec)
        trace.final_spec_score = asdict(final_score)
        if not bool(getattr(self.args, "disable_property_feedback", False)):
            trace.property_clauses = [
                clause.to_dict() for clause in compile_property_clauses(spec)
            ]
        trace.raw_score_outputs.extend(
            getattr(
                final_score,
                "_raw_attempt_outputs",
                [getattr(final_score, "_raw_output", "")],
            )
        )
        trace.spec_issue_types.extend(self._extract_spec_issue_types(final_score))
        trace.residual_spec_issue_types = self._extract_residual_hard_spec_issues(final_score)
        trace.effectiveness["spec_score_final"] = self._build_spec_score_effectiveness(
            final_score,
            previous_score=initial_score,
        )
        self._record_usage(trace, getattr(final_score, "_usage", None), "judge")
        for extra_usage in getattr(final_score, "_extra_usages", []):
            self._record_usage(trace, extra_usage, "judge")
        self._record_stage_time(
            trace, "spec_score_final", getattr(final_score, "_stage_time", 0.0)
        )

        if (
            bool(getattr(self.args, "enable_executable_contract_oracle", False))
            and not bool(getattr(self.args, "disable_property_feedback", False))
        ):
            self._compile_and_validate_contract_oracle(problem, spec, trace)

        code = (
            precomputed_code
            if precomputed_code is not None
            else self._generate_code_from_spec(problem, spec)
        )
        trace.code_initial = code
        trace.raw_codegen_output = getattr(spec, "_last_codegen_output", "")
        trace.effectiveness["codegen"] = self._build_codegen_effectiveness(
            raw_output=trace.raw_codegen_output,
            code=code,
            strategy="spec_codegen",
            candidate_count=int(getattr(spec, "_last_codegen_candidate_count", 1) or 1),
            selected_candidate_index=int(getattr(spec, "_last_codegen_selected_index", 1) or 1),
            selected_error_type=str(
                ((getattr(spec, "_last_codegen_candidate_feedbacks", []) or [{}])[
                    max(0, int(getattr(spec, "_last_codegen_selected_index", 1) or 1) - 1)
                ] or {}).get("error_type", "")
            ),
        )
        self._record_usage(trace, getattr(spec, "_last_codegen_usage", None), "codegen")
        for extra_usage in getattr(spec, "_last_codegen_extra_usages", []):
            self._record_usage(trace, extra_usage, "codegen")
        self._record_stage_time(
            trace, "codegen", float(getattr(spec, "_last_codegen_stage_time", 0.0))
        )

        if self.args.pipeline_mode == "reopenable_full":
            spec, code, feedback_trace, reopen_meta = self._repair_code_reopenable(
                problem, spec, code
            )
            trace.spec_final = asdict(spec)
            trace.repair_iterations = max(0, len(feedback_trace) - 1)
            trace.loop_a_iterations = len(feedback_trace)
            trace.verifier_feedbacks.extend(feedback_trace)
            trace.raw_repair_outputs.extend(getattr(spec, "_repair_outputs", []))
            for usage in getattr(spec, "_repair_usages", []):
                self._record_usage(trace, usage, "repair")
            for usage in reopen_meta["spec_usages"]:
                self._record_usage(trace, usage, "spec")
            for duration in getattr(spec, "_repair_stage_times", []):
                self._record_stage_time(trace, "repair", float(duration))
            trace.effectiveness["repair_steps"] = list(
                getattr(spec, "_repair_effectiveness", [])
            )
            trace.effectiveness["reopenable_irl"] = reopen_meta["summary"]
            trace.final_code = code
            trace.passed = bool(feedback_trace[-1]["passed"]) if feedback_trace else False
            self._finalize_trace(trace)
            return trace

        if self.args.pipeline_mode in {"loop_a", "full"}:
            code, feedback_trace = self._repair_code(problem, spec, code)
            repair_feedback_count = len(feedback_trace)
            if (
                self.args.pipeline_mode == "full"
                and feedback_trace
                and not bool(feedback_trace[-1].get("passed", False))
                and self._post_failure_sal_max_iters() > 0
            ):
                final_feedback = self._feedback_from_dict(feedback_trace[-1])
                should_retry_sal, retry_reason = self._should_attempt_post_failure_sal(
                    final_feedback,
                    final_score,
                )
                if not should_retry_sal:
                    trace.effectiveness["post_failure_sal"] = {
                        "enabled": False,
                        "attempts": [],
                        "accepted": False,
                        "reason": retry_reason,
                    }
                else:
                    (
                        post_spec,
                        post_code,
                        post_feedbacks,
                        post_meta,
                    ) = self._post_failure_spec_regenerate(
                        problem,
                        spec,
                        code,
                        final_feedback,
                        final_score,
                    )
                    trace.raw_spec_outputs.extend(post_meta["raw_spec_outputs"])
                    trace.raw_score_outputs.extend(post_meta["raw_score_outputs"])
                    trace.raw_codegen_output = post_meta.get(
                        "raw_codegen_output",
                        trace.raw_codegen_output,
                    )
                    for usage in post_meta["spec_usages"]:
                        self._record_usage(trace, usage, "spec")
                    for usage in post_meta["judge_usages"]:
                        self._record_usage(trace, usage, "judge")
                    for usage in post_meta["codegen_usages"]:
                        self._record_usage(trace, usage, "codegen")
                    for stage_name, duration in post_meta["stage_times"].items():
                        self._record_stage_time(trace, stage_name, duration)
                    trace.effectiveness["post_failure_sal"] = post_meta["effectiveness"]
                    if post_feedbacks and post_feedbacks[-1].passed:
                        spec = post_spec
                        code = post_code
                        feedback_trace.extend(asdict(item) for item in post_feedbacks)
                        trace.spec_final = asdict(spec)
                        trace.final_spec_score = post_meta.get(
                            "accepted_spec_score",
                            trace.final_spec_score,
                        )
                        trace.property_clauses = [
                            clause.to_dict() for clause in compile_property_clauses(spec)
                        ]
            trace.repair_iterations = max(0, repair_feedback_count - 1)
            trace.loop_a_iterations = repair_feedback_count
            trace.verifier_feedbacks.extend(feedback_trace)
            trace.raw_repair_outputs.extend(getattr(spec, "_repair_outputs", []))
            for usage in getattr(spec, "_repair_usages", []):
                self._record_usage(trace, usage, "repair")
            for duration in getattr(spec, "_repair_stage_times", []):
                self._record_stage_time(trace, "repair", float(duration))
            trace.effectiveness["repair_steps"] = list(
                getattr(spec, "_repair_effectiveness", [])
            )
            trace.final_code = code
            trace.passed = bool(feedback_trace[-1]["passed"]) if feedback_trace else False
            self._finalize_trace(trace)
            return trace

        feedback = self._verify(problem, code, spec=spec)
        trace.verifier_feedbacks.append(asdict(feedback))
        trace.final_code = code
        trace.passed = feedback.passed
        self._finalize_trace(trace)
        return trace

    def _draft_spec(self, problem: "CodeGenerationProblem") -> StructuredSpec:
        started_at = time.perf_counter()
        output, usage = self.llm.generate(
            build_spec_draft_prompt(problem),
            role="spec_draft",
            temperature=self.args.spec_temperature,
            max_tokens=self.args.spec_max_tokens,
        )
        spec, raw_attempt_outputs, extra_usages = self._parse_spec_output(
            output, fallback_task=problem.question_title
        )
        spec._raw_output = output
        spec._raw_attempt_outputs = raw_attempt_outputs
        spec._usage = usage
        spec._extra_usages = extra_usages
        spec._stage_time = time.perf_counter() - started_at
        return spec

    def _score_spec(self, problem: "CodeGenerationProblem", spec: StructuredSpec) -> SpecScore:
        started_at = time.perf_counter()
        include_examples = not bool(getattr(self.args, "disable_example_grounded_sal", False))
        output, usage = self.llm.generate(
            build_spec_score_prompt(problem, spec, include_public_examples=include_examples),
            role="judge",
            temperature=self.args.judge_temperature,
            max_tokens=self.args.judge_max_tokens,
        )
        raw_attempt_outputs = [output]
        extra_usages = []
        score = SpecScore.from_llm_output(output)
        if not score.parse_ok:
            repair_output, repair_usage = self.llm.generate(
                build_spec_score_json_repair_prompt(output),
                role="judge_json_repair",
                temperature=0.0,
                max_tokens=self.args.judge_max_tokens,
            )
            raw_attempt_outputs.append(repair_output)
            extra_usages.append(repair_usage)
            repaired_score = SpecScore.from_llm_output(repair_output)
            if repaired_score.parse_ok:
                output = repair_output
                score = repaired_score
        score = self._sanitize_spec_score(score)
        score._raw_output = output
        score._raw_attempt_outputs = raw_attempt_outputs
        score._usage = usage
        score._extra_usages = extra_usages
        score._stage_time = time.perf_counter() - started_at
        return score

    def _compile_and_validate_contract_oracle(
        self,
        problem: "CodeGenerationProblem",
        spec: StructuredSpec,
        trace: ProblemTrace,
    ) -> None:
        if (problem.metadata or {}).get("func_name") == "__UNITTEST_HARNESS__":
            trace.effectiveness["executable_contract_oracle"] = {
                "enabled": False,
                "reason": "unittest_harness_native_assertions",
                "synthesized_assertion_count": 0,
                "validated_assertion_count": 0,
                "probe_count": 0,
            }
            return
        started_at = time.perf_counter()
        assertion_output, assertion_usage = self.llm.generate(
            build_executable_assertion_prompt(problem, spec),
            role="contract_assertion_compile",
            temperature=0.0,
            max_tokens=self.args.spec_max_tokens,
        )
        trace.raw_spec_outputs.append(assertion_output)
        self._record_usage(trace, assertion_usage, "spec")
        candidate_assertions = parse_executable_assertions(assertion_output)
        public_pairs = [
            (str(case.input), str(case.output))
            for case in list(getattr(problem, "public_test_cases", None) or [])
        ]
        retained_assertions, validation_records = validate_assertions_on_public_tests(
            candidate_assertions,
            public_pairs,
        )
        spec._executable_assertions = retained_assertions
        trace.executable_assertions = [item.to_dict() for item in retained_assertions]

        probes = []
        probe_enabled = bool(getattr(self.args, "enable_contract_probes", True))
        if probe_enabled:
            probe_output, probe_usage = self.llm.generate(
                build_contract_probe_prompt(problem, spec),
                role="contract_probe_compile",
                temperature=0.0,
                max_tokens=self.args.spec_max_tokens,
            )
            trace.raw_spec_outputs.append(probe_output)
            self._record_usage(trace, probe_usage, "spec")
            functional = bool((problem.metadata or {}).get("func_name", None))
            probes = parse_contract_probes(probe_output, functional=functional)
            spec._contract_probes = probes
            trace.contract_probes = [item.to_dict() for item in probes]

        elapsed = time.perf_counter() - started_at
        self._record_stage_time(trace, "contract_oracle_compile", elapsed)
        trace.effectiveness["executable_contract_oracle"] = {
            "enabled": True,
            "synthesized_assertion_count": len(candidate_assertions),
            "validated_assertion_count": len(retained_assertions),
            "validation_records": validation_records,
            "probe_count": len(probes),
            "elapsed_seconds": round(elapsed, 4),
        }

    @staticmethod
    def _normalize_issue_type(issue_type: str) -> str:
        return str(issue_type or "").strip().lower().replace(" ", "_").replace("-", "_")

    @staticmethod
    def _is_schema_meta_issue(text: str) -> bool:
        lowered = str(text or "").lower()
        if not lowered:
            return False
        if any(term in lowered for term in _SCHEMA_META_LITERALS):
            return True
        if any(term in lowered for term in _SCHEMA_META_DISPLAY_TERMS):
            return True
        if "edge case" in lowered or "edge cases" in lowered:
            return (
                "schema" in lowered
                or "json" in lowered
                or "field" in lowered
                or "does not provide a clear definition" in lowered
                or "not clearly defined" in lowered
            )
        return False

    @classmethod
    def _filter_schema_meta_items(cls, items: list[str]) -> list[str]:
        return [item for item in items if not cls._is_schema_meta_issue(item)]

    @classmethod
    def _score_issue_types(cls, score: SpecScore) -> set[str]:
        return {cls._normalize_issue_type(issue) for issue in score.issue_types}

    @classmethod
    def _has_hard_refine_signal(cls, score: SpecScore) -> bool:
        issue_types = cls._score_issue_types(score)
        if not score.example_consistent or score.example_mismatches:
            return True
        if score.missing_constraints or score.unsupported_constraints:
            return True
        if issue_types & _HARD_SPEC_ISSUE_TYPES:
            return True
        for issue in score.blocking_issues:
            lowered = str(issue).lower()
            if any(
                marker in lowered
                for marker in (
                    "missing",
                    "unsupported",
                    "must output",
                    "output format",
                    "return -1",
                    "no solution",
                    "edge",
                    "corner",
                    "example",
                )
            ):
                return True
        return False

    @classmethod
    def _has_grounded_ambiguity_signal(cls, score: SpecScore) -> bool:
        issue_types = cls._score_issue_types(score)
        if not (score.ambiguities or issue_types & _AMBIGUITY_SPEC_ISSUE_TYPES):
            return False
        grounded_items = (
            score.ambiguities
            + score.blocking_issues
            + score.supporting_evidence
            + score.edit_plan
        )
        return any(
            str(item).strip() and not cls._is_schema_meta_issue(str(item))
            for item in grounded_items
        )

    @classmethod
    def _semantic_issue_pressure(cls, score: SpecScore) -> int:
        issue_types = cls._score_issue_types(score)
        hard_type_count = len(issue_types & _HARD_SPEC_ISSUE_TYPES)
        grounded_ambiguity = 1 if cls._has_grounded_ambiguity_signal(score) else 0
        return (
            len(score.example_mismatches)
            + (1 if not score.example_consistent and not score.example_mismatches else 0)
            + len(score.missing_constraints)
            + len(score.unsupported_constraints)
            + len(score.blocking_issues)
            + hard_type_count
            + grounded_ambiguity
        )

    @classmethod
    def _sanitize_spec_score(cls, score: SpecScore) -> SpecScore:
        """Remove judge noise about the JSON schema before SAL decisions."""
        if not score.parse_ok:
            return score

        score.example_mismatches = cls._filter_schema_meta_items(score.example_mismatches)
        if not score.example_mismatches and score.example_consistent is False:
            # Retain explicit false only if backed by a grounded issue.
            if not (score.missing_constraints or score.unsupported_constraints or score.blocking_issues):
                score.example_consistent = True
        score.missing_constraints = cls._filter_schema_meta_items(score.missing_constraints)
        score.unsupported_constraints = cls._filter_schema_meta_items(score.unsupported_constraints)
        score.ambiguities = cls._filter_schema_meta_items(score.ambiguities)
        score.blocking_issues = cls._filter_schema_meta_items(score.blocking_issues)
        score.supporting_evidence = cls._filter_schema_meta_items(score.supporting_evidence)

        issue_types = []
        for issue_type in score.issue_types:
            normalized = cls._normalize_issue_type(issue_type)
            if normalized in _AMBIGUITY_SPEC_ISSUE_TYPES and not score.ambiguities:
                continue
            issue_types.append(issue_type)
        score.issue_types = issue_types

        if not cls._has_hard_refine_signal(score) and not cls._has_grounded_ambiguity_signal(score):
            score.requires_refine = False
            score.target_fields = []
            score.edit_plan = []
            score.proposed_patch = {}
            if not (
                score.example_mismatches
                or score.missing_constraints
                or score.unsupported_constraints
                or score.ambiguities
            ):
                score.blocking_issues = []
                score.action = ""
        return score

    def _should_run_semantic_loop(self, score: SpecScore) -> tuple[bool, str]:
        adaptive_threshold = float(getattr(self.args, "adaptive_sal_threshold", 0.0) or 0.0)
        if adaptive_threshold <= 0:
            return True, "enabled"
        if not score.parse_ok:
            return True, "score_unavailable"
        has_hard_signal = self._has_hard_refine_signal(score)
        has_grounded_ambiguity = self._has_grounded_ambiguity_signal(score)
        if score.overall < adaptive_threshold:
            return True, "low_sas_trigger"
        if has_hard_signal or has_grounded_ambiguity:
            return True, "semantic_issue_trigger"
        if score.overall >= adaptive_threshold:
            return False, "adaptive_threshold_met"
        return True, "enabled"

    def _should_attempt_spec_refine(self, score: SpecScore) -> tuple[bool, str]:
        if not score.parse_ok:
            return False, "score_unavailable"
        if score.overall >= self.args.spec_score_threshold:
            return False, "threshold_met"
        if not (
            score.missing_constraints
            or score.unsupported_constraints
            or score.ambiguities
            or score.blocking_issues
            or score.issue_types
            or score.proposed_patch
        ):
            return False, "no_material_issue"
        if not score.requires_refine:
            return False, "judge_no_refine"
        hard_signal = self._has_hard_refine_signal(score)
        grounded_ambiguity = self._has_grounded_ambiguity_signal(score)
        if (
            getattr(self.args, "spec_skip_ambiguity_only", True)
            and not score.missing_constraints
            and not score.unsupported_constraints
            and score.ambiguities
            and score.precision >= getattr(self.args, "spec_precision_floor", 85)
        ):
            return False, "ambiguity_only"
        if not hard_signal and not grounded_ambiguity:
            return False, "no_grounded_semantic_issue"
        if score.judge_confidence and score.judge_confidence < 40 and not (
            score.missing_constraints or score.unsupported_constraints or score.blocking_issues
        ):
            return False, "low_judge_confidence"
        if score.judge_confidence and score.judge_confidence < 60 and not hard_signal:
            return False, "low_confidence_soft_issue"
        if not score.target_fields or not score.edit_plan:
            return False, "no_edit_plan"
        return True, "eligible"

    def _accept_refined_spec(
        self,
        *,
        previous_spec: StructuredSpec,
        previous_score: SpecScore,
        candidate_spec: StructuredSpec,
        candidate_score: SpecScore,
    ) -> tuple[bool, str]:
        if not candidate_spec.parse_ok:
            return False, "rejected_parse_fail"
        if not candidate_score.parse_ok:
            return False, "rejected_candidate_score_unavailable"
        if self._spec_core_payload(previous_spec) == self._spec_core_payload(candidate_spec):
            return False, "rejected_unchanged_candidate"

        changed_fields = {
            field_name
            for field_name in self._spec_core_payload(previous_spec)
            if self._spec_core_payload(previous_spec).get(field_name)
            != self._spec_core_payload(candidate_spec).get(field_name)
        }
        if not changed_fields & set(self._material_spec_fields()):
            return False, "rejected_non_material_change"

        if bool(getattr(self.args, "disable_acceptance_gate", False)):
            return True, "accepted_gate_disabled"

        previous_example_mismatches = len(previous_score.example_mismatches)
        candidate_example_mismatches = len(candidate_score.example_mismatches)
        if previous_score.example_consistent and not candidate_score.example_consistent:
            return False, "rejected_example_consistency_regression"
        if candidate_example_mismatches > previous_example_mismatches:
            return False, "rejected_example_mismatch_increase"

        previous_unsupported = len(previous_score.unsupported_constraints)
        candidate_unsupported = len(candidate_score.unsupported_constraints)
        previous_missing = len(previous_score.missing_constraints)
        candidate_missing = len(candidate_score.missing_constraints)
        previous_blocking = len(previous_score.blocking_issues)
        candidate_blocking = len(candidate_score.blocking_issues)
        previous_pressure = self._semantic_issue_pressure(previous_score)
        candidate_pressure = self._semantic_issue_pressure(candidate_score)
        if candidate_unsupported > previous_unsupported:
            return False, "rejected_unsupported_increase"
        if candidate_missing > previous_missing and candidate_score.coverage <= previous_score.coverage:
            return False, "rejected_missing_issue_increase"
        if candidate_score.faithfulness < previous_score.faithfulness:
            return False, "rejected_faithfulness_drop"
        if candidate_score.overall < previous_score.overall:
            return False, "rejected_overall_drop"
        if (
            previous_score.judge_confidence
            and candidate_score.judge_confidence
            and candidate_score.judge_confidence + 10 < previous_score.judge_confidence
        ):
            return False, "rejected_confidence_drop"

        if (
            (not previous_score.example_consistent and candidate_score.example_consistent)
            or candidate_example_mismatches < previous_example_mismatches
        ) and candidate_score.faithfulness >= previous_score.faithfulness:
            return True, "accepted_resolved_example_mismatch"

        min_gain = int(getattr(self.args, "spec_min_improvement", 1))
        if (
            candidate_score.overall >= previous_score.overall + min_gain
            and (
                previous_pressure > 0
                or self._has_hard_refine_signal(previous_score)
                or self._has_grounded_ambiguity_signal(previous_score)
            )
        ):
            return True, "accepted_improved_overall"
        if candidate_unsupported < previous_unsupported:
            return True, "accepted_reduced_unsupported_constraints"
        if candidate_pressure < previous_pressure and candidate_score.faithfulness >= previous_score.faithfulness:
            return True, "accepted_reduced_semantic_issues"
        if (
            candidate_score.precision > previous_score.precision
            and candidate_score.coverage >= previous_score.coverage
            and candidate_score.faithfulness >= previous_score.faithfulness
            and previous_pressure > 0
        ):
            return True, "accepted_precision_gain"
        if (
            candidate_missing < previous_missing
            and candidate_score.coverage >= previous_score.coverage
            and candidate_score.faithfulness >= previous_score.faithfulness
        ):
            return True, "accepted_reduced_missing_constraints"
        if (
            candidate_blocking < previous_blocking
            and candidate_score.precision >= previous_score.precision
            and candidate_score.faithfulness >= previous_score.faithfulness
        ):
            return True, "accepted_reduced_blocking_issues"
        if (
            self._semantic_item_count(candidate_spec) > self._semantic_item_count(previous_spec)
            and candidate_score.precision > previous_score.precision
            and candidate_score.faithfulness >= previous_score.faithfulness
            and previous_pressure > 0
        ):
            return True, "accepted_added_semantic_signal"
        return False, "rejected_no_gain"

    @staticmethod
    def _validate_spec_patch_scope(
        patch: SpecPatch,
        current_spec: StructuredSpec,
        score: SpecScore,
    ) -> tuple[bool, str]:
        candidate_spec = patch.apply(current_spec)
        changed_fields = {
            field_name
            for field_name in patch.touched_fields()
            if getattr(current_spec, field_name) != getattr(candidate_spec, field_name)
        }
        if not changed_fields:
            return False, "rejected_empty_patch"

        forbidden_fields = set(score.do_not_change)
        if changed_fields & forbidden_fields:
            return False, "rejected_do_not_change_patch"

        allowed_fields = set(score.target_fields)
        if not changed_fields.issubset(allowed_fields):
            return False, "rejected_out_of_scope_patch"

        material_fields = {
            "inputs",
            "outputs",
            "constraints",
            "complexity_bounds",
            "rules",
            "edge_cases",
            "checkable_properties",
            "must_not_assume",
            "corner_triggers",
            "tie_break",
        }
        if not changed_fields & material_fields:
            return False, "rejected_non_material_patch"
        if "must_not_assume" in changed_fields:
            issue_types = DualLoopPipeline._score_issue_types(score)
            if not score.unsupported_constraints and "unsupported_assumption" not in issue_types:
                return False, "rejected_unjustified_must_not_assume_patch"

        return True, "patch_in_scope"

    def _refine_spec(
        self, problem: "CodeGenerationProblem", spec: StructuredSpec
    ) -> tuple[StructuredSpec, list[dict[str, Any]], dict[str, Any]]:
        score_trace: list[dict[str, Any]] = []
        refine_meta = {
            "raw_score_outputs": [],
            "raw_spec_outputs": [],
            "judge_usages": [],
            "spec_usages": [],
            "stage_times": {},
            "effectiveness_steps": [],
        }
        current = spec
        consecutive_skips = 0
        consecutive_rejections = 0
        for attempt_idx in range(self.args.spec_max_iters):
            score = self._score_spec(problem, current)
            score_trace.append(asdict(score))
            refine_meta["raw_score_outputs"].extend(
                getattr(score, "_raw_attempt_outputs", [getattr(score, "_raw_output", "")])
            )
            refine_meta["judge_usages"].append(getattr(score, "_usage", None))
            refine_meta["judge_usages"].extend(getattr(score, "_extra_usages", []))
            refine_meta["stage_times"]["spec_score_refine"] = (
                refine_meta["stage_times"].get("spec_score_refine", 0.0)
                + float(getattr(score, "_stage_time", 0.0))
            )
            should_refine, decision_reason = self._should_attempt_spec_refine(score)
            if not should_refine:
                refine_meta["effectiveness_steps"].append(
                    self._build_spec_refine_effectiveness(
                        previous_spec=current,
                        candidate_spec=current,
                        score_before=score,
                        candidate_score=None,
                        attempt_index=attempt_idx + 1,
                        effect="skipped",
                        reason=decision_reason,
                        accepted=False,
                        patch_source="none",
                    )
                )
                consecutive_skips += 1
                if decision_reason == "threshold_met" or consecutive_skips >= getattr(
                    self.args, "spec_max_rejected_refines", 1
                ):
                    break
                continue

            consecutive_skips = 0
            candidate_patch = score.to_candidate_patch()
            raw_attempt_outputs: list[str] = []
            extra_usages: list[dict[str, int | str]] = []
            patch_source = "judge_proposed_patch"
            patch_usage: dict[str, int | str] | None = None
            if candidate_patch.parse_ok:
                raw_attempt_outputs.append(
                    json.dumps(score.proposed_patch, ensure_ascii=True, indent=2)
                )
            else:
                patch_source = "refine_prompt_patch"
                started_at = time.perf_counter()
                refine_output, patch_usage = self.llm.generate(
                    build_spec_refine_prompt(problem, current, score),
                    role="spec_refine",
                    temperature=self.args.spec_temperature,
                    max_tokens=self.args.spec_max_tokens,
                )
                candidate_patch, raw_attempt_outputs, extra_usages = self._parse_spec_patch_output(
                    refine_output
                )
                refine_meta["stage_times"]["spec_refine"] = (
                    refine_meta["stage_times"].get("spec_refine", 0.0)
                    + (time.perf_counter() - started_at)
                )
            refine_meta["raw_spec_outputs"].extend(raw_attempt_outputs)
            if patch_usage is not None:
                refine_meta["spec_usages"].append(patch_usage)
            refine_meta["spec_usages"].extend(extra_usages)

            candidate_spec = current
            candidate_score: SpecScore | None = None
            patch_allowed = False
            accepted = False
            accept_reason = "rejected_parse_fail"
            patch_reason = "rejected_parse_fail"
            if candidate_patch.parse_ok:
                patch_allowed, patch_reason = self._validate_spec_patch_scope(
                    candidate_patch,
                    current,
                    score,
                )
                if patch_allowed:
                    candidate_spec = candidate_patch.apply(current)
                else:
                    if (
                        patch_source == "judge_proposed_patch"
                        and patch_reason
                        not in {
                            "rejected_do_not_change_patch",
                            "rejected_unjustified_must_not_assume_patch",
                        }
                    ):
                        started_at = time.perf_counter()
                        refine_output, patch_usage = self.llm.generate(
                            build_spec_refine_prompt(problem, current, score),
                            role="spec_refine",
                            temperature=self.args.spec_temperature,
                            max_tokens=self.args.spec_max_tokens,
                        )
                        fallback_patch, fallback_outputs, fallback_usages = (
                            self._parse_spec_patch_output(refine_output)
                        )
                        refine_meta["raw_spec_outputs"].extend(fallback_outputs)
                        if patch_usage is not None:
                            refine_meta["spec_usages"].append(patch_usage)
                        refine_meta["spec_usages"].extend(fallback_usages)
                        refine_meta["stage_times"]["spec_refine"] = (
                            refine_meta["stage_times"].get("spec_refine", 0.0)
                            + (time.perf_counter() - started_at)
                        )
                        if fallback_patch.parse_ok:
                            fallback_allowed, fallback_reason = self._validate_spec_patch_scope(
                                fallback_patch,
                                current,
                                score,
                            )
                            if fallback_allowed:
                                candidate_patch = fallback_patch
                                patch_allowed = True
                                patch_source = "refine_prompt_patch"
                                candidate_spec = candidate_patch.apply(current)
                            else:
                                accepted = False
                                accept_reason = fallback_reason
                        else:
                            accepted = False
                            accept_reason = patch_reason
                    else:
                        accepted = False
                        accept_reason = patch_reason
            else:
                accepted = False
                accept_reason = "rejected_parse_fail"

            if candidate_patch.parse_ok and patch_allowed:
                candidate_score = self._score_spec(problem, candidate_spec)
                refine_meta["raw_score_outputs"].extend(
                    getattr(
                        candidate_score,
                        "_raw_attempt_outputs",
                        [getattr(candidate_score, "_raw_output", "")],
                    )
                )
                refine_meta["judge_usages"].append(getattr(candidate_score, "_usage", None))
                refine_meta["judge_usages"].extend(
                    getattr(candidate_score, "_extra_usages", [])
                )
                refine_meta["stage_times"]["spec_score_refine"] = (
                    refine_meta["stage_times"].get("spec_score_refine", 0.0)
                    + float(getattr(candidate_score, "_stage_time", 0.0))
                )
                accepted, accept_reason = self._accept_refined_spec(
                    previous_spec=current,
                    previous_score=score,
                    candidate_spec=candidate_spec,
                    candidate_score=candidate_score,
                )

            refine_meta["effectiveness_steps"].append(
                self._build_spec_refine_effectiveness(
                    previous_spec=current,
                    candidate_spec=candidate_spec,
                    score_before=score,
                    candidate_score=candidate_score,
                    attempt_index=attempt_idx + 1,
                    effect="artifact_changed" if accepted else "no_effect",
                    reason=accept_reason,
                    accepted=accepted,
                    patch_source=patch_source,
                )
            )
            if accepted:
                current = candidate_spec
                consecutive_rejections = 0
            else:
                consecutive_rejections += 1
                if consecutive_rejections >= getattr(self.args, "spec_max_rejected_refines", 1):
                    break
        return current, score_trace, refine_meta

    def _set_baseline_meta(self, meta: dict[str, Any]) -> None:
        self._tls.baseline_meta = meta

    def _get_baseline_meta(self) -> dict[str, Any]:
        return dict(getattr(self._tls, "baseline_meta", None) or {})

    def _generate_code_baseline(self, problem: "CodeGenerationProblem") -> str:
        candidate_count = self._codegen_candidate_count()
        if candidate_count > 1:
            selected = self._select_best_codegen_candidate(
                problem,
                prompt=build_direct_codegen_prompt(problem),
                spec=None,
            )
            self._set_baseline_meta(
                {
                    "output": selected["raw_output"],
                    "usage": selected["usage"],
                    "extra_outputs": selected["extra_outputs"],
                    "extra_usages": selected["extra_usages"],
                    "stage_time": selected["stage_time"],
                    "candidate_count": selected["candidate_count"],
                    "selected_index": selected["selected_candidate_index"],
                    "feedback": selected["feedback"],
                }
            )
            return selected["code"]

        started_at = time.perf_counter()
        output, usage = self.llm.generate(
            build_direct_codegen_prompt(problem),
            role="codegen",
            temperature=self.args.codegen_temperature,
            max_tokens=self.args.codegen_max_tokens,
        )
        code, extra_outputs, extra_usages = self._extract_valid_code(output)
        self._set_baseline_meta(
            {
                "output": output,
                "usage": usage,
                "extra_outputs": extra_outputs,
                "extra_usages": extra_usages,
                "stage_time": time.perf_counter() - started_at,
                "candidate_count": 1,
                "selected_index": 1,
                "feedback": None,
            }
        )
        return code

    def _run_best_of_n_baseline(self, problem: "CodeGenerationProblem") -> dict[str, Any]:
        started_at = time.perf_counter()
        budget = max(
            1,
            int(
                getattr(self.args, "best_of_n_candidates", 0)
                or getattr(self.args, "codegen_num_candidates", 11)
                or 11
            ),
        )
        stop_early = bool(getattr(self.args, "best_of_n_stop_early", False))
        prompt = build_direct_codegen_prompt(problem)
        records: list[dict[str, Any]] = []
        usages: list[dict[str, int | str]] = []
        temp = max(0.2, float(self.args.codegen_temperature or 0.2)) if budget > 1 else self.args.codegen_temperature

        if (
            not stop_early
            and budget > 1
            and isinstance(LLMAdapter, type)
            and isinstance(self.llm, LLMAdapter)
        ):
            batch_pairs = self.llm.generate_many(
                [prompt] * budget,
                role="best_of_n_codegen",
                temperature=temp,
                max_tokens=self.args.codegen_max_tokens,
            )
            for idx, (output, usage) in enumerate(batch_pairs):
                usages.append(usage)
                code, extra_outputs, extra_usages = self._extract_valid_code(output)
                usages.extend(extra_usages)
                feedback = (
                    self._verify(problem, code)
                    if code
                    else self._invalid_codegen_feedback(
                        "Candidate could not be parsed into valid Python code."
                    )
                )
                output_sig = (
                    " ".join((feedback.output or "").strip().split())
                    if not feedback.passed
                    else "__PUBLIC_PASSED__"
                )
                cand_toks = int(usage.get("total_tokens", 0) or 0) + sum(
                    int(u.get("total_tokens", 0) or 0) for u in extra_usages
                )
                records.append(
                    {
                        "candidate_index": idx + 1,
                        "raw_output": output,
                        "extra_outputs": extra_outputs,
                        "code": code,
                        "feedback": feedback,
                        "output_sig": output_sig,
                        "total_tokens": cand_toks,
                    }
                )
        else:
            for idx in range(budget):
                output, usage = self.llm.generate(
                    prompt,
                    role="best_of_n_codegen",
                    temperature=temp,
                    max_tokens=self.args.codegen_max_tokens,
                )
                usages.append(usage)
                code, extra_outputs, extra_usages = self._extract_valid_code(output)
                usages.extend(extra_usages)
                feedback = (
                    self._verify(problem, code)
                    if code
                    else self._invalid_codegen_feedback(
                        "Candidate could not be parsed into valid Python code."
                    )
                )
                output_sig = (
                    " ".join((feedback.output or "").strip().split())
                    if not feedback.passed
                    else "__PUBLIC_PASSED__"
                )
                cand_toks = int(usage.get("total_tokens", 0) or 0) + sum(
                    int(u.get("total_tokens", 0) or 0) for u in extra_usages
                )
                records.append(
                    {
                        "candidate_index": idx + 1,
                        "raw_output": output,
                        "extra_outputs": extra_outputs,
                        "code": code,
                        "feedback": feedback,
                        "output_sig": output_sig,
                        "total_tokens": cand_toks,
                    }
                )
                if stop_early and feedback.passed:
                    break

        sig_counts = Counter(item["output_sig"] for item in records if item["code"])
        best_record = min(
            records,
            key=lambda item: (
                *self._candidate_feedback_rank(item["feedback"]),
                -sig_counts.get(item["output_sig"], 0),
                int(item["candidate_index"]),
            ),
        )
        return {
            "initial_code": records[0]["code"] if records else "",
            "code": str(best_record["code"]),
            "raw_output": str(best_record["raw_output"]),
            "feedback": best_record["feedback"],
            "candidate_count": len(records),
            "selected_candidate_index": int(best_record["candidate_index"]),
            "usages": usages,
            "stage_time": time.perf_counter() - started_at,
            "summary": {
                "budget": budget,
                "stop_early": stop_early,
                "generated_candidates": len(records),
                "public_pass_candidates": sum(1 for r in records if r["feedback"].passed),
                "selected_candidate_index": int(best_record["candidate_index"]),
                "candidates": [
                    {
                        "candidate_index": int(r["candidate_index"]),
                        "code": str(r["code"]),
                        "passed": bool(r["feedback"].passed),
                        "error_type": str(r["feedback"].error_type),
                        "feedback_rank": list(self._candidate_feedback_rank(r["feedback"])),
                        "output_sig": str(r["output_sig"]),
                        "total_tokens": int(r.get("total_tokens", 0)),
                    }
                    for r in records
                ],
            },
        }

    def _codegen_candidate_count(self) -> int:
        return max(1, int(getattr(self.args, "codegen_num_candidates", 1) or 1))

    def _repair_candidate_count(self) -> int:
        return max(1, int(getattr(self.args, "repair_num_candidates", 1) or 1))

    def _adaptive_candidate_budget_enabled(self) -> bool:
        return bool(getattr(self.args, "adaptive_candidate_budget", False))

    def _adaptive_codegen_max_candidates(self) -> int:
        base = self._codegen_candidate_count()
        return max(base, int(getattr(self.args, "adaptive_codegen_max_candidates", base) or base))

    def _adaptive_repair_max_candidates(self) -> int:
        base = self._repair_candidate_count()
        return max(base, int(getattr(self.args, "adaptive_repair_max_candidates", base) or base))

    def _codegen_candidate_count_for_spec(self, spec: StructuredSpec | None) -> int:
        base = self._codegen_candidate_count()
        if not self._adaptive_candidate_budget_enabled() or spec is None:
            return base

        property_count = len(compile_property_clauses(spec))
        semantic_count = self._semantic_item_count(spec)
        if property_count == 0 and semantic_count <= 3 and base > 1:
            return 1
        if property_count >= 2 or semantic_count >= 8:
            return min(self._adaptive_codegen_max_candidates(), base + 1)
        return base

    def _repair_candidate_count_for_feedback(
        self,
        feedback: VerifierFeedback,
        *,
        stagnant_attempts: int = 0,
        repeated_failure_count: int = 0,
    ) -> int:
        base = self._repair_candidate_count()
        if not self._adaptive_candidate_budget_enabled():
            return base

        cap = self._adaptive_repair_max_candidates()
        if feedback.error_type in {"runtime_error", "verifier_error", "invalid_candidate"}:
            return min(cap, max(1, min(base, 2)))
        if feedback.error_type == "wrong_answer" and (
            feedback.property_feedbacks or stagnant_attempts > 0 or repeated_failure_count > 0
        ):
            return min(cap, max(base + 1, 2))
        return base

    def _post_failure_sal_max_iters(self) -> int:
        return max(0, int(getattr(self.args, "post_failure_sal_max_iters", 0) or 0))

    def _contract_population_size(self) -> int:
        return max(1, int(getattr(self.args, "contract_search_population_size", 1) or 1))

    def _contract_search_rounds(self) -> int:
        return max(0, int(getattr(self.args, "contract_search_rounds", 0) or 0))

    def _contract_search_top_k(self) -> int:
        return max(1, int(getattr(self.args, "contract_search_top_k", 1) or 1))

    def _contract_codegen_top_k(self) -> int:
        return max(1, int(getattr(self.args, "contract_search_codegen_top_k", 1) or 1))

    def _contract_search_enabled(self) -> bool:
        return self._contract_population_size() > 1 and self._contract_search_rounds() > 0

    @staticmethod
    def _contract_search_allowed_fields() -> set[str]:
        return {
            "outputs",
            "constraints",
            "complexity_bounds",
            "rules",
            "edge_cases",
            "checkable_properties",
            "must_not_assume",
            "corner_triggers",
            "tie_break",
        }

    def _contract_fitness(self, spec: StructuredSpec, score: SpecScore) -> float:
        property_bonus = min(5, len(compile_property_clauses(spec)))
        issue_penalty = (
            3.0 * len(score.unsupported_constraints)
            + 2.0 * len(score.missing_constraints)
            + 1.5 * len(score.blocking_issues)
            + 0.5 * len(score.ambiguities)
        )
        confidence_bonus = 0.02 * float(score.judge_confidence or 0)
        return round(float(score.overall) + property_bonus + confidence_bonus - issue_penalty, 4)

    def _validate_contract_search_patch(
        self, patch: SpecPatch, current_spec: StructuredSpec
    ) -> tuple[bool, str]:
        if not patch.parse_ok:
            return False, "rejected_parse_fail"
        candidate_spec = patch.apply(current_spec)
        changed_fields = {
            field_name
            for field_name in patch.touched_fields()
            if getattr(current_spec, field_name) != getattr(candidate_spec, field_name)
        }
        if not changed_fields:
            return False, "rejected_empty_patch"
        if not changed_fields.issubset(self._contract_search_allowed_fields()):
            return False, "rejected_out_of_scope_patch"
        if not changed_fields & set(self._material_spec_fields()):
            return False, "rejected_non_material_patch"
        return True, "patch_in_scope"

    def _make_contract_candidate_record(
        self,
        *,
        spec: StructuredSpec,
        score: SpecScore,
        source: str,
        round_index: int,
        candidate_index: int,
        patch_reason: str = "",
    ) -> dict[str, Any]:
        return {
            "spec": spec,
            "score": score,
            "fitness": self._contract_fitness(spec, score),
            "source": source,
            "round_index": round_index,
            "candidate_index": candidate_index,
            "patch_reason": patch_reason,
        }

    @staticmethod
    def _contract_candidate_effect_record(record: dict[str, Any]) -> dict[str, Any]:
        score = record["score"]
        spec = record["spec"]
        return {
            "source": record.get("source", ""),
            "round_index": int(record.get("round_index", 0)),
            "candidate_index": int(record.get("candidate_index", 0)),
            "fitness": float(record.get("fitness", 0.0)),
            "sas": int(score.overall),
            "coverage": int(score.coverage),
            "faithfulness": int(score.faithfulness),
            "precision": int(score.precision),
            "judge_confidence": int(score.judge_confidence),
            "semantic_item_count": sum(
                len(getattr(spec, field_name, []) or [])
                for field_name in DualLoopPipeline._material_spec_fields()
            ),
            "property_clause_count": len(compile_property_clauses(spec)),
            "missing_count": len(score.missing_constraints),
            "unsupported_count": len(score.unsupported_constraints),
            "blocking_count": len(score.blocking_issues),
            "patch_reason": str(record.get("patch_reason", "")),
        }

    def _search_contract_population(
        self, problem: "CodeGenerationProblem", seed_spec: StructuredSpec
    ) -> tuple[StructuredSpec, list[dict[str, Any]], dict[str, Any]]:
        population_size = self._contract_population_size()
        search_rounds = self._contract_search_rounds()
        top_k = self._contract_search_top_k()
        meta = {
            "raw_score_outputs": [],
            "raw_spec_outputs": [],
            "judge_usages": [],
            "spec_usages": [],
            "stage_times": {},
            "score_trace": [],
            "effectiveness": {
                "enabled": True,
                "population_size": population_size,
                "search_rounds": search_rounds,
                "top_k": top_k,
                "candidates": [],
                "selected": {},
            },
        }

        started_at = time.perf_counter()
        seed_score = self._score_spec(problem, seed_spec)
        meta["raw_score_outputs"].extend(
            getattr(seed_score, "_raw_attempt_outputs", [getattr(seed_score, "_raw_output", "")])
        )
        meta["judge_usages"].append(getattr(seed_score, "_usage", None))
        meta["judge_usages"].extend(getattr(seed_score, "_extra_usages", []))
        meta["stage_times"]["contract_search_score"] = (
            meta["stage_times"].get("contract_search_score", 0.0)
            + float(getattr(seed_score, "_stage_time", 0.0))
        )
        meta["score_trace"].append(asdict(seed_score))

        population = [
            self._make_contract_candidate_record(
                spec=seed_spec,
                score=seed_score,
                source="seed",
                round_index=0,
                candidate_index=0,
                patch_reason="seed_contract",
            )
        ]
        generated_count = 0

        for round_index in range(1, search_rounds + 1):
            parents = sorted(population, key=lambda item: item["fitness"], reverse=True)[
                : max(1, min(top_k, len(population)))
            ]
            for candidate_index in range(1, population_size):
                parent = parents[(candidate_index - 1) % len(parents)]
                parent_spec = parent["spec"]
                parent_score = parent["score"]
                mutation_started = time.perf_counter()
                mutation_output, mutation_usage = self.llm.generate(
                    build_spec_search_mutation_prompt(
                        problem,
                        parent_spec,
                        parent_score,
                        round_index=round_index,
                        candidate_index=candidate_index,
                    ),
                    role="spec_search",
                    temperature=float(
                        getattr(self.args, "contract_search_temperature", 0.35) or 0.35
                    ),
                    max_tokens=self.args.spec_max_tokens,
                )
                patch, raw_outputs, extra_usages = self._parse_spec_patch_output(
                    mutation_output
                )
                meta["raw_spec_outputs"].extend(raw_outputs)
                meta["spec_usages"].append(mutation_usage)
                meta["spec_usages"].extend(extra_usages)
                meta["stage_times"]["contract_search_mutate"] = (
                    meta["stage_times"].get("contract_search_mutate", 0.0)
                    + (time.perf_counter() - mutation_started)
                )
                patch_allowed, patch_reason = self._validate_contract_search_patch(
                    patch, parent_spec
                )
                if not patch_allowed:
                    meta["effectiveness"]["candidates"].append(
                        {
                            "source": "mutation",
                            "round_index": round_index,
                            "candidate_index": candidate_index,
                            "accepted_for_population": False,
                            "patch_reason": patch_reason,
                        }
                    )
                    continue

                candidate_spec = patch.apply(parent_spec)
                candidate_score = self._score_spec(problem, candidate_spec)
                meta["raw_score_outputs"].extend(
                    getattr(
                        candidate_score,
                        "_raw_attempt_outputs",
                        [getattr(candidate_score, "_raw_output", "")],
                    )
                )
                meta["judge_usages"].append(getattr(candidate_score, "_usage", None))
                meta["judge_usages"].extend(getattr(candidate_score, "_extra_usages", []))
                meta["stage_times"]["contract_search_score"] = (
                    meta["stage_times"].get("contract_search_score", 0.0)
                    + float(getattr(candidate_score, "_stage_time", 0.0))
                )
                meta["score_trace"].append(asdict(candidate_score))
                generated_count += 1
                record = self._make_contract_candidate_record(
                    spec=candidate_spec,
                    score=candidate_score,
                    source="mutation",
                    round_index=round_index,
                    candidate_index=candidate_index,
                    patch_reason=patch_reason,
                )
                population.append(record)
                effect_record = self._contract_candidate_effect_record(record)
                effect_record["accepted_for_population"] = True
                meta["effectiveness"]["candidates"].append(effect_record)

            population = sorted(
                population, key=lambda item: item["fitness"], reverse=True
            )[:population_size]

        ranked_population = sorted(population, key=lambda item: item["fitness"], reverse=True)
        selected = ranked_population[0]
        meta["effectiveness"]["generated_candidate_count"] = generated_count
        meta["effectiveness"]["elapsed_seconds"] = round(time.perf_counter() - started_at, 4)
        meta["effectiveness"]["selected"] = self._contract_candidate_effect_record(selected)
        meta["effectiveness"]["top_candidates"] = [
            self._contract_candidate_effect_record(record)
            for record in ranked_population[:top_k]
        ]
        return selected["spec"], ranked_population, meta

    @staticmethod
    def _invalid_codegen_feedback(message: str) -> VerifierFeedback:
        return VerifierFeedback(
            passed=False,
            error_type="invalid_candidate",
            field="Non-checkable Notes",
            message=message,
            repair_hint="Produce valid Python code before execution-based verification.",
        )

    @staticmethod
    def _safe_int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_float(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _token_count_delta(output: str, expected: str) -> int:
        return abs(len(str(output or "").split()) - len(str(expected or "").split()))

    @staticmethod
    def _runtime_error_kind(message: str) -> str:
        lowered = (message or "").lower()
        if "syntaxerror" in lowered or "indentationerror" in lowered:
            return "syntax"
        if "importerror" in lowered or "modulenotfounderror" in lowered:
            return "import"
        if "indexerror" in lowered or "keyerror" in lowered:
            return "container"
        if "valueerror" in lowered or "typeerror" in lowered:
            return "type_value"
        if "recursionerror" in lowered:
            return "recursion"
        return "runtime"

    @staticmethod
    def _property_violation_weight(property_type: str) -> float:
        if str(property_type).startswith("exec_assertion:"):
            return 3.0
        if property_type in {"probe_time_limit_exceeded", "probe_runtime_error"}:
            return 3.5
        if str(property_type).startswith("probe_"):
            return 2.5
        weights = {
            "same_multiset": 3.0,
            "sorted_order": 2.5,
            "distinct_output": 2.5,
            "same_length": 2.0,
            "numeric_output": 2.0,
            "boolean_output": 2.0,
            "yes_no_output": 2.0,
            "modulo_output": 2.0,
            "non_negative_output": 1.5,
        }
        return weights.get(property_type, 1.0)

    def _weighted_property_violation_score(self, feedback: VerifierFeedback) -> float:
        score = 0.0
        for item in feedback.property_feedbacks or []:
            if item.get("passed") is True:
                continue
            score += self._property_violation_weight(str(item.get("property_type", "")))
        return round(score, 4)

    @staticmethod
    def _probe_violation_count(feedback: VerifierFeedback) -> int:
        metadata = feedback.raw_metadata or {}
        probe_items = metadata.get("probe_property_feedbacks") or []
        return len(probe_items) if isinstance(probe_items, list) else 0

    def _candidate_feedback_rank(self, feedback: VerifierFeedback) -> tuple[Any, ...]:
        error_priority = {
            "accepted": 0,
            "wrong_answer": 1,
            "runtime_error": 2,
            "time_limit_exceeded": 3,
            "verifier_error": 4,
            "invalid_candidate": 5,
            "unknown_failure": 6,
        }
        metadata = feedback.raw_metadata or {}
        passed_count = self._safe_int(metadata.get("passed_test_count"), 0)
        total_count = self._safe_int(metadata.get("total_test_count"), 0)
        passed_ratio = self._safe_float(metadata.get("passed_test_ratio"), 0.0)
        first_failed = self._safe_int(metadata.get("first_failed_test_index"), -1)
        failure_progress = first_failed if first_failed >= 0 else total_count
        output_delta = self._safe_int(
            metadata.get("output_token_count_delta"),
            self._token_count_delta(feedback.output, feedback.expected),
        )
        empty_output_penalty = 1 if feedback.error_type == "wrong_answer" and not (feedback.output or "").strip() else 0
        probe_violations = self._probe_violation_count(feedback)
        return (
            0 if feedback.passed else 1,
            probe_violations,
            -passed_ratio,
            -passed_count,
            -failure_progress,
            error_priority.get(feedback.error_type, 99),
            self._weighted_property_violation_score(feedback),
            empty_output_penalty,
            len(feedback.violated_spec_items or []),
            output_delta,
            -self._matching_line_count(feedback),
        )

    def _candidate_feedback_summary(self, feedback: VerifierFeedback) -> dict[str, Any]:
        metadata = feedback.raw_metadata or {}
        return {
            "passed": bool(feedback.passed),
            "error_type": feedback.error_type,
            "passed_test_count": self._safe_int(metadata.get("passed_test_count"), 0),
            "total_test_count": self._safe_int(metadata.get("total_test_count"), 0),
            "passed_test_ratio": round(self._safe_float(metadata.get("passed_test_ratio"), 0.0), 4),
            "first_failed_test_index": self._safe_int(metadata.get("first_failed_test_index"), -1),
            "property_violation_count": len(feedback.property_feedbacks or []),
            "weighted_property_violation_score": self._weighted_property_violation_score(feedback),
            "violated_spec_item_count": len(feedback.violated_spec_items or []),
            "matching_line_count": self._matching_line_count(feedback),
            "output_empty": bool(metadata.get("output_empty", not bool((feedback.output or "").strip()))),
            "output_token_count_delta": self._safe_int(
                metadata.get("output_token_count_delta"),
                self._token_count_delta(feedback.output, feedback.expected),
            ),
            "runtime_error_kind": str(metadata.get("runtime_error_kind", "")),
            "rank": list(self._candidate_feedback_rank(feedback)),
        }

    def _select_best_codegen_candidate(
        self,
        problem: "CodeGenerationProblem",
        *,
        prompt: str,
        spec: StructuredSpec | None,
    ) -> dict[str, Any]:
        candidate_records: list[dict[str, Any]] = []
        total_started_at = time.perf_counter()
        candidate_count = self._codegen_candidate_count_for_spec(spec)

        for candidate_index in range(candidate_count):
            output, usage = self.llm.generate(
                prompt,
                role="codegen",
                temperature=self.args.codegen_temperature,
                max_tokens=self.args.codegen_max_tokens,
            )
            code, extra_outputs, extra_usages = self._extract_valid_code(output)
            if code:
                feedback = self._verify(problem, code, spec=spec)
            else:
                feedback = self._invalid_codegen_feedback(
                    "Candidate could not be parsed into valid Python code."
                )

            candidate_records.append(
                {
                    "candidate_index": candidate_index + 1,
                    "raw_output": output,
                    "usage": usage,
                    "code": code,
                    "extra_outputs": extra_outputs,
                    "extra_usages": extra_usages,
                    "feedback": feedback,
                }
            )

            if feedback.passed and self._probe_violation_count(feedback) == 0:
                break

        best_record = min(
            candidate_records,
            key=lambda record: self._candidate_feedback_rank(record["feedback"]),
        )
        chosen_index = int(best_record["candidate_index"])
        chosen_code = str(best_record["code"])
        chosen_raw_output = str(best_record["raw_output"])
        chosen_usage = best_record["usage"]
        chosen_extra_outputs = list(best_record["extra_outputs"])
        chosen_extra_usages = list(best_record["extra_usages"])
        all_extra_outputs: list[str] = []
        all_extra_usages: list[dict[str, int | str]] = []

        for record in candidate_records:
            if int(record["candidate_index"]) == chosen_index:
                continue
            all_extra_outputs.append(str(record["raw_output"]))
            all_extra_usages.append(record["usage"])
            all_extra_outputs.extend(record["extra_outputs"])
            all_extra_usages.extend(record["extra_usages"])

        all_extra_outputs.extend(chosen_extra_outputs)
        all_extra_usages.extend(chosen_extra_usages)

        return {
            "code": chosen_code,
            "raw_output": chosen_raw_output,
            "usage": chosen_usage,
            "extra_outputs": all_extra_outputs,
            "extra_usages": all_extra_usages,
            "feedback": best_record["feedback"],
            "candidate_count": len(candidate_records),
            "selected_candidate_index": chosen_index,
            "stage_time": time.perf_counter() - total_started_at,
            "candidate_feedbacks": [
                {
                    **asdict(record["feedback"]),
                    "selection_summary": self._candidate_feedback_summary(record["feedback"]),
                }
                for record in candidate_records
            ],
        }

    def _generate_code_from_contract_candidates(
        self, problem: "CodeGenerationProblem", candidates: list[dict[str, Any]]
    ) -> tuple[StructuredSpec, str, dict[str, Any]]:
        top_k = min(self._contract_codegen_top_k(), len(candidates))
        ranked_candidates = sorted(candidates, key=lambda item: item["fitness"], reverse=True)[
            :top_k
        ]
        code_records: list[dict[str, Any]] = []
        total_stage_time = 0.0

        for contract_index, candidate in enumerate(ranked_candidates, start=1):
            candidate_spec = candidate["spec"]
            candidate_result = self._select_best_codegen_candidate(
                problem,
                prompt=build_code_from_spec_prompt(problem, candidate_spec),
                spec=candidate_spec,
            )
            total_stage_time += float(candidate_result["stage_time"])
            code_records.append(
                {
                    "contract_index": contract_index,
                    "contract_fitness": float(candidate["fitness"]),
                    "contract_sas": int(candidate["score"].overall),
                    "contract_source": str(candidate.get("source", "")),
                    "spec": candidate_spec,
                    "score": candidate["score"],
                    "code": candidate_result["code"],
                    "raw_output": candidate_result["raw_output"],
                    "usage": candidate_result["usage"],
                    "extra_outputs": candidate_result["extra_outputs"],
                    "extra_usages": candidate_result["extra_usages"],
                    "feedback": candidate_result["feedback"],
                    "candidate_count": candidate_result["candidate_count"],
                    "selected_candidate_index": candidate_result["selected_candidate_index"],
                    "candidate_feedbacks": candidate_result["candidate_feedbacks"],
                }
            )
            if candidate_result["feedback"].passed:
                break

        best_record = min(
            code_records,
            key=lambda record: (
                *self._candidate_feedback_rank(record["feedback"]),
                -float(record["contract_fitness"]),
            ),
        )
        selected_spec = best_record["spec"]
        selected_code = str(best_record["code"])

        extra_outputs: list[str] = []
        extra_usages: list[dict[str, int | str]] = []
        candidate_feedbacks: list[dict[str, Any]] = []
        global_candidate_count = 0
        selected_global_index = 1
        for record in code_records:
            start_index = global_candidate_count + 1
            global_candidate_count += int(record["candidate_count"])
            candidate_feedbacks.extend(record["candidate_feedbacks"])
            if record is best_record:
                selected_global_index = start_index + int(record["selected_candidate_index"]) - 1
                extra_outputs.extend(record["extra_outputs"])
                extra_usages.extend(record["extra_usages"])
                continue
            extra_outputs.append(str(record["raw_output"]))
            extra_usages.append(record["usage"])
            extra_outputs.extend(record["extra_outputs"])
            extra_usages.extend(record["extra_usages"])

        selected_spec._last_codegen_output = best_record["raw_output"]
        selected_spec._last_codegen_usage = best_record["usage"]
        selected_spec._last_codegen_stage_time = total_stage_time
        selected_spec._last_codegen_extra_outputs = extra_outputs
        selected_spec._last_codegen_extra_usages = extra_usages
        selected_spec._last_codegen_candidate_count = global_candidate_count
        selected_spec._last_codegen_selected_index = selected_global_index
        selected_spec._last_codegen_candidate_feedbacks = candidate_feedbacks

        meta = {
            "enabled": True,
            "top_k": top_k,
            "evaluated_contract_count": len(code_records),
            "total_codegen_candidates": global_candidate_count,
            "selected_contract_index": int(best_record["contract_index"]),
            "selected_contract_fitness": float(best_record["contract_fitness"]),
            "selected_contract_sas": int(best_record["contract_sas"]),
            "selected_candidate_index": selected_global_index,
            "selected_error_type": best_record["feedback"].error_type,
            "selected_passed": bool(best_record["feedback"].passed),
            "contracts": [
                {
                    "contract_index": int(record["contract_index"]),
                    "contract_fitness": float(record["contract_fitness"]),
                    "contract_sas": int(record["contract_sas"]),
                    "contract_source": str(record["contract_source"]),
                    "passed": bool(record["feedback"].passed),
                    "error_type": record["feedback"].error_type,
                    "candidate_count": int(record["candidate_count"]),
                }
                for record in code_records
            ],
        }
        return selected_spec, selected_code, meta

    def _generate_code_from_spec(
        self, problem: "CodeGenerationProblem", spec: StructuredSpec
    ) -> str:
        candidate_result = self._select_best_codegen_candidate(
            problem,
            prompt=build_code_from_spec_prompt(problem, spec),
            spec=spec,
        )
        spec._last_codegen_output = candidate_result["raw_output"]
        spec._last_codegen_usage = candidate_result["usage"]
        spec._last_codegen_stage_time = candidate_result["stage_time"]
        spec._last_codegen_extra_outputs = candidate_result["extra_outputs"]
        spec._last_codegen_extra_usages = candidate_result["extra_usages"]
        spec._last_codegen_candidate_count = candidate_result["candidate_count"]
        spec._last_codegen_selected_index = candidate_result["selected_candidate_index"]
        spec._last_codegen_candidate_feedbacks = candidate_result["candidate_feedbacks"]
        return candidate_result["code"]

    @staticmethod
    def _ensure_repair_buffers(spec: StructuredSpec) -> None:
        if not hasattr(spec, "_repair_outputs"):
            spec._repair_outputs = []
        if not hasattr(spec, "_repair_usages"):
            spec._repair_usages = []
        if not hasattr(spec, "_repair_stage_times"):
            spec._repair_stage_times = []

    @staticmethod
    def _feedback_from_dict(payload: dict[str, Any]) -> VerifierFeedback:
        return VerifierFeedback(
            passed=bool(payload.get("passed", False)),
            error_type=str(payload.get("error_type", "unknown_failure")),
            field=str(payload.get("field", "unknown")),
            message=str(payload.get("message", "")),
            input=str(payload.get("input", "")),
            output=str(payload.get("output", "")),
            expected=str(payload.get("expected", "")),
            violated_spec_items=list(payload.get("violated_spec_items", []) or []),
            property_feedbacks=list(payload.get("property_feedbacks", []) or []),
            repair_hint=str(payload.get("repair_hint", "")),
            raw_metadata=dict(payload.get("raw_metadata", {}) or {}),
        )

    @staticmethod
    def _feedback_has_semantic_signal(feedback: VerifierFeedback) -> bool:
        return bool(
            feedback.error_type == "wrong_answer"
            and (
                feedback.property_feedbacks
                or feedback.violated_spec_items
                or (feedback.input and feedback.expected)
            )
        )

    def _should_attempt_post_failure_sal(
        self,
        feedback: VerifierFeedback,
        score: SpecScore,
    ) -> tuple[bool, str]:
        if not self._feedback_has_semantic_signal(feedback):
            return False, "no_semantic_failure_signal"

        threshold = int(getattr(self.args, "spec_score_threshold", 80) or 80)
        margin = max(0, int(getattr(self.args, "attribution_spec_margin", 5) or 0))
        if score.overall < threshold:
            return True, "low_final_sas"
        if feedback.property_feedbacks and score.overall <= threshold + margin:
            return True, "property_violation_with_borderline_sas"
        if feedback.violated_spec_items and score.overall <= threshold + margin:
            return True, "spec_item_violation_with_borderline_sas"
        if self._has_hard_refine_signal(score):
            return True, "hard_spec_issue_remaining"
        return False, "implementation_likely_after_repair"

    def _post_failure_spec_regenerate(
        self,
        problem: "CodeGenerationProblem",
        spec: StructuredSpec,
        code: str,
        feedback: VerifierFeedback,
        previous_score: SpecScore,
    ) -> tuple[StructuredSpec, str, list[VerifierFeedback], dict[str, Any]]:
        meta = {
            "raw_spec_outputs": [],
            "raw_score_outputs": [],
            "spec_usages": [],
            "judge_usages": [],
            "codegen_usages": [],
            "stage_times": {},
            "raw_codegen_output": "",
            "accepted_spec_score": {},
            "effectiveness": {
                "enabled": True,
                "attempts": [],
                "accepted": False,
                "reason": "not_attempted",
            },
        }
        if not self._feedback_has_semantic_signal(feedback):
            meta["effectiveness"]["reason"] = "no_semantic_failure_signal"
            return spec, code, [], meta

        current_spec = spec
        for attempt_index in range(1, self._post_failure_sal_max_iters() + 1):
            started_at = time.perf_counter()
            patch_output, patch_usage = self.llm.generate(
                build_post_failure_spec_refine_prompt(problem, current_spec, feedback),
                role="post_failure_spec_refine",
                temperature=self.args.spec_temperature,
                max_tokens=self.args.spec_max_tokens,
            )
            patch, raw_outputs, extra_usages = self._parse_spec_patch_output(patch_output)
            meta["raw_spec_outputs"].extend(raw_outputs)
            meta["spec_usages"].append(patch_usage)
            meta["spec_usages"].extend(extra_usages)
            meta["stage_times"]["post_failure_spec_refine"] = (
                meta["stage_times"].get("post_failure_spec_refine", 0.0)
                + (time.perf_counter() - started_at)
            )
            patch_allowed, patch_reason = self._validate_contract_search_patch(
                patch,
                current_spec,
            )
            attempt_record: dict[str, Any] = {
                "attempt_index": attempt_index,
                "patch_reason": patch_reason,
                "accepted": False,
            }
            if not patch_allowed:
                attempt_record["reason"] = patch_reason
                meta["effectiveness"]["attempts"].append(attempt_record)
                continue

            candidate_spec = patch.apply(current_spec)
            candidate_score = self._score_spec(problem, candidate_spec)
            meta["raw_score_outputs"].extend(
                getattr(
                    candidate_score,
                    "_raw_attempt_outputs",
                    [getattr(candidate_score, "_raw_output", "")],
                )
            )
            meta["judge_usages"].append(getattr(candidate_score, "_usage", None))
            meta["judge_usages"].extend(getattr(candidate_score, "_extra_usages", []))
            meta["stage_times"]["post_failure_spec_score"] = (
                meta["stage_times"].get("post_failure_spec_score", 0.0)
                + float(getattr(candidate_score, "_stage_time", 0.0))
            )
            attempt_record.update(
                {
                    "candidate_sas": int(candidate_score.overall),
                    "candidate_faithfulness": int(candidate_score.faithfulness),
                    "previous_sas": int(previous_score.overall),
                }
            )
            if candidate_score.faithfulness + 2 < previous_score.faithfulness:
                attempt_record["reason"] = "rejected_faithfulness_drop"
                meta["effectiveness"]["attempts"].append(attempt_record)
                continue

            candidate_code = self._generate_code_from_spec(problem, candidate_spec)
            regen_feedback = self._verify(problem, candidate_code, spec=candidate_spec)
            meta["raw_codegen_output"] = getattr(candidate_spec, "_last_codegen_output", "")
            meta["codegen_usages"].append(
                getattr(candidate_spec, "_last_codegen_usage", None)
            )
            meta["codegen_usages"].extend(
                getattr(candidate_spec, "_last_codegen_extra_usages", [])
            )
            meta["stage_times"]["post_failure_codegen"] = (
                meta["stage_times"].get("post_failure_codegen", 0.0)
                + float(getattr(candidate_spec, "_last_codegen_stage_time", 0.0))
            )
            attempt_record.update(
                {
                    "regenerated_error_type": regen_feedback.error_type,
                    "regenerated_passed": bool(regen_feedback.passed),
                    "reason": "regenerated_passed"
                    if regen_feedback.passed
                    else "regenerated_still_failing",
                    "accepted": bool(regen_feedback.passed),
                }
            )
            meta["effectiveness"]["attempts"].append(attempt_record)
            if regen_feedback.passed:
                meta["effectiveness"]["accepted"] = True
                meta["effectiveness"]["reason"] = "regenerated_passed"
                meta["accepted_spec_score"] = asdict(candidate_score)
                return candidate_spec, candidate_code, [regen_feedback], meta
            current_spec = candidate_spec

        meta["effectiveness"]["reason"] = "no_regenerated_solution_passed"
        return spec, code, [], meta

    def _repair_direct_code(
        self,
        problem: "CodeGenerationProblem",
        code: str,
        *,
        strategy: str,
    ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
        feedback_trace: list[dict[str, Any]] = []
        repair_effectiveness: list[dict[str, Any]] = []
        raw_repair_outputs: list[str] = []
        repair_usages: list[dict[str, int | str]] = []
        repair_stage_times: list[float] = []
        reflections: list[str] = []
        current_code = code
        stagnant_attempts = 0
        pending_step: dict[str, Any] | None = None

        repair_candidate_count = self._repair_candidate_count()
        cached_feedback: VerifierFeedback | None = None

        for attempt_idx in range(self.args.repair_max_iters):
            if cached_feedback is None:
                feedback = self._verify(problem, current_code)
            else:
                feedback = cached_feedback
                cached_feedback = None
            feedback_trace.append(asdict(feedback))
            if pending_step is not None:
                repair_effectiveness.append(
                    self._finalize_repair_effectiveness(
                        pending_step,
                        after_feedback=feedback,
                    )
                )
                pending_step = None
            if feedback.passed:
                return current_code, feedback_trace, {
                    "raw_repair_outputs": raw_repair_outputs,
                    "repair_usages": repair_usages,
                    "stage_times": repair_stage_times,
                    "effectiveness_steps": repair_effectiveness,
                    "reflections": reflections,
                }

            started_at = time.perf_counter()
            if strategy == "self_refine":
                prompt = build_self_refine_repair_prompt(
                    problem,
                    current_code,
                    feedback,
                    require_change=stagnant_attempts > 0,
                )
                role = "self_refine_repair"
            else:
                reflection_output, reflection_usage = self.llm.generate(
                    build_reflexion_prompt(problem, current_code, feedback, reflections),
                    role="reflexion_reflect",
                    temperature=min(0.8, self.args.repair_temperature + 0.1 * stagnant_attempts),
                    max_tokens=min(self.args.judge_max_tokens, 400),
                )
                reflection_text = self._normalize_reflection(reflection_output)
                if reflection_text:
                    reflections.append(reflection_text)
                raw_repair_outputs.append(reflection_output)
                repair_usages.append(reflection_usage)
                prompt = build_reflexion_repair_prompt(
                    problem,
                    current_code,
                    feedback,
                    reflections,
                )
                role = "reflexion_repair"

            if repair_candidate_count > 1:
                candidate_records: list[dict[str, Any]] = []
                for cand_idx in range(repair_candidate_count):
                    repair_output, usage = self.llm.generate(
                        prompt,
                        role=role,
                        temperature=min(
                            0.8,
                            self.args.repair_temperature
                            + 0.2 * stagnant_attempts
                            + 0.05 * cand_idx,
                        ),
                        max_tokens=self.args.codegen_max_tokens,
                    )
                    raw_repair_outputs.append(repair_output)
                    repair_usages.append(usage)
                    cand_code, extra_outputs, extra_usages = self._extract_valid_code(
                        repair_output
                    )
                    raw_repair_outputs.extend(extra_outputs)
                    repair_usages.extend(extra_usages)
                    if not cand_code:
                        cand_fb = self._invalid_codegen_feedback(
                            "Repair candidate could not be parsed into valid Python code."
                        )
                        cand_reason = "invalid_candidate"
                    elif cand_code == current_code:
                        cand_fb = self._invalid_codegen_feedback(
                            "Repair candidate repeated the current failing program."
                        )
                        cand_reason = "unchanged_candidate"
                    else:
                        cand_fb = self._verify(problem, cand_code)
                        cand_reason = "candidate_changed"
                    candidate_records.append(
                        {
                            "candidate_index": cand_idx + 1,
                            "code": cand_code,
                            "feedback": cand_fb,
                            "reason": cand_reason,
                        }
                    )
                    if cand_fb.passed:
                        break
                repair_stage_times.append(time.perf_counter() - started_at)
                selected = min(
                    candidate_records,
                    key=lambda item: self._candidate_feedback_rank(item["feedback"]),
                )
                next_code = str(selected["code"])
                selected_fb: VerifierFeedback = selected["feedback"]
                if not next_code or next_code == current_code:
                    repair_effectiveness.append(
                        self._build_repair_effectiveness(
                            attempt_index=attempt_idx + 1,
                            strategy=role,
                            before_code=current_code,
                            after_code=next_code,
                            before_feedback=feedback,
                            effect="no_effect",
                            reason=str(selected["reason"]),
                        )
                    )
                    stagnant_attempts += 1
                    continue
                step = self._build_repair_effectiveness(
                    attempt_index=attempt_idx + 1,
                    strategy=role,
                    before_code=current_code,
                    after_code=next_code,
                    before_feedback=feedback,
                    effect="pending",
                    reason="candidate_changed",
                )
                step["candidate_count"] = len(candidate_records)
                step["selected_candidate_index"] = int(selected["candidate_index"])
                repair_effectiveness.append(
                    self._finalize_repair_effectiveness(step, after_feedback=selected_fb)
                )
                current_code = next_code
                if selected_fb.passed:
                    feedback_trace.append(asdict(selected_fb))
                    return current_code, feedback_trace, {
                        "raw_repair_outputs": raw_repair_outputs,
                        "repair_usages": repair_usages,
                        "stage_times": repair_stage_times,
                        "effectiveness_steps": repair_effectiveness,
                        "reflections": reflections,
                    }
                cached_feedback = selected_fb
                stagnant_attempts = 0
                continue

            repair_output, usage = self.llm.generate(
                prompt,
                role=role,
                temperature=min(0.8, self.args.repair_temperature + 0.2 * stagnant_attempts),
                max_tokens=self.args.codegen_max_tokens,
            )
            raw_repair_outputs.append(repair_output)
            repair_usages.append(usage)
            repair_stage_times.append(time.perf_counter() - started_at)
            next_code, extra_outputs, extra_usages = self._extract_valid_code(repair_output)
            raw_repair_outputs.extend(extra_outputs)
            repair_usages.extend(extra_usages)
            if not next_code:
                repair_effectiveness.append(
                    self._build_repair_effectiveness(
                        attempt_index=attempt_idx + 1,
                        strategy=role,
                        before_code=current_code,
                        after_code="",
                        before_feedback=feedback,
                        effect="no_effect",
                        reason="invalid_candidate",
                    )
                )
                stagnant_attempts += 1
                continue
            if next_code == current_code:
                repair_effectiveness.append(
                    self._build_repair_effectiveness(
                        attempt_index=attempt_idx + 1,
                        strategy=role,
                        before_code=current_code,
                        after_code=next_code,
                        before_feedback=feedback,
                        effect="no_effect",
                        reason="unchanged_candidate",
                    )
                )
                stagnant_attempts += 1
                continue

            pending_step = self._build_repair_effectiveness(
                attempt_index=attempt_idx + 1,
                strategy=role,
                before_code=current_code,
                after_code=next_code,
                before_feedback=feedback,
                effect="pending",
                reason="candidate_changed",
            )
            current_code = next_code
            stagnant_attempts = 0

        final_feedback = cached_feedback or self._verify(problem, current_code)
        feedback_trace.append(asdict(final_feedback))
        if pending_step is not None:
            repair_effectiveness.append(
                self._finalize_repair_effectiveness(
                    pending_step,
                    after_feedback=final_feedback,
                )
            )
        return current_code, feedback_trace, {
            "raw_repair_outputs": raw_repair_outputs,
            "repair_usages": repair_usages,
            "stage_times": repair_stage_times,
            "effectiveness_steps": repair_effectiveness,
            "reflections": reflections,
        }

    def _repair_code(
        self, problem: "CodeGenerationProblem", spec: StructuredSpec, code: str
    ) -> tuple[str, list[dict[str, Any]]]:
        feedback_trace: list[dict[str, Any]] = []
        repair_effectiveness: list[dict[str, Any]] = []
        current_code = code
        stagnant_attempts = 0
        last_failure_signature = ""
        repeated_failure_count = 0
        cached_feedback: VerifierFeedback | None = None
        for attempt_idx in range(self.args.repair_max_iters):
            if cached_feedback is None:
                feedback = self._verify(problem, current_code, spec=spec)
            else:
                feedback = cached_feedback
                cached_feedback = None
            feedback_trace.append(asdict(feedback))
            if feedback.passed:
                spec._repair_effectiveness = repair_effectiveness
                return current_code, feedback_trace
            current_signature = self._verifier_signature(feedback)
            if current_signature == last_failure_signature:
                repeated_failure_count += 1
            else:
                repeated_failure_count = 0
                last_failure_signature = current_signature
            counterexample = self._build_counterexample_summary(feedback)
            use_rewrite_fallback = (
                not getattr(self.args, "disable_rewrite_repair", False)
                and feedback.error_type == "wrong_answer"
                and (
                    (repeated_failure_count >= 1 and attempt_idx >= 1)
                    or stagnant_attempts > 1
                    or attempt_idx >= 2
                )
            )
            use_counterexample_fallback = (
                not getattr(self.args, "disable_counterexample_repair", False)
                and
                feedback.error_type == "wrong_answer"
                and not use_rewrite_fallback
                and (
                    stagnant_attempts > 0
                    or attempt_idx > 0
                    or bool(feedback.property_feedbacks)
                )
            )
            prompt = build_repair_prompt(
                problem,
                spec,
                current_code,
                feedback,
                require_change=stagnant_attempts > 0 or repeated_failure_count > 0,
            )
            role = "repair"
            if use_rewrite_fallback:
                prompt = build_rewrite_from_counterexample_prompt(
                    problem,
                    spec,
                    feedback,
                    counterexample,
                )
                role = "repair_rewrite"
            elif use_counterexample_fallback:
                prompt = build_counterexample_repair_prompt(
                    problem,
                    spec,
                    current_code,
                    feedback,
                    counterexample,
                )
                role = "repair_counterexample"

            self._ensure_repair_buffers(spec)
            candidate_records: list[dict[str, Any]] = []
            started_at = time.perf_counter()
            repair_candidate_count = self._repair_candidate_count_for_feedback(
                feedback,
                stagnant_attempts=stagnant_attempts,
                repeated_failure_count=repeated_failure_count,
            )
            for candidate_index in range(repair_candidate_count):
                repair_output, usage = self.llm.generate(
                    prompt,
                    role=role,
                    temperature=min(
                        0.8,
                        self.args.repair_temperature
                        + 0.2 * stagnant_attempts
                        + 0.05 * candidate_index,
                    ),
                    max_tokens=self.args.codegen_max_tokens,
                )
                spec._repair_outputs.append(repair_output)
                spec._repair_usages.append(usage)
                next_code, extra_outputs, extra_usages = self._extract_valid_code(
                    repair_output
                )
                spec._repair_outputs.extend(extra_outputs)
                spec._repair_usages.extend(extra_usages)
                if not next_code:
                    candidate_feedback = self._invalid_codegen_feedback(
                        "Repair candidate could not be parsed into valid Python code."
                    )
                    candidate_reason = "invalid_candidate"
                elif next_code == current_code:
                    candidate_feedback = self._invalid_codegen_feedback(
                        "Repair candidate repeated the current failing program."
                    )
                    candidate_reason = "unchanged_candidate"
                else:
                    candidate_feedback = self._verify(problem, next_code, spec=spec)
                    candidate_reason = "candidate_changed"
                candidate_records.append(
                    {
                        "candidate_index": candidate_index + 1,
                        "raw_output": repair_output,
                        "code": next_code,
                        "feedback": candidate_feedback,
                        "reason": candidate_reason,
                    }
                )
                if candidate_feedback.passed:
                    break
            spec._repair_stage_times.append(time.perf_counter() - started_at)

            selected_record = min(
                candidate_records,
                key=lambda record: self._candidate_feedback_rank(record["feedback"]),
            )
            next_code = str(selected_record["code"])
            selected_feedback = selected_record["feedback"]
            selected_reason = str(selected_record["reason"])

            if not next_code:
                repair_effectiveness.append(
                    self._build_repair_effectiveness(
                        attempt_index=attempt_idx + 1,
                        strategy=role,
                        before_code=current_code,
                        after_code="",
                        before_feedback=feedback,
                        effect="no_effect",
                        reason="invalid_candidate",
                    )
                )
                stagnant_attempts += 1
                continue
            if next_code == current_code:
                repair_effectiveness.append(
                    self._build_repair_effectiveness(
                        attempt_index=attempt_idx + 1,
                        strategy=role,
                        before_code=current_code,
                        after_code=next_code,
                        before_feedback=feedback,
                        effect="no_effect",
                        reason="unchanged_candidate",
                    )
                )
                stagnant_attempts += 1
                continue

            step = self._build_repair_effectiveness(
                attempt_index=attempt_idx + 1,
                strategy=role,
                before_code=current_code,
                after_code=next_code,
                before_feedback=feedback,
                effect="pending",
                reason="awaiting_verifier",
            )
            step["candidate_count"] = len(candidate_records)
            step["candidate_budget"] = repair_candidate_count
            step["repeated_failure_count"] = repeated_failure_count
            step["selected_candidate_index"] = int(selected_record["candidate_index"])
            step["selected_error_type"] = str(selected_feedback.error_type)
            step["candidate_feedbacks"] = [
                {
                    "candidate_index": int(record["candidate_index"]),
                    "error_type": record["feedback"].error_type,
                    "passed": bool(record["feedback"].passed),
                    "reason": str(record["reason"]),
                    "selection_summary": self._candidate_feedback_summary(
                        record["feedback"]
                    ),
                }
                for record in candidate_records
            ]
            repair_effectiveness.append(
                self._finalize_repair_effectiveness(
                    step,
                    after_feedback=selected_feedback,
                )
            )
            current_code = next_code
            if selected_feedback.passed:
                feedback_trace.append(asdict(selected_feedback))
                spec._repair_effectiveness = repair_effectiveness
                return current_code, feedback_trace
            cached_feedback = selected_feedback
            selected_signature = self._verifier_signature(selected_feedback)
            if selected_reason != "candidate_changed":
                stagnant_attempts += 1
            elif (
                selected_signature == current_signature
                or self._matching_line_count(selected_feedback) <= self._matching_line_count(feedback)
            ):
                stagnant_attempts += 1
            else:
                stagnant_attempts = 0

        final_feedback = cached_feedback or self._verify(problem, current_code, spec=spec)
        feedback_trace.append(asdict(final_feedback))
        spec._repair_effectiveness = repair_effectiveness
        return current_code, feedback_trace

    def _repair_code_reopenable(
        self,
        problem: "CodeGenerationProblem",
        seed_spec: StructuredSpec,
        code: str,
    ) -> tuple[StructuredSpec, str, list[dict[str, Any]], dict[str, Any]]:
        """Budget-matched reopenable-contract IRL starting from the same (s*, C^(0))."""
        feedback_trace: list[dict[str, Any]] = []
        repair_effectiveness: list[dict[str, Any]] = []
        spec_usages: list[dict[str, int | str]] = []
        current_spec = seed_spec
        current_code = code
        stagnant_attempts = 0
        reopen_attempts = 0
        reopen_accepted = 0
        drifted_fields: set[str] = set()
        cached_feedback: VerifierFeedback | None = None
        round_budget = max(2, self._repair_candidate_count())
        self._ensure_repair_buffers(seed_spec)

        for attempt_idx in range(self.args.repair_max_iters):
            feedback = (
                self._verify(problem, current_code, spec=current_spec)
                if cached_feedback is None
                else cached_feedback
            )
            cached_feedback = None
            feedback_trace.append(asdict(feedback))
            if feedback.passed:
                seed_spec._repair_effectiveness = repair_effectiveness
                return current_spec, current_code, feedback_trace, {
                    "spec_usages": spec_usages,
                    "summary": {
                        "round_call_budget": round_budget,
                        "reopen_attempts": reopen_attempts,
                        "reopen_accepted": reopen_accepted,
                        "drifted_fields": sorted(drifted_fields),
                    },
                }

            started_at = time.perf_counter()
            # Spend 1 call of the round budget reopening the contract from verifier failure
            reopen_attempts += 1
            patch_raw, patch_usage = self.llm.generate(
                build_post_failure_spec_refine_prompt(problem, current_spec, feedback),
                role="reopenable_spec_patch",
                temperature=self.args.spec_temperature,
                max_tokens=self.args.spec_max_tokens,
            )
            spec_usages.append(patch_usage)
            patch = SpecPatch.from_llm_output(patch_raw)
            patch_ok, _ = self._validate_contract_search_patch(patch, current_spec)
            if patch_ok:
                next_spec = patch.apply(current_spec)
                for fname in patch.touched_fields():
                    if getattr(current_spec, fname) != getattr(next_spec, fname):
                        drifted_fields.add(fname)
                current_spec = next_spec
                reopen_accepted += 1

            # Spend remaining (round_budget - 1) calls repairing code under mutated contract
            code_budget = max(1, round_budget - 1)
            prompt = build_repair_prompt(
                problem,
                current_spec,
                current_code,
                feedback,
                require_change=stagnant_attempts > 0,
            )
            candidate_records: list[dict[str, Any]] = []
            for cand_idx in range(code_budget):
                repair_output, usage = self.llm.generate(
                    prompt,
                    role="reopenable_repair",
                    temperature=min(
                        0.8,
                        self.args.repair_temperature
                        + 0.2 * stagnant_attempts
                        + 0.05 * cand_idx,
                    ),
                    max_tokens=self.args.codegen_max_tokens,
                )
                seed_spec._repair_outputs.append(repair_output)
                seed_spec._repair_usages.append(usage)
                cand_code, extra_outputs, extra_usages = self._extract_valid_code(
                    repair_output
                )
                seed_spec._repair_outputs.extend(extra_outputs)
                seed_spec._repair_usages.extend(extra_usages)
                if not cand_code:
                    cand_fb = self._invalid_codegen_feedback("Invalid Python repair candidate.")
                    cand_reason = "invalid_candidate"
                elif cand_code == current_code:
                    cand_fb = self._invalid_codegen_feedback("Unchanged repair candidate.")
                    cand_reason = "unchanged_candidate"
                else:
                    cand_fb = self._verify(problem, cand_code, spec=current_spec)
                    cand_reason = "candidate_changed"
                candidate_records.append(
                    {
                        "candidate_index": cand_idx + 1,
                        "code": cand_code,
                        "feedback": cand_fb,
                        "reason": cand_reason,
                    }
                )
                if cand_fb.passed:
                    break
            seed_spec._repair_stage_times.append(time.perf_counter() - started_at)

            selected = min(
                candidate_records,
                key=lambda item: self._candidate_feedback_rank(item["feedback"]),
            )
            next_code = str(selected["code"])
            selected_fb: VerifierFeedback = selected["feedback"]
            if not next_code or next_code == current_code:
                repair_effectiveness.append(
                    self._build_repair_effectiveness(
                        attempt_index=attempt_idx + 1,
                        strategy="reopenable_repair",
                        before_code=current_code,
                        after_code=next_code,
                        before_feedback=feedback,
                        effect="no_effect",
                        reason=str(selected["reason"]),
                    )
                )
                stagnant_attempts += 1
                continue

            step = self._build_repair_effectiveness(
                attempt_index=attempt_idx + 1,
                strategy="reopenable_repair",
                before_code=current_code,
                after_code=next_code,
                before_feedback=feedback,
                effect="pending",
                reason="candidate_changed",
            )
            step["candidate_count"] = len(candidate_records)
            step["reopen_patch_accepted"] = patch_ok
            repair_effectiveness.append(
                self._finalize_repair_effectiveness(step, after_feedback=selected_fb)
            )
            current_code = next_code
            if selected_fb.passed:
                feedback_trace.append(asdict(selected_fb))
                seed_spec._repair_effectiveness = repair_effectiveness
                return current_spec, current_code, feedback_trace, {
                    "spec_usages": spec_usages,
                    "summary": {
                        "round_call_budget": round_budget,
                        "reopen_attempts": reopen_attempts,
                        "reopen_accepted": reopen_accepted,
                        "drifted_fields": sorted(drifted_fields),
                    },
                }
            cached_feedback = selected_fb
            stagnant_attempts = 0

        final_fb = cached_feedback or self._verify(problem, current_code, spec=current_spec)
        feedback_trace.append(asdict(final_fb))
        seed_spec._repair_effectiveness = repair_effectiveness
        return current_spec, current_code, feedback_trace, {
            "spec_usages": spec_usages,
            "summary": {
                "round_call_budget": round_budget,
                "reopen_attempts": reopen_attempts,
                "reopen_accepted": reopen_accepted,
                "drifted_fields": sorted(drifted_fields),
            },
        }

    @staticmethod
    def _build_counterexample_summary(feedback: VerifierFeedback) -> str:
        input_text = (feedback.input or "").strip()
        output_text = (feedback.output or "").strip()
        expected_text = (feedback.expected or "").strip()
        message = (feedback.message or "").strip()

        lines = []
        if input_text:
            lines.append("Input:")
            lines.append(input_text)
        if output_text:
            lines.append("Current output:")
            lines.append(output_text)
        if expected_text:
            lines.append("Expected output:")
            lines.append(expected_text)
        property_hints = DualLoopPipeline._property_repair_hints(feedback.property_feedbacks)
        if property_hints:
            lines.append("Property feedback:")
            lines.append(property_hints)
        if message:
            lines.append(f"Mismatch: {message}")
        return "\n".join(lines).strip()

    @staticmethod
    def _property_repair_hints(property_feedbacks: list[dict[str, Any]]) -> str:
        if not property_feedbacks:
            return ""
        hint_by_type = {
            "numeric_output": "Ensure every required output token is numeric and follows the exact output protocol.",
            "sorted_order": "Check comparator direction, final ordering, and whether the task asks for ascending or descending order.",
            "same_multiset": "Preserve all required elements exactly once unless the task explicitly allows deletion or duplication.",
            "same_length": "Match the required number of output items or lines.",
            "non_negative_output": "Check count, minimum, and sentinel logic so invalid negative values do not leak into the answer.",
            "modulo_output": "Apply the required modulus at every arithmetic update that can overflow the expected value.",
            "boolean_output": "Normalize boolean output to the required representation.",
            "yes_no_output": "Normalize yes/no output to the required spelling and case.",
        }
        lines: list[str] = []
        for item in property_feedbacks[:4]:
            if item.get("passed") is True:
                continue
            property_type = str(item.get("property_type", "unknown"))
            message = str(item.get("message", "")).strip()
            hint = hint_by_type.get(property_type, "Fix the violated semantic property before optimizing style.")
            if message:
                lines.append(f"- {property_type}: {message} Hint: {hint}")
            else:
                lines.append(f"- {property_type}: {hint}")
        return "\n".join(lines)

    def _parse_spec_output(
        self, output: str, *, fallback_task: str
    ) -> tuple[StructuredSpec, list[str], list[dict[str, int | str]]]:
        raw_attempt_outputs = [output]
        extra_usages: list[dict[str, int | str]] = []
        spec = StructuredSpec.from_llm_output(output, fallback_task=fallback_task)
        if spec.parse_ok:
            return spec, raw_attempt_outputs, extra_usages

        repair_output, repair_usage = self.llm.generate(
            build_spec_json_repair_prompt(output),
            role="spec_json_repair",
            temperature=0.0,
            max_tokens=self.args.spec_max_tokens,
        )
        raw_attempt_outputs.append(repair_output)
        extra_usages.append(repair_usage)
        repaired_spec = StructuredSpec.from_llm_output(
            repair_output,
            fallback_task=fallback_task,
        )
        if repaired_spec.parse_ok:
            return repaired_spec, raw_attempt_outputs, extra_usages
        return spec, raw_attempt_outputs, extra_usages

    def _parse_spec_patch_output(
        self, output: str
    ) -> tuple[SpecPatch, list[str], list[dict[str, int | str]]]:
        raw_attempt_outputs = [output]
        extra_usages: list[dict[str, int | str]] = []
        patch = SpecPatch.from_llm_output(output)
        if patch.parse_ok:
            return patch, raw_attempt_outputs, extra_usages

        repair_output, repair_usage = self.llm.generate(
            build_spec_patch_json_repair_prompt(output),
            role="spec_patch_json_repair",
            temperature=0.0,
            max_tokens=self.args.spec_max_tokens,
        )
        raw_attempt_outputs.append(repair_output)
        extra_usages.append(repair_usage)
        repaired_patch = SpecPatch.from_llm_output(repair_output)
        if repaired_patch.parse_ok:
            return repaired_patch, raw_attempt_outputs, extra_usages
        return patch, raw_attempt_outputs, extra_usages

    def _extract_valid_code(
        self, output: str
    ) -> tuple[str, list[str], list[dict[str, int | str]]]:
        candidate = self.llm.extract_code(output)
        if self._looks_like_python(candidate):
            return candidate, [], []

        repair_output, repair_usage = self.llm.generate(
            build_code_block_repair_prompt(output),
            role="code_block_repair",
            temperature=0.0,
            max_tokens=self.args.codegen_max_tokens,
        )
        repaired_candidate = self.llm.extract_code(repair_output)
        if self._looks_like_python(repaired_candidate):
            return repaired_candidate, [repair_output], [repair_usage]
        return "", [repair_output], [repair_usage]

    @staticmethod
    def _spec_core_payload(spec: StructuredSpec) -> dict[str, Any]:
        payload = asdict(spec)
        payload.pop("parse_ok", None)
        payload.pop("parse_source", None)
        return payload

    @staticmethod
    def _material_spec_fields() -> tuple[str, ...]:
        return (
            "inputs",
            "outputs",
            "constraints",
            "complexity_bounds",
            "rules",
            "edge_cases",
            "checkable_properties",
            "must_not_assume",
            "corner_triggers",
            "tie_break",
        )

    def _semantic_item_count(self, spec: StructuredSpec) -> int:
        return sum(
            len(getattr(spec, field_name, []) or [])
            for field_name in self._material_spec_fields()
        )

    def _build_spec_draft_effectiveness(self, spec: StructuredSpec) -> dict[str, Any]:
        payload = self._spec_core_payload(spec)
        nonempty_fields = sum(bool(value) for value in payload.values())
        return {
            "stage": "spec_draft",
            "parse_ok": spec.parse_ok,
            "nonempty_field_count": nonempty_fields,
            "semantic_item_count": self._semantic_item_count(spec),
            "effect": "produced_parseable_spec" if spec.parse_ok else "no_effect",
        }

    @staticmethod
    def _build_spec_score_effectiveness(
        score: SpecScore,
        previous_score: SpecScore | None = None,
    ) -> dict[str, Any]:
        delta_overall = None
        effect = "signal_available" if score.parse_ok else "no_effect"
        if previous_score is not None:
            delta_overall = score.overall - previous_score.overall
            if delta_overall > 0:
                effect = "improved"
            elif delta_overall < 0:
                effect = "regressed"
            else:
                effect = "no_change"
        return {
            "parse_ok": score.parse_ok,
            "overall": score.overall,
            "judge_confidence": score.judge_confidence,
            "issue_count": (
                len(score.missing_constraints)
                + len(score.unsupported_constraints)
                + len(score.ambiguities)
                + len(score.blocking_issues)
            ),
            "delta_overall": delta_overall,
            "effect": effect,
        }

    def _build_spec_refine_effectiveness(
        self,
        *,
        previous_spec: StructuredSpec,
        candidate_spec: StructuredSpec,
        score_before: SpecScore,
        candidate_score: SpecScore | None,
        attempt_index: int,
        effect: str,
        reason: str,
        accepted: bool,
        patch_source: str = "none",
    ) -> dict[str, Any]:
        artifact_changed = self._spec_core_payload(previous_spec) != self._spec_core_payload(candidate_spec)
        return {
            "stage": "spec_refine",
            "attempt_index": attempt_index,
            "score_before": score_before.overall,
            "score_after": candidate_score.overall if candidate_score is not None else None,
            "judge_confidence_before": score_before.judge_confidence,
            "judge_confidence_after": candidate_score.judge_confidence if candidate_score is not None else None,
            "semantic_item_count_before": self._semantic_item_count(previous_spec),
            "semantic_item_count_after": self._semantic_item_count(candidate_spec),
            "parse_ok": candidate_spec.parse_ok,
            "artifact_changed": artifact_changed,
            "accepted": accepted,
            "patch_source": patch_source,
            "effect": effect,
            "reason": reason,
        }

    def _build_codegen_effectiveness(
        self,
        *,
        raw_output: str,
        code: str,
        strategy: str,
        candidate_count: int = 1,
        selected_candidate_index: int = 1,
        selected_error_type: str = "",
    ) -> dict[str, Any]:
        code_valid = self._looks_like_python(code)
        return {
            "stage": "codegen",
            "strategy": strategy,
            "candidate_count": candidate_count,
            "selected_candidate_index": selected_candidate_index,
            "selected_error_type": selected_error_type,
            "code_valid": code_valid,
            "code_changed_from_raw": raw_output.strip() != code.strip(),
            "code_hash": self._hash_text(code),
            "effect": "produced_candidate" if code_valid else "no_effect",
        }

    def _build_repair_effectiveness(
        self,
        *,
        attempt_index: int,
        strategy: str,
        before_code: str,
        after_code: str,
        before_feedback: VerifierFeedback,
        effect: str,
        reason: str,
    ) -> dict[str, Any]:
        return {
            "stage": "repair",
            "attempt_index": attempt_index,
            "strategy": strategy,
            "code_changed": before_code != after_code,
            "before_code_hash": self._hash_text(before_code),
            "after_code_hash": self._hash_text(after_code) if after_code else "",
            "verifier_signature_before": self._verifier_signature(before_feedback),
            "matching_lines_before": self._matching_line_count(before_feedback),
            "effect": effect,
            "reason": reason,
        }

    def _finalize_repair_effectiveness(
        self,
        step: dict[str, Any],
        *,
        after_feedback: VerifierFeedback,
    ) -> dict[str, Any]:
        matching_lines_after = self._matching_line_count(after_feedback)
        before_matching_lines = int(step.get("matching_lines_before", 0))
        before_signature = str(step.get("verifier_signature_before", ""))
        after_signature = self._verifier_signature(after_feedback)
        if after_feedback.passed:
            effect = "solved"
            reason = "passed_verifier"
        elif matching_lines_after > before_matching_lines:
            effect = "improved"
            reason = "more_expected_lines_matched"
        elif after_signature != before_signature:
            effect = "changed_but_not_improved"
            reason = "verifier_signature_changed"
        else:
            effect = "changed_but_not_improved"
            reason = "code_changed_without_verifier_gain"
        finalized = dict(step)
        finalized["verifier_signature_after"] = after_signature
        finalized["matching_lines_after"] = matching_lines_after
        finalized["effect"] = effect
        finalized["reason"] = reason
        return finalized

    @staticmethod
    def _verifier_signature(feedback: VerifierFeedback) -> str:
        if feedback.passed:
            return "accepted"
        message = " ".join((feedback.message or "").split())
        return f"{feedback.error_type}:{message}"

    @staticmethod
    def _matching_line_count(feedback: VerifierFeedback) -> int:
        output_lines = (feedback.output or "").splitlines()
        expected_lines = (feedback.expected or "").splitlines()
        return sum(
            1 for output_line, expected_line in zip(output_lines, expected_lines) if output_line == expected_line
        )

    def _enrich_verifier_metadata(
        self, results: list[Any] | tuple[Any, ...] | None, metadata: dict[str, Any] | None
    ) -> dict[str, Any]:
        if isinstance(metadata, dict):
            enriched = dict(metadata)
        else:
            enriched = {"raw_metadata_repr": repr(metadata)}
        result_items = list(results or [])
        total_test_count = len(result_items)
        passed_test_count = sum(1 for item in result_items if item is True)
        first_failed_test_index = next(
            (index for index, item in enumerate(result_items) if item is not True),
            -1,
        )
        output = str(enriched.get("output", ""))
        expected = str(enriched.get("expected", ""))
        error_message = str(enriched.get("error_message", enriched.get("error", "")))
        enriched.update(
            {
                "total_test_count": total_test_count,
                "passed_test_count": passed_test_count,
                "passed_test_ratio": (
                    passed_test_count / total_test_count if total_test_count else 0.0
                ),
                "first_failed_test_index": first_failed_test_index,
                "output_empty": not bool(output.strip()),
                "output_token_count_delta": self._token_count_delta(output, expected),
            }
        )
        if error_message:
            enriched["runtime_error_kind"] = self._runtime_error_kind(error_message)
        return enriched

    @staticmethod
    def _hash_text(text: str) -> str:
        if not text:
            return ""
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]

    @staticmethod
    def _normalize_reflection(text: str) -> str:
        lines = [line.strip(" -*\t") for line in text.splitlines() if line.strip()]
        return " ".join(lines[:3]).strip()

    @staticmethod
    def _looks_like_python(code: str) -> bool:
        stripped = code.strip()
        if not stripped:
            return False

        signal_tokens = (
            "def ",
            "class ",
            "import ",
            "from ",
            "for ",
            "while ",
            "if ",
            "elif ",
            "else:",
            "try:",
            "except ",
            "with ",
            "return ",
            "print(",
            "input(",
            "sys.stdin",
            "lambda ",
            "=",
        )
        bullet_prefixes = ("- ", "* ", "1. ", "2. ", "3. ")
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        if not lines:
            return False
        if sum(1 for line in lines[:5] if line.startswith(bullet_prefixes)) >= 2:
            return False
        return any(token in stripped for token in signal_tokens)

    @staticmethod
    def _evaluation_sample_test_count(sample: dict[str, Any]) -> int:
        try:
            payload = json.loads(str(sample.get("input_output", "{}")))
        except (TypeError, ValueError, json.JSONDecodeError):
            return 0
        inputs = payload.get("inputs", [])
        return len(inputs) if isinstance(inputs, list) else 0

    def _feedback_evaluation_sample(
        self, problem: "CodeGenerationProblem"
    ) -> dict[str, Any]:
        scope = str(getattr(self.args, "feedback_test_scope", "public") or "public")
        if scope == "all":
            return problem.get_evaluation_sample()
        return problem.get_feedback_evaluation_sample()

    def _final_evaluation_sample(
        self, problem: "CodeGenerationProblem"
    ) -> dict[str, Any]:
        scope = str(getattr(self.args, "final_test_scope", "private") or "private")
        if scope == "all":
            return problem.get_evaluation_sample()
        return problem.get_final_evaluation_sample()

    def _verify(
        self, problem: "CodeGenerationProblem", code: str, spec: StructuredSpec | None = None
    ) -> VerifierFeedback:
        from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness

        evaluation_sample = self._feedback_evaluation_sample(problem)
        if self._evaluation_sample_test_count(evaluation_sample) == 0:
            return VerifierFeedback(
                passed=False,
                error_type="feedback_unavailable",
                field="Non-checkable Notes",
                message="No public feedback tests are available for iterative verification.",
                repair_hint=(
                    "Revise using only the problem statement and accepted contract; "
                    "held-out final tests remain inaccessible."
                ),
            )

        try:
            with self._verifier_semaphore:
                results, metadata = check_correctness(
                    evaluation_sample,
                    code,
                    timeout=self.args.timeout,
                    debug=False,
                )
        except Exception as exc:
            results = [-5]
            metadata = {
                "error_code": -5,
                "error_message": "Verifier subprocess failed",
                "error": repr(exc),
            }
        metadata = self._enrich_verifier_metadata(results, metadata)
        passed = bool(results) and all(result is True for result in results)
        property_disabled = bool(getattr(self.args, "disable_property_feedback", False))
        if passed:
            if spec is not None and not property_disabled:
                probes = list(getattr(spec, "_contract_probes", None) or [])
                if probes:
                    clauses = compile_property_clauses(spec)
                    exec_assertions = list(getattr(spec, "_executable_assertions", None) or [])
                    probe_fbs = evaluate_candidate_on_probes(
                        problem,
                        code,
                        probes,
                        clauses=clauses,
                        executable_assertions=exec_assertions,
                        timeout=max(1, min(int(self.args.timeout or 6), 4)),
                    )
                    if probe_fbs:
                        metadata["probe_property_feedbacks"] = [
                            item.to_dict() for item in probe_fbs
                        ]
            return VerifierFeedback(
                passed=True,
                error_type="accepted",
                field="checkable_subset",
                message="Program passed the execution-based verifier.",
                raw_metadata=metadata,
            )

        error_code = metadata.get("error_code", -5)
        field = "Rules"
        error_type = "unknown_failure"
        repair_hint = "Revise the program to satisfy the structured spec and fix the failing behavior."
        if error_code == -2:
            error_type = "wrong_answer"
            field = "Rules"
            repair_hint = "Fix the core logic that computes the answer."
        elif error_code == -3:
            error_type = "time_limit_exceeded"
            field = "Algorithmic Notes"
            repair_hint = "Improve the algorithmic efficiency and avoid repeated expensive work."
        elif error_code == -4:
            error_type = "runtime_error"
            field = "Inputs"
            repair_hint = "Handle edge cases and input assumptions safely."
        elif error_code == -5:
            error_type = "verifier_error"
            field = "Non-checkable Notes"
            repair_hint = "Produce a valid Python program that can be executed by the evaluator."

        violated_spec_items = []
        if field == "Rules":
            violated_spec_items.append("Rules: output must satisfy the problem semantics")
        elif field == "Inputs":
            violated_spec_items.append("Inputs: program must handle the evaluator input correctly")
        elif field == "Algorithmic Notes":
            violated_spec_items.append("Checkable Properties: solution must run within the time limit")

        property_feedbacks: list[dict[str, Any]] = []
        if spec is not None and error_type == "wrong_answer" and not property_disabled:
            clauses = compile_property_clauses(spec)
            property_feedbacks = [
                feedback_item.to_dict()
                for feedback_item in evaluate_property_clauses(
                    clauses,
                    actual_output=str(metadata.get("output", "")),
                    expected_output=str(metadata.get("expected", "")),
                    raw_input=str(metadata.get("inputs", "")),
                )
            ]
            exec_assertions = list(getattr(spec, "_executable_assertions", None) or [])
            if exec_assertions:
                for exec_fb in evaluate_executable_assertions(
                    exec_assertions,
                    raw_input=str(metadata.get("inputs", "")),
                    actual_output=str(metadata.get("output", "")),
                ):
                    property_feedbacks.append(exec_fb.to_dict())
            for property_feedback in property_feedbacks:
                violated_spec_items.append(
                    f"Property {property_feedback.get('property_type', 'unknown')}: "
                    f"{property_feedback.get('message', '')}"
                )
            property_repair_hint = self._property_repair_hints(property_feedbacks)
            if property_repair_hint:
                repair_hint = f"{repair_hint}\n{property_repair_hint}"

        return VerifierFeedback(
            passed=False,
            error_type=error_type,
            field=field,
            message=str(metadata.get("error_message", "Execution-based verification failed.")),
            input=str(metadata.get("inputs", "")),
            output=str(metadata.get("output", "")),
            expected=str(metadata.get("expected", "")),
            violated_spec_items=violated_spec_items,
            property_feedbacks=property_feedbacks,
            repair_hint=repair_hint,
            raw_metadata=metadata,
        )

    def _load_benchmark(self) -> list["CodeGenerationProblem"]:
        from lcb_runner.benchmarks.code_generation import load_code_generation_dataset

        benchmark = load_code_generation_dataset(
            self.args.release_version,
            start_date=self.args.start_date,
            end_date=self.args.end_date,
            dataset_path=getattr(self.args, "dataset_path", None),
        )
        benchmark = sorted(benchmark, key=lambda problem: problem.question_id)
        if self.args.question_ids:
            wanted = set(self.args.question_ids.split(","))
            benchmark = [problem for problem in benchmark if problem.question_id in wanted]
        if self.args.max_problems:
            benchmark = benchmark[: self.args.max_problems]
        return benchmark

    def _build_summary(
        self,
        benchmark: list["CodeGenerationProblem"],
        traces: list[ProblemTrace],
        metrics: list[Any],
    ) -> dict[str, Any]:
        average_repairs = 0.0
        if traces:
            average_repairs = sum(trace.repair_iterations for trace in traces) / len(traces)
        average_spec_score = 0.0
        all_scores = [
            score["overall"]
            for trace in traces
            for score in trace.spec_scores
            if "overall" in score
        ]
        if all_scores:
            average_spec_score = sum(all_scores) / len(all_scores)
        return {
            "model": self.args.model,
            "local_model_path": self.args.local_model_path,
            "pipeline_mode": self.args.pipeline_mode,
            "run_tag": getattr(self.args, "run_tag", None),
            "release_version": self.args.release_version,
            "num_problems": len(benchmark),
            "verifier_protocol": (
                "heldout_final"
                if str(getattr(self.args, "feedback_test_scope", "public") or "public")
                == "public"
                and str(getattr(self.args, "final_test_scope", "private") or "private")
                == "private"
                else "legacy_all_tests"
            ),
            "feedback_test_scope": str(
                getattr(self.args, "feedback_test_scope", "public") or "public"
            ),
            "final_test_scope": str(
                getattr(self.args, "final_test_scope", "private") or "private"
            ),
            "final_verifier_used_during_generation": bool(
                str(getattr(self.args, "feedback_test_scope", "public") or "public")
                == "all"
                or str(getattr(self.args, "final_test_scope", "private") or "private")
                == "all"
            ),
            "pass_at_1": metrics[0]["pass@1"],
            "complete_suite_pass_at_1": (
                sum(
                    1
                    for trace in traces
                    if bool(
                        (trace.effectiveness.get("final_evaluation") or {}).get(
                            "feedback_passed", trace.passed
                        )
                    )
                    and bool(trace.passed)
                )
                / len(traces)
                if traces
                else 0.0
            ),
            "public_feedback_pass_at_1": (
                sum(
                    1
                    for trace in traces
                    if bool(
                        (trace.effectiveness.get("final_evaluation") or {}).get(
                            "feedback_passed", trace.passed
                        )
                    )
                )
                / len(traces)
                if traces
                else 0.0
            ),
            "average_repairs": average_repairs,
            "average_spec_score": average_spec_score,
            "average_initial_sas": self._average_numeric_field(
                traces, "initial_spec_score", "overall"
            ),
            "average_final_sas": self._average_numeric_field(
                traces, "final_spec_score", "overall"
            ),
            "average_delta_sas": self._average_delta_sas(traces),
            "average_initial_coverage": self._average_numeric_field(
                traces, "initial_spec_score", "coverage"
            ),
            "average_final_coverage": self._average_numeric_field(
                traces, "final_spec_score", "coverage"
            ),
            "average_initial_faithfulness": self._average_numeric_field(
                traces, "initial_spec_score", "faithfulness"
            ),
            "average_final_faithfulness": self._average_numeric_field(
                traces, "final_spec_score", "faithfulness"
            ),
            "average_initial_precision": self._average_numeric_field(
                traces, "initial_spec_score", "precision"
            ),
            "average_final_precision": self._average_numeric_field(
                traces, "final_spec_score", "precision"
            ),
            "average_llm_calls": self._average_attr(traces, "llm_calls"),
            "average_spec_calls": self._average_attr(traces, "spec_calls"),
            "average_judge_calls": self._average_attr(traces, "judge_calls"),
            "average_codegen_calls": self._average_attr(traces, "codegen_calls"),
            "average_repair_calls": self._average_attr(traces, "repair_calls"),
            "average_loop_b_iterations": self._average_attr(traces, "loop_b_iterations"),
            "average_loop_a_iterations": self._average_attr(traces, "loop_a_iterations"),
            "average_prompt_chars": self._average_token_usage(traces, "prompt_chars"),
            "average_completion_chars": self._average_token_usage(traces, "completion_chars"),
            "average_prompt_tokens": self._average_token_usage(traces, "prompt_tokens"),
            "average_completion_tokens": self._average_token_usage(traces, "completion_tokens"),
            "average_total_tokens": self._average_token_usage(traces, "total_tokens"),
            "average_elapsed_seconds": self._average_attr(traces, "elapsed_seconds"),
            "transition_path_counts": dict(
                Counter(trace.transition_path for trace in traces)
            ),
            "failure_attribution_counts": dict(
                Counter(trace.failure_attribution for trace in traces)
            ),
            "failure_sub_attribution_counts": dict(
                Counter(
                    trace.failure_sub_attribution
                    for trace in traces
                    if trace.failure_sub_attribution
                )
            ),
            "failure_reason_counts": dict(
                Counter(
                    reason
                    for trace in traces
                    for reason in trace.failure_reason_tags
                )
            ),
            "failure_attribution_evidence_counts": dict(
                Counter(
                    evidence
                    for trace in traces
                    for evidence in trace.failure_attribution_evidence
                )
            ),
            "average_failure_attribution_confidence": self._average_attr(
                traces,
                "failure_attribution_confidence",
            ),
            "verifier_error_counts": self._aggregate_verifier_error_counts(traces),
            "repair_effect_counts": dict(
                Counter(
                    step.get("effect", "unknown")
                    for trace in traces
                    for step in trace.effectiveness.get("repair_steps", [])
                )
            ),
            "spec_refine_effect_counts": dict(
                Counter(
                    step.get("effect", "unknown")
                    for trace in traces
                    for step in trace.effectiveness.get("spec_refine_steps", [])
                )
            ),
            "property_clause_type_counts": dict(
                Counter(
                    clause.get("property_type", "unknown")
                    for trace in traces
                    for clause in trace.property_clauses
                )
            ),
            "property_violation_counts": dict(
                Counter(
                    property_feedback.get("property_type", "unknown")
                    for trace in traces
                    for verifier_feedback in trace.verifier_feedbacks
                    for property_feedback in verifier_feedback.get("property_feedbacks", [])
                )
            ),
            "spec_issue_type_counts": dict(
                Counter(issue for trace in traces for issue in trace.spec_issue_types)
            ),
            "output_dir": self.output_dir,
            "spec_max_iters": self.args.spec_max_iters,
            "repair_max_iters": self.args.repair_max_iters,
            "spec_score_threshold": self.args.spec_score_threshold,
            "spec_min_improvement": getattr(self.args, "spec_min_improvement", 1),
            "spec_precision_floor": getattr(self.args, "spec_precision_floor", 85),
            "spec_max_rejected_refines": getattr(
                self.args, "spec_max_rejected_refines", 1
            ),
            "spec_skip_ambiguity_only": getattr(
                self.args, "spec_skip_ambiguity_only", True
            ),
            "adaptive_sal_threshold": float(
                getattr(self.args, "adaptive_sal_threshold", 0.0) or 0.0
            ),
            "attribution_mode": str(getattr(self.args, "attribution_mode", "legacy")),
            "attribution_spec_margin": int(
                getattr(self.args, "attribution_spec_margin", 5) or 5
            ),
            "codegen_num_candidates": int(getattr(self.args, "codegen_num_candidates", 1) or 1),
            "repair_num_candidates": self._repair_candidate_count(),
            "adaptive_candidate_budget": self._adaptive_candidate_budget_enabled(),
            "adaptive_codegen_max_candidates": self._adaptive_codegen_max_candidates(),
            "adaptive_repair_max_candidates": self._adaptive_repair_max_candidates(),
            "post_failure_sal_max_iters": self._post_failure_sal_max_iters(),
            "contract_search_population_size": self._contract_population_size(),
            "contract_search_rounds": self._contract_search_rounds(),
            "contract_search_top_k": self._contract_search_top_k(),
            "contract_search_codegen_top_k": self._contract_codegen_top_k(),
            "contract_search_temperature": float(
                getattr(self.args, "contract_search_temperature", 0.35) or 0.35
            ),
        }

    def _write_outputs(self, summary: dict[str, Any], traces: list[ProblemTrace]) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        serialized_traces = [asdict(trace) for trace in traces]
        mirror_dir = getattr(self.args, "cwd_output_dir", None) or os.getcwd()
        os.makedirs(mirror_dir, exist_ok=True)
        output_targets = [
            os.path.join(self.output_dir, "summary.json"),
            os.path.join(mirror_dir, "summary.json"),
        ]
        trace_targets = [
            os.path.join(self.output_dir, "traces.json"),
            os.path.join(mirror_dir, "traces.json"),
        ]
        for path in output_targets:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=True)
        for path in trace_targets:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(serialized_traces, f, indent=2, ensure_ascii=True)

    def _compute_metrics(
        self,
        benchmark: list["CodeGenerationProblem"],
        generations: list[list[str]],
    ) -> list[Any]:
        from lcb_runner.evaluation import codegen_metrics

        final_samples = [self._final_evaluation_sample(problem) for problem in benchmark]
        empty_final_samples = [
            problem.question_id
            for problem, sample in zip(benchmark, final_samples)
            if self._evaluation_sample_test_count(sample) == 0
        ]
        if empty_final_samples:
            preview = ", ".join(empty_final_samples[:5])
            raise ValueError(
                "Held-out final evaluation requires private tests for every problem; "
                f"missing for {len(empty_final_samples)} problem(s): {preview}"
            )

        return codegen_metrics(
            final_samples,
            generations,
            k_list=[1],
            num_process_evaluate=self.args.num_process_evaluate,
            timeout=self.args.timeout,
            debug=False,
        )

    def _apply_final_evaluation_to_traces(
        self,
        traces: list[ProblemTrace],
        metrics: list[Any],
    ) -> None:
        final_results = metrics[1] if len(metrics) > 1 else {}
        final_metadata = metrics[2] if len(metrics) > 2 else []
        scope = str(getattr(self.args, "final_test_scope", "private") or "private")

        for index, trace in enumerate(traces):
            per_generation = final_results.get(index, [])
            first_generation = per_generation[0] if per_generation else []
            if not isinstance(first_generation, list):
                first_generation = [first_generation]
            final_passed = bool(first_generation) and all(
                result is True for result in first_generation
            )

            metadata: dict[str, Any] = {}
            if index < len(final_metadata) and final_metadata[index]:
                raw_metadata = final_metadata[index][0]
                if isinstance(raw_metadata, str):
                    try:
                        parsed = json.loads(raw_metadata)
                    except (TypeError, ValueError, json.JSONDecodeError):
                        parsed = {}
                    if isinstance(parsed, dict):
                        metadata = parsed
                elif isinstance(raw_metadata, dict):
                    metadata = raw_metadata

            feedback_passed = bool(trace.passed)
            trace.effectiveness["final_evaluation"] = {
                "scope": scope,
                "feedback_passed": feedback_passed,
                "final_passed": final_passed,
                "error_code": metadata.get("error_code"),
                "error_message": metadata.get("error_message", ""),
            }
            trace.passed = final_passed
            self._finalize_trace(trace)

    def _finalize_trace(self, trace: ProblemTrace) -> None:
        trace.spec_issue_types = sorted(set(trace.spec_issue_types))
        trace.residual_spec_issue_types = sorted(set(trace.residual_spec_issue_types))
        self._populate_trace_counters(trace)
        trace.transition_path = self._compute_transition_path(trace)
        (
            trace.failure_attribution,
            trace.failure_reason_tags,
            trace.failure_attribution_confidence,
            trace.failure_attribution_evidence,
        ) = self._attribute_failure(trace)

    @staticmethod
    def _compute_transition_path(trace: ProblemTrace) -> str:
        sal_changed = any(
            bool(step.get("accepted") or step.get("artifact_changed"))
            for step in (trace.effectiveness.get("spec_refine_steps") or [])
        ) or (
            bool(trace.spec_initial)
            and bool(trace.spec_final)
            and trace.spec_initial != trace.spec_final
        )
        irl_changed = any(
            bool(step.get("code_changed"))
            for step in (trace.effectiveness.get("repair_steps") or [])
        ) or (
            bool(trace.code_initial)
            and bool(trace.final_code)
            and trace.code_initial != trace.final_code
        )
        if sal_changed and irl_changed:
            return "sal_and_irl_state_changed"
        if sal_changed:
            return "sal_state_changed"
        if irl_changed:
            return "irl_state_changed"
        return "no_loop_state_change"

    def _populate_trace_counters(self, trace: ProblemTrace) -> None:
        trace.spec_calls = max(trace.spec_calls, len(trace.raw_spec_outputs))
        trace.judge_calls = max(trace.judge_calls, len(trace.raw_score_outputs))
        trace.codegen_calls = max(
            trace.codegen_calls,
            1 if trace.raw_codegen_output else (1 if trace.code_initial else 0),
        )
        trace.repair_calls = max(trace.repair_calls, len(trace.raw_repair_outputs))
        trace.llm_calls = (
            trace.spec_calls
            + trace.judge_calls
            + trace.codegen_calls
            + trace.repair_calls
        )
        prompt_chars = int(trace.token_usage.get("prompt_chars", 0))
        completion_chars = int(trace.token_usage.get("completion_chars", 0))
        prompt_tokens = int(trace.token_usage.get("prompt_tokens", 0))
        completion_tokens = int(trace.token_usage.get("completion_tokens", 0))
        if prompt_tokens == 0 and prompt_chars > 0:
            prompt_tokens = max(1, (prompt_chars + 3) // 4)
        if completion_tokens == 0 and completion_chars > 0:
            completion_tokens = max(1, (completion_chars + 3) // 4)
        trace.token_usage = {
            "prompt_chars": prompt_chars,
            "completion_chars": completion_chars,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }

    def _record_usage(
        self, trace: ProblemTrace, usage: dict[str, int | str] | None, role: str
    ) -> None:
        if not usage:
            return
        if role == "spec":
            trace.spec_calls += 1
        elif role == "judge":
            trace.judge_calls += 1
        elif role == "codegen":
            trace.codegen_calls += 1
        elif role == "repair":
            trace.repair_calls += 1
        p_chars = int(usage.get("prompt_chars", 0) or 0)
        c_chars = int(usage.get("completion_chars", 0) or 0)
        p_toks = int(usage.get("prompt_tokens", 0) or 0)
        c_toks = int(usage.get("completion_tokens", 0) or 0)
        if p_toks == 0 and p_chars > 0:
            p_toks = max(1, (p_chars + 3) // 4)
        if c_toks == 0 and c_chars > 0:
            c_toks = max(1, (c_chars + 3) // 4)
        trace.token_usage["prompt_chars"] = int(trace.token_usage.get("prompt_chars", 0)) + p_chars
        trace.token_usage["completion_chars"] = int(
            trace.token_usage.get("completion_chars", 0)
        ) + c_chars
        trace.token_usage["prompt_tokens"] = int(trace.token_usage.get("prompt_tokens", 0)) + p_toks
        trace.token_usage["completion_tokens"] = int(
            trace.token_usage.get("completion_tokens", 0)
        ) + c_toks
        trace.token_usage["total_tokens"] = (
            int(trace.token_usage.get("prompt_tokens", 0))
            + int(trace.token_usage.get("completion_tokens", 0))
        )

    def _record_stage_time(self, trace: ProblemTrace, stage: str, duration: float) -> None:
        if duration <= 0:
            return
        trace.stage_times[stage] = trace.stage_times.get(stage, 0.0) + float(duration)

    def _attribute_failure(self, trace: ProblemTrace) -> tuple[str, list[str], float, list[str]]:
        reasons: list[str] = []
        evidence: list[str] = []
        initial_score = trace.initial_spec_score or {}
        final_score = trace.final_spec_score or initial_score
        initial_sas = int(initial_score.get("overall", 0) or 0)
        final_sas = int(final_score.get("overall", 0) or 0)

        if trace.passed:
            trace.failure_sub_attribution = "solved"
            if final_sas > initial_sas and trace.repair_iterations > 0:
                reasons.extend(["resolved_by_loop_b", "resolved_by_loop_a"])
            elif final_sas > initial_sas:
                reasons.append("resolved_by_loop_b")
            elif trace.repair_iterations > 0:
                reasons.append("resolved_by_loop_a")
            else:
                reasons.append("solved_without_loops")
            evidence.append("verifier_passed")
            return "solved", reasons, 1.0, evidence

        if trace.pipeline_mode in {"baseline", "best_of_n", "self_refine", "reflexion"}:
            last_error = "unknown_failure"
            if trace.verifier_feedbacks:
                last_feedback = trace.verifier_feedbacks[-1]
                last_error = str(last_feedback.get("error_type", "unknown_failure"))
                reasons.append(last_error)
                evidence.append(f"last_error:{last_error}")
            trace.failure_sub_attribution = (
                "algorithmic_or_complexity_bottleneck"
                if last_error == "time_limit_exceeded"
                else "contract_violating_impl_bug"
            )
            return "implementation_induced", reasons, 0.6, evidence

        attribution_mode = str(getattr(self.args, "attribution_mode", "legacy") or "legacy")
        if attribution_mode in {"conservative", "counterexample_v2"}:
            return self._attribute_failure_conservative(trace, final_sas=final_sas)

        cutoff = int(getattr(self.args, "attribution_sas_threshold", 78) or 78)
        if final_sas < cutoff:
            trace.failure_sub_attribution = "spec_fault"
            reasons.append("low_final_sas")
            if trace.spec_issue_types:
                reasons.extend(trace.spec_issue_types)
                evidence.extend(f"spec_issue:{issue}" for issue in trace.spec_issue_types)
            evidence.append(f"final_sas:{final_sas}")
            return "spec_induced", reasons, 0.7, evidence

        last_err = "unknown_failure"
        if trace.verifier_feedbacks:
            last_feedback = trace.verifier_feedbacks[-1]
            last_err = str(last_feedback.get("error_type", "unknown_failure"))
            reasons.append(last_err)
            evidence.append(f"last_error:{last_err}")
        trace.failure_sub_attribution = (
            "algorithmic_or_complexity_bottleneck"
            if last_err == "time_limit_exceeded"
            else "contract_violating_impl_bug"
        )
        return "implementation_induced", reasons, 0.6, evidence

    def _attribute_failure_conservative(
        self,
        trace: ProblemTrace,
        *,
        final_sas: int,
    ) -> tuple[str, list[str], float, list[str]]:
        """Decoupled residual-evidence attribution fixing the v1 threshold/accumulation bias."""
        reasons: list[str] = []
        evidence: list[str] = []
        # Decoupled from spec_score_threshold (e.g., 90) so normal SAS=80-84 solved-grade
        # contracts are not conflated with genuine specification failures.
        threshold = int(getattr(self.args, "attribution_sas_threshold", 78) or 78)
        margin = max(0, int(getattr(self.args, "attribution_spec_margin", 3) or 3))
        low_confidence_cutoff = threshold - margin
        high_confidence_cutoff = threshold + margin

        final_score = trace.final_spec_score or {}
        residual_hard_issues = list(trace.residual_spec_issue_types)
        if not residual_hard_issues and not final_score.get("issue_types") and final_sas <= low_confidence_cutoff:
            residual_hard_issues = [
                issue
                for issue in trace.spec_issue_types
                if self._normalize_issue_type(issue) in _HARD_SPEC_ISSUE_TYPES
            ]
        example_inconsistent = final_score.get("example_consistent") is False or bool(
            final_score.get("example_mismatches")
        )
        if example_inconsistent and "example_walkthrough_mismatch" not in residual_hard_issues:
            residual_hard_issues.append("example_walkthrough_mismatch")

        has_hard_spec_signal = bool(residual_hard_issues or example_inconsistent)
        has_impl_signal = bool(trace.verifier_feedbacks)
        last_feedback = trace.verifier_feedbacks[-1] if trace.verifier_feedbacks else {}
        last_error = str(last_feedback.get("error_type", "unknown_failure")) if last_feedback else ""
        property_violation_count = sum(
            len(feedback.get("property_feedbacks", []) or [])
            for feedback in trace.verifier_feedbacks
        )
        violated_spec_count = sum(
            len(feedback.get("violated_spec_items", []) or [])
            for feedback in trace.verifier_feedbacks
        )
        if property_violation_count:
            evidence.append(f"property_violations:{property_violation_count}")
        if violated_spec_count:
            evidence.append(f"violated_spec_items:{violated_spec_count}")
        if residual_hard_issues:
            evidence.extend(f"spec_issue:{issue}" for issue in residual_hard_issues)
        if last_feedback:
            evidence.append(f"last_error:{last_error}")
        evidence.append(f"final_sas:{final_sas}")

        # 1. Explicit example contradiction or low-SAS contract with unresolved hard semantic gaps
        if example_inconsistent or (final_sas <= low_confidence_cutoff and has_hard_spec_signal):
            trace.failure_sub_attribution = "spec_fault"
            reasons.append("low_final_sas_strong" if final_sas <= low_confidence_cutoff else "example_mismatch")
            reasons.extend(residual_hard_issues)
            confidence = 0.85 if (example_inconsistent or property_violation_count or violated_spec_count) else 0.75
            return "spec_induced", reasons, confidence, evidence

        # 2. Execution crashes (RE), timeouts (TLE), or explicit contract-clause violations under an adequate contract
        if has_impl_signal and final_sas >= threshold:
            if last_error == "time_limit_exceeded":
                trace.failure_sub_attribution = "algorithmic_or_complexity_bottleneck"
                reasons.extend(["time_limit_exceeded", "adequate_contract_complexity_miss"])
                return "implementation_induced", reasons, 0.85, evidence
            if last_error in {"runtime_error", "verifier_error", "invalid_candidate"}:
                trace.failure_sub_attribution = "contract_violating_impl_bug"
                reasons.extend([last_error, "adequate_contract_execution_crash"])
                return "implementation_induced", reasons, 0.85, evidence
            if property_violation_count > 0:
                trace.failure_sub_attribution = "contract_violating_impl_bug"
                reasons.extend([last_error or "wrong_answer", "explicit_property_violation"])
                return "implementation_induced", reasons, 0.82, evidence
            if final_sas >= high_confidence_cutoff or not has_hard_spec_signal:
                # Wrong answer with high/clean contract: distinguish multi-round stagnation (algorithmic) vs local bug
                trace.failure_sub_attribution = (
                    "algorithmic_or_complexity_bottleneck"
                    if trace.repair_iterations >= 2
                    else "contract_violating_impl_bug"
                )
                reasons.append(last_error or "wrong_answer")
                confidence = 0.8 if final_sas >= high_confidence_cutoff else 0.72
                return "implementation_induced", reasons, confidence, evidence

        # 3. Borderline / mixed evidence: abstain conservatively as unknown
        trace.failure_sub_attribution = "unknown"
        if final_sas < threshold:
            reasons.append("borderline_or_low_sas")
        if has_hard_spec_signal:
            reasons.extend(residual_hard_issues)
        if has_impl_signal:
            reasons.append(last_error or "unknown_failure")
        if has_hard_spec_signal and has_impl_signal:
            reasons.append("mixed_visible_signals")
            return "unknown", reasons, 0.5, evidence
        if not has_hard_spec_signal and not has_impl_signal:
            reasons.append("insufficient_visible_evidence")
            return "unknown", reasons, 0.2, evidence
        return "unknown", reasons, 0.4, evidence

    def _average_attr(self, traces: list[ProblemTrace], field_name: str) -> float:
        if not traces:
            return 0.0
        return sum(float(getattr(trace, field_name, 0) or 0) for trace in traces) / len(traces)

    def _average_numeric_field(
        self, traces: list[ProblemTrace], dict_field: str, value_key: str
    ) -> float:
        values = []
        for trace in traces:
            payload = getattr(trace, dict_field, None) or {}
            if value_key in payload:
                values.append(float(payload[value_key]))
        if not values:
            return 0.0
        return sum(values) / len(values)

    def _average_delta_sas(self, traces: list[ProblemTrace]) -> float:
        deltas = []
        for trace in traces:
            initial_score = trace.initial_spec_score or {}
            final_score = trace.final_spec_score or {}
            if "overall" in initial_score and "overall" in final_score:
                deltas.append(float(final_score["overall"]) - float(initial_score["overall"]))
        if not deltas:
            return 0.0
        return sum(deltas) / len(deltas)

    def _average_token_usage(self, traces: list[ProblemTrace], usage_key: str) -> float:
        if not traces:
            return 0.0
        return sum(float(trace.token_usage.get(usage_key, 0)) for trace in traces) / len(traces)

    def _aggregate_verifier_error_counts(self, traces: list[ProblemTrace]) -> dict[str, int]:
        counter: Counter[str] = Counter()
        for trace in traces:
            for feedback in trace.verifier_feedbacks:
                counter[feedback.get("error_type", "unknown")] += 1
        return dict(counter)

    def _extract_spec_issue_types(self, score: SpecScore) -> list[str]:
        issue_types: list[str] = list(score.issue_types)
        if not score.example_consistent or score.example_mismatches:
            issue_types.append("example_walkthrough_mismatch")
        if score.missing_constraints:
            issue_types.append("missing_constraint")
        if score.unsupported_constraints:
            issue_types.append("unsupported_assumption")
        if score.ambiguities:
            issue_types.append("ambiguity")
        return sorted(set(issue_types))

    @classmethod
    def _extract_residual_hard_spec_issues(cls, score: SpecScore) -> list[str]:
        issues: set[str] = set()
        if not score.example_consistent or score.example_mismatches:
            issues.add("example_walkthrough_mismatch")
        if score.missing_constraints:
            issues.add("missing_constraint")
        if score.unsupported_constraints:
            issues.add("unsupported_assumption")
        for raw in score.issue_types:
            norm = cls._normalize_issue_type(raw)
            if norm in _HARD_SPEC_ISSUE_TYPES:
                issues.add(norm)
        return sorted(issues)

    def _make_output_dir(self) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        model_repr = self.llm.model.model_repr.replace("/", "_").replace(" ", "_")
        run_tag = str(getattr(self.args, "run_tag", "") or "").strip()
        if run_tag:
            run_tag = "_" + run_tag.replace("/", "_").replace(" ", "_")
        return os.path.join(
            self.args.output_root,
            f"{self.args.pipeline_mode}_{model_repr}{run_tag}_{timestamp}",
        )
