import json
import os
import sys
import tempfile
import types
import unittest
from argparse import Namespace
from unittest.mock import patch

if "datasets" not in sys.modules:
    datasets_stub = types.ModuleType("datasets")
    datasets_stub.load_dataset = lambda *args, **kwargs: []
    datasets_stub.load_from_disk = lambda *args, **kwargs: []
    sys.modules["datasets"] = datasets_stub

if "numpy" not in sys.modules:
    numpy_stub = types.ModuleType("numpy")
    numpy_stub.ndarray = list
    numpy_stub.bool_ = bool
    numpy_stub.all = all
    numpy_stub.array = lambda x: x
    numpy_stub.mean = lambda values: sum(values) / len(values) if values else 0
    sys.modules["numpy"] = numpy_stub

if "tqdm" not in sys.modules:
    tqdm_stub = types.ModuleType("tqdm")

    class _DummyTqdm:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def update(self, *args, **kwargs):
            return None

    tqdm_stub.tqdm = _DummyTqdm
    sys.modules["tqdm"] = tqdm_stub

from lcb_runner.dual_loop.main import get_args
from lcb_runner.dual_loop.diagnostics import build_diagnostic_report, render_diagnostic_markdown
from lcb_runner.dual_loop.property_oracle import (
    compile_property_clauses,
    evaluate_property_clauses,
)
from lcb_runner.dual_loop.rq_suite import (
    apply_run_config,
    build_rq_csv_rows,
    build_rq_suite_plan,
)
from lcb_runner.dual_loop.model_download import infer_output_dir
from lcb_runner.lm_styles import LMStyle, resolve_language_model
from lcb_runner.dual_loop.pipeline import DualLoopPipeline, LLMAdapter, ProblemTrace
from lcb_runner.dual_loop.spec import SpecScore, StructuredSpec, VerifierFeedback
from lcb_runner.evaluation.testing_util import reliability_guard, restore_reliability_guard


def make_problem(question_id: str = "q1"):
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem

    return CodeGenerationProblem(
        question_title="Two Sum",
        question_content="Given an array nums and target, return indices of two numbers summing to target.",
        platform="leetcode",
        question_id=question_id,
        contest_id="c1",
        contest_date="2024-01-01T00:00:00",
        starter_code="",
        difficulty="easy",
        public_test_cases='[{"input": "[2,7,11,15]\\n9", "output": "0 1", "testtype": "stdin"}]',
        private_test_cases='[{"input": "[3,2,4]\\n6", "output": "1 2", "testtype": "stdin"}]',
        metadata="{}",
    )


class SpecParsingTests(unittest.TestCase):
    def test_infer_output_dir(self):
        path = infer_output_dir("Qwen/Qwen2.5-Coder-7B-Instruct", "/models")
        self.assertTrue(path.endswith("Qwen2.5-Coder-7B-Instruct"))

    def test_main_infers_model_name_from_local_path(self):
        with patch.object(
            sys,
            "argv",
            [
                "main.py",
                "--local_model_path",
                "/models/Qwen2.5-Coder-7B-Instruct",
                "--model_style",
                "CodeQwenInstruct",
                "--run_tag",
                "smoke",
            ],
        ):
            args = get_args()
        self.assertEqual(args.model, "Qwen2.5-Coder-7B-Instruct")
        self.assertEqual(args.model_repr, "Qwen2.5-Coder-7B-Instruct")
        self.assertEqual(args.run_tag, "smoke")

    def test_resolve_arbitrary_local_model(self):
        model = resolve_language_model(
            "Local-Qwen",
            local_model_path="/models/Qwen2.5-Coder-7B-Instruct",
            model_style_override="CodeQwenInstruct",
            model_repr_override="Qwen2.5-Coder-7B-Local",
        )
        self.assertEqual(model.model_name, "Local-Qwen")
        self.assertEqual(model.model_repr, "Qwen2.5-Coder-7B-Local")

    def test_structured_spec_parses_json_block(self):
        text = """```json
        {
          "task": "solve the task",
          "inputs": ["nums: list[int]"],
          "outputs": ["pair of indices"],
          "constraints": ["n >= 2"],
          "rules": ["answer must be valid"],
          "edge_cases": ["duplicates"],
          "checkable_properties": ["indices in range"],
          "tie_break": ["lexicographically smallest"],
          "reference_strategy": "reference_solver"
        }
        ```"""
        spec = StructuredSpec.from_llm_output(text)
        self.assertEqual(spec.task, "solve the task")
        self.assertEqual(spec.reference_strategy, "reference_solver")
        self.assertIn("duplicates", spec.edge_cases)

    def test_spec_score_parses_fields(self):
        text = json.dumps(
            {
                "coverage": 90,
                "faithfulness": 80,
                "precision": 70,
                "overall": 82,
                "missing_constraints": ["missing edge case"],
                "unsupported_constraints": ["made-up complexity"],
                "ambiguities": ["unclear output rule"],
                "action": "revise the spec",
            }
        )
        score = SpecScore.from_llm_output(text)
        self.assertEqual(score.overall, 82)
        self.assertIn("missing edge case", score.missing_constraints)
        self.assertEqual(score.action, "revise the spec")

    def test_spec_score_parses_refine_control_fields(self):
        text = json.dumps(
            {
                "coverage": 84,
                "faithfulness": 91,
                "precision": 76,
                "overall": 85,
                "missing_constraints": ["edge case: empty array"],
                "unsupported_constraints": [],
                "ambiguities": ["tie-break not specified"],
                "requires_refine": True,
                "blocking_issues": ["missing executable edge case"],
                "target_fields": ["edge_cases", "checkable_properties"],
                "edit_plan": ["Add the empty-array edge case explicitly"],
                "do_not_change": ["task", "inputs", "outputs"],
                "proposed_patch": {"edge_cases": ["empty array"]},
                "action": "add one missing edge case",
            }
        )
        score = SpecScore.from_llm_output(text)
        self.assertTrue(score.requires_refine)
        self.assertIn("missing executable edge case", score.blocking_issues)
        self.assertEqual(score.target_fields, ["edge_cases", "checkable_properties"])
        self.assertEqual(score.edit_plan, ["Add the empty-array edge case explicitly"])
        self.assertEqual(score.do_not_change, ["task", "inputs", "outputs"])
        self.assertEqual(score.proposed_patch, {"edge_cases": ["empty array"]})

    def test_spec_score_parses_freeform_fields(self):
        text = """
        Here is the evaluation.
        coverage: 84
        faithfulness: 91
        precision: 76
        overall: 85
        missing_constraints: ["edge case: empty array"]
        unsupported_constraints: []
        ambiguities: ['tie-break not specified']
        action: revise output rule and add edge cases
        """
        score = SpecScore.from_llm_output(text)
        self.assertEqual(score.coverage, 84)
        self.assertEqual(score.faithfulness, 91)
        self.assertEqual(score.precision, 76)
        self.assertEqual(score.overall, 85)
        self.assertIn("edge case: empty array", score.missing_constraints)
        self.assertIn("tie-break not specified", score.ambiguities)
        self.assertEqual(score.action, "revise output rule and add edge cases")
        self.assertTrue(score.parse_ok)
        self.assertEqual(score.parse_source, "fallback")

    def test_spec_score_parses_chinese_and_nested_scores(self):
        text = json.dumps(
            {
                "scores": {
                    "覆盖率": "88/100",
                    "忠实度": 93,
                    "精确度": 79,
                    "总分": 88,
                },
                "缺失约束": ["边界情况未覆盖"],
                "歧义": [],
                "建议": "补充边界情况",
            },
            ensure_ascii=False,
        )
        score = SpecScore.from_llm_output(text)
        self.assertEqual(score.coverage, 88)
        self.assertEqual(score.faithfulness, 93)
        self.assertEqual(score.precision, 79)
        self.assertEqual(score.overall, 88)
        self.assertIn("边界情况未覆盖", score.missing_constraints)
        self.assertEqual(score.action, "补充边界情况")
        self.assertTrue(score.parse_ok)
        self.assertEqual(score.parse_source, "json")

    def test_compile_property_clauses_extracts_executable_properties(self):
        spec = StructuredSpec(
            task="sort numbers",
            rules=["Return the numbers in ascending order."],
            checkable_properties=[
                "output contains exactly the same elements as input",
                "output length equals input length",
            ],
            outputs=["Output YES or NO when required."],
        )

        clauses = compile_property_clauses(spec)
        property_types = {clause.property_type for clause in clauses}

        self.assertIn("sorted_order", property_types)
        self.assertIn("same_multiset", property_types)
        self.assertIn("same_length", property_types)
        self.assertIn("yes_no_output", property_types)

    def test_compile_property_clauses_extracts_numeric_protocols(self):
        spec = StructuredSpec(
            outputs=[
                "Output a single integer.",
                "The answer is non-negative and should be reported modulo 1000000007.",
                "Output true or false.",
            ],
        )

        clauses = compile_property_clauses(spec)
        property_types = {clause.property_type for clause in clauses}

        self.assertIn("numeric_output", property_types)
        self.assertIn("non_negative_output", property_types)
        self.assertIn("modulo_output", property_types)
        self.assertIn("boolean_output", property_types)

    def test_evaluate_property_clauses_reports_sortedness_violation(self):
        spec = StructuredSpec(
            task="sort numbers",
            checkable_properties=["output is sorted in ascending order"],
        )
        clauses = compile_property_clauses(spec)

        feedbacks = evaluate_property_clauses(
            clauses,
            actual_output="3 2 1",
            expected_output="1 2 3",
        )

        self.assertEqual(len(feedbacks), 1)
        self.assertEqual(feedbacks[0].property_type, "sorted_order")
        self.assertIn("ascending", feedbacks[0].message)

    def test_numeric_property_reports_non_numeric_token(self):
        spec = StructuredSpec(outputs=["Output a single integer."])
        clauses = compile_property_clauses(spec)

        feedbacks = evaluate_property_clauses(
            clauses,
            actual_output="answer",
            expected_output="42",
        )

        self.assertEqual(len(feedbacks), 1)
        self.assertEqual(feedbacks[0].property_type, "numeric_output")

    def test_modulo_property_reports_out_of_range_value(self):
        spec = StructuredSpec(outputs=["Print the answer modulo 1000000007."])
        clauses = compile_property_clauses(spec)

        feedbacks = evaluate_property_clauses(
            clauses,
            actual_output="1000000007",
            expected_output="3",
        )

        self.assertEqual(len(feedbacks), 1)
        self.assertEqual(feedbacks[0].property_type, "modulo_output")

    def test_boolean_property_reports_invalid_token(self):
        spec = StructuredSpec(outputs=["Output true or false."])
        clauses = compile_property_clauses(spec)

        feedbacks = evaluate_property_clauses(
            clauses,
            actual_output="YES",
            expected_output="true",
        )

        self.assertEqual(len(feedbacks), 1)
        self.assertEqual(feedbacks[0].property_type, "boolean_output")

    def test_evaluate_property_clauses_skips_mixed_type_sortedness_sequences(self):
        spec = StructuredSpec(
            task="sort numbers",
            checkable_properties=["output is sorted in ascending order"],
        )
        clauses = compile_property_clauses(spec)

        feedbacks = evaluate_property_clauses(
            clauses,
            actual_output="1 A 2",
            expected_output="1 2 3",
        )

        self.assertEqual(feedbacks, [])

    def test_yes_no_property_allows_one_answer_per_test_case(self):
        spec = StructuredSpec(outputs=["Output YES or NO for each test case."])
        clauses = compile_property_clauses(spec)

        feedbacks = evaluate_property_clauses(
            clauses,
            actual_output="YES\nNO\nYES\n",
            expected_output="YES\nNO\nYES\n",
        )

        self.assertEqual(feedbacks, [])

    def test_yes_no_property_reports_count_mismatch(self):
        spec = StructuredSpec(outputs=["Output YES or NO for each test case."])
        clauses = compile_property_clauses(spec)

        feedbacks = evaluate_property_clauses(
            clauses,
            actual_output="YES\nNO\n",
            expected_output="YES\nNO\nYES\n",
        )

        self.assertEqual(len(feedbacks), 1)
        self.assertIn("number of YES/NO outputs", feedbacks[0].message)

    def test_reliability_guard_restores_process_state(self):
        import os
        import shutil

        original_putenv = os.putenv
        original_kill = os.kill
        original_rmtree = shutil.rmtree

        state = reliability_guard()
        try:
            self.assertIsNone(os.putenv)
            self.assertIsNone(os.kill)
            self.assertIsNone(shutil.rmtree)
        finally:
            restore_reliability_guard(state)

        self.assertIs(os.putenv, original_putenv)
        self.assertIs(os.kill, original_kill)
        self.assertIs(shutil.rmtree, original_rmtree)

    @patch("lcb_runner.dual_loop.pipeline.build_runner")
    @patch("lcb_runner.dual_loop.pipeline.resolve_language_model")
    def test_llm_adapter_formats_codeqwen_prompts(self, mock_resolve_model, mock_build_runner):
        args = Namespace(
            model="Local-Qwen",
            local_model_path=None,
            model_style=None,
            model_repr=None,
            temperature=0.2,
            max_tokens=128,
            top_p=0.95,
            n=1,
            stop=["###"],
        )
        mock_resolve_model.return_value = types.SimpleNamespace(
            model_style=LMStyle.CodeQwenInstruct,
            model_repr="fake-model",
        )
        mock_runner = mock_build_runner.return_value
        mock_runner.run_batch.return_value = [["ok"]]

        adapter = LLMAdapter(args)
        adapter.generate("hello")

        sent_prompt = mock_runner.run_batch.call_args.args[0][0]
        self.assertIn("<|im_start|>user", sent_prompt)
        self.assertIn("hello", sent_prompt)


class DualLoopPipelineTests(unittest.TestCase):
    def make_args(self, output_root: str) -> Namespace:
        return Namespace(
            model="Qwen/Qwen2.5-Coder-7B-Instruct",
            local_model_path=None,
            model_style=None,
            model_repr=None,
            pipeline_mode="full",
            release_version="release_v6",
            start_date=None,
            end_date=None,
            feedback_test_scope="public",
            final_test_scope="private",
            question_ids=None,
            max_problems=1,
            output_root=output_root,
            cwd_output_dir=None,
            trust_remote_code=False,
            dtype="bfloat16",
            tensor_parallel_size=1,
            enable_prefix_caching=False,
            use_cache=False,
            cache_batch_size=32,
            n=1,
            temperature=0.2,
            top_p=0.95,
            max_tokens=2048,
            stop=["###"],
            multiprocess=0,
            timeout=2,
            num_process_evaluate=1,
            spec_max_iters=2,
            repair_max_iters=2,
            spec_score_threshold=80,
            spec_min_improvement=1,
            spec_precision_floor=85,
            spec_max_rejected_refines=1,
            spec_skip_ambiguity_only=True,
            disable_counterexample_repair=False,
            disable_rewrite_repair=False,
            spec_temperature=0.0,
            judge_temperature=0.0,
            codegen_temperature=0.2,
            codegen_num_candidates=1,
            repair_num_candidates=1,
            adaptive_candidate_budget=False,
            adaptive_codegen_max_candidates=3,
            adaptive_repair_max_candidates=4,
            post_failure_sal_max_iters=0,
            contract_search_population_size=1,
            contract_search_rounds=0,
            contract_search_top_k=1,
            contract_search_codegen_top_k=1,
            contract_search_temperature=0.35,
            repair_temperature=0.1,
            spec_max_tokens=512,
            judge_max_tokens=512,
            codegen_max_tokens=512,
        )

    def test_problem_exposes_disjoint_feedback_and_final_samples(self):
        problem = make_problem()

        feedback_payload = json.loads(
            problem.get_feedback_evaluation_sample()["input_output"]
        )
        final_payload = json.loads(problem.get_final_evaluation_sample()["input_output"])

        self.assertEqual(feedback_payload["inputs"], ["[2,7,11,15]\n9"])
        self.assertEqual(feedback_payload["outputs"], ["0 1"])
        self.assertEqual(final_payload["inputs"], ["[3,2,4]\n6"])
        self.assertEqual(final_payload["outputs"], ["1 2"])

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_feedback_verifier_uses_only_public_tests(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()

            with patch(
                "lcb_runner.evaluation.compute_code_generation_metrics.check_correctness",
                return_value=([True], {}),
            ) as check_correctness:
                feedback = pipeline._verify(problem, "print('x')")

            sample = json.loads(check_correctness.call_args.args[0]["input_output"])
            self.assertTrue(feedback.passed)
            self.assertEqual(sample["inputs"], ["[2,7,11,15]\n9"])

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_final_metrics_use_only_private_tests(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            fake_metrics = [
                {"pass@1": 1.0},
                {0: [[True]]},
                [[json.dumps({"execution time": 0.01})]],
            ]

            with patch("lcb_runner.evaluation.codegen_metrics", return_value=fake_metrics) as metrics:
                result = pipeline._compute_metrics([problem], [["print('x')"]])

            sample = json.loads(metrics.call_args.args[0][0]["input_output"])
            self.assertEqual(result, fake_metrics)
            self.assertEqual(sample["inputs"], ["[3,2,4]\n6"])

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_final_evaluation_overrides_feedback_verdict(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            trace = ProblemTrace(
                question_id="q1",
                question_title="Two Sum",
                pipeline_mode="full",
                raw_problem="problem",
                passed=True,
            )
            metrics = [
                {"pass@1": 0.0},
                {0: [[False]]},
                [[json.dumps({"error_code": -2, "error_message": "Wrong Answer"})]],
            ]

            pipeline._apply_final_evaluation_to_traces([trace], metrics)

            self.assertFalse(trace.passed)
            self.assertTrue(trace.effectiveness["final_evaluation"]["feedback_passed"])
            self.assertFalse(trace.effectiveness["final_evaluation"]["final_passed"])

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_run_problem_full_uses_spec_and_repair(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()

            spec = StructuredSpec(task="solve", rules=["valid output"])
            score = SpecScore(coverage=90, faithfulness=90, precision=90, overall=90)
            final_feedback = VerifierFeedback(
                passed=True,
                error_type="accepted",
                field="checkable_subset",
                message="ok",
            )

            with patch.object(pipeline, "_draft_spec", return_value=spec), patch.object(
                pipeline, "_score_spec", return_value=score
            ), patch.object(
                pipeline,
                "_refine_spec",
                return_value=(
                    spec,
                    [{"overall": 90, "coverage": 90, "faithfulness": 90, "precision": 90}],
                    {
                        "raw_score_outputs": [],
                        "raw_spec_outputs": [],
                        "judge_usages": [],
                        "spec_usages": [],
                        "stage_times": {},
                    },
                ),
            ), patch.object(
                pipeline, "_generate_code_from_spec", return_value="print('hi')"
            ), patch.object(
                pipeline,
                "_repair_code",
                return_value=(
                    "print('fixed')",
                    [
                        {
                            "passed": False,
                            "error_type": "wrong_answer",
                            "field": "Rules",
                            "message": "bad",
                        },
                        {
                            "passed": True,
                            "error_type": "accepted",
                            "field": "checkable_subset",
                            "message": "ok",
                        },
                    ],
                ),
            ):
                trace = pipeline._run_problem(problem)

            self.assertEqual(trace.final_code, "print('fixed')")
            self.assertTrue(trace.passed)
            self.assertEqual(trace.repair_iterations, 1)
            self.assertEqual(trace.spec_final["task"], "solve")
            self.assertEqual(trace.failure_attribution, "solved")
            self.assertIn("spec_draft", trace.effectiveness)
            self.assertIn("codegen", trace.effectiveness)

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_run_problem_self_refine_uses_direct_repair_branch(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.pipeline_mode = "self_refine"
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()

            with patch.object(pipeline, "_generate_code_baseline", return_value="print('x')"), patch.object(
                pipeline,
                "_repair_direct_code",
                return_value=(
                    "print('fixed')",
                    [
                        {"passed": False, "error_type": "wrong_answer"},
                        {"passed": True, "error_type": "accepted"},
                    ],
                    {
                        "raw_repair_outputs": ["```python\nprint('fixed')\n```"],
                        "repair_usages": [],
                        "stage_times": [0.2],
                        "effectiveness_steps": [
                            {"strategy": "self_refine_repair", "effect": "solved"}
                        ],
                        "reflections": [],
                    },
                ),
            ):
                trace = pipeline._run_problem(problem)

            self.assertEqual(trace.final_code, "print('fixed')")
            self.assertTrue(trace.passed)
            self.assertEqual(trace.failure_attribution, "solved")
            self.assertEqual(trace.effectiveness["repair_steps"][0]["strategy"], "self_refine_repair")

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_run_problem_reflexion_records_reflections(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.pipeline_mode = "reflexion"
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()

            with patch.object(pipeline, "_generate_code_baseline", return_value="print('x')"), patch.object(
                pipeline,
                "_repair_direct_code",
                return_value=(
                    "print('fixed')",
                    [
                        {"passed": False, "error_type": "wrong_answer"},
                        {"passed": True, "error_type": "accepted"},
                    ],
                    {
                        "raw_repair_outputs": ["reflection", "```python\nprint('fixed')\n```"],
                        "repair_usages": [],
                        "stage_times": [0.3],
                        "effectiveness_steps": [
                            {"strategy": "reflexion_repair", "effect": "solved"}
                        ],
                        "reflections": ["Need to fix the condition."],
                    },
                ),
            ):
                trace = pipeline._run_problem(problem)

            self.assertEqual(trace.final_code, "print('fixed')")
            self.assertIn("reflections", trace.effectiveness)
            self.assertEqual(trace.effectiveness["repair_steps"][0]["strategy"], "reflexion_repair")

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_verify_maps_subprocess_failure_to_verifier_error(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()

            with patch(
                "lcb_runner.evaluation.compute_code_generation_metrics.check_correctness",
                side_effect=RuntimeError("worker crashed"),
            ):
                feedback = pipeline._verify(problem, "print('x')")

            self.assertFalse(feedback.passed)
            self.assertEqual(feedback.error_type, "verifier_error")
            self.assertIn("Verifier subprocess failed", feedback.message)

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_generate_code_from_spec_candidate_search_selects_best_candidate(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.codegen_num_candidates = 3
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve")

            pipeline.llm.generate.side_effect = [
                ("candidate one", {"prompt_chars": 10, "completion_chars": 5}),
                ("candidate two", {"prompt_chars": 12, "completion_chars": 6}),
            ]
            with patch.object(
                pipeline,
                "_extract_valid_code",
                side_effect=[
                    ("print('bad')", [], []),
                    ("print('good')", [], []),
                ],
            ), patch.object(
                pipeline,
                "_verify",
                side_effect=[
                    VerifierFeedback(
                        passed=False,
                        error_type="wrong_answer",
                        field="Rules",
                        message="bad answer",
                    ),
                    VerifierFeedback(
                        passed=True,
                        error_type="accepted",
                        field="checkable_subset",
                        message="ok",
                    ),
                ],
            ):
                code = pipeline._generate_code_from_spec(problem, spec)

            self.assertEqual(code, "print('good')")
            self.assertEqual(spec._last_codegen_candidate_count, 2)
            self.assertEqual(spec._last_codegen_selected_index, 2)
            self.assertEqual(len(spec._last_codegen_candidate_feedbacks), 2)
            self.assertEqual(spec._last_codegen_candidate_feedbacks[1]["error_type"], "accepted")

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_contract_search_selects_higher_fitness_mutation(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.contract_search_population_size = 2
            args.contract_search_rounds = 1
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.return_value = (
                json.dumps(
                    {
                        "checkable_properties": [
                            "returned indices must sum to the target value"
                        ]
                    }
                ),
                {"prompt_chars": 1, "completion_chars": 1},
            )
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            seed_spec = StructuredSpec(task="solve", rules=["return valid indices"])

            with patch.object(
                pipeline,
                "_score_spec",
                side_effect=[
                    SpecScore(
                        coverage=70,
                        faithfulness=85,
                        precision=70,
                        overall=75,
                        missing_constraints=["missing target-sum property"],
                    ),
                    SpecScore(
                        coverage=92,
                        faithfulness=92,
                        precision=90,
                        overall=91,
                    ),
                ],
            ):
                selected_spec, candidates, meta = pipeline._search_contract_population(
                    problem, seed_spec
                )

            self.assertIn(
                "returned indices must sum to the target value",
                selected_spec.checkable_properties,
            )
            self.assertEqual(len(candidates), 2)
            self.assertEqual(len(meta["score_trace"]), 2)
            self.assertEqual(meta["effectiveness"]["selected"]["source"], "mutation")

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_verify_attaches_property_feedback_for_spec_based_wrong_answer(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(
                task="sort numbers",
                checkable_properties=["output is sorted in ascending order"],
            )

            with patch(
                "lcb_runner.evaluation.compute_code_generation_metrics.check_correctness",
                return_value=(
                    [-2],
                    {
                        "error_code": -2,
                        "error_message": "Wrong answer",
                        "inputs": "3 1 2",
                        "output": "3 2 1",
                        "expected": "1 2 3",
                    },
                ),
            ):
                feedback = pipeline._verify(problem, "print('x')", spec=spec)

            self.assertEqual(feedback.error_type, "wrong_answer")
            self.assertEqual(len(feedback.property_feedbacks), 1)
            self.assertEqual(
                feedback.property_feedbacks[0]["property_type"],
                "sorted_order",
            )

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_repair_direct_code_does_not_require_spec(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.pipeline_mode = "self_refine"
            args.repair_max_iters = 1
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()

            wrong_answer = VerifierFeedback(
                passed=False,
                error_type="wrong_answer",
                field="Rules",
                message="bad",
            )
            accepted = VerifierFeedback(
                passed=True,
                error_type="accepted",
                field="checkable_subset",
                message="ok",
            )

            with patch.object(
                pipeline,
                "_verify",
                side_effect=[wrong_answer, accepted],
            ), patch.object(
                pipeline.llm,
                "generate",
                return_value=("```python\nprint('fixed')\n```", {}),
            ), patch.object(
                pipeline,
                "_extract_valid_code",
                return_value=("print('fixed')", [], []),
            ):
                repaired_code, feedback_trace, repair_meta = pipeline._repair_direct_code(
                    problem,
                    "print('x')",
                    strategy="self_refine",
                )

            self.assertEqual(repaired_code, "print('fixed')")
            self.assertEqual(len(feedback_trace), 2)
            self.assertEqual(repair_meta["effectiveness_steps"][0]["effect"], "solved")

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_run_writes_summary_and_traces(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()

            fake_trace = ProblemTrace(
                question_id="q1",
                question_title="Two Sum",
                pipeline_mode="full",
                raw_problem="problem",
                spec_initial={"task": "solve"},
                spec_final={"task": "solve"},
                initial_spec_score={"overall": 75, "coverage": 70, "faithfulness": 80, "precision": 75},
                final_spec_score={"overall": 90, "coverage": 90, "faithfulness": 90, "precision": 90},
                spec_scores=[{"overall": 90}],
                code_initial="print(1)",
                final_code="print(1)",
                verifier_feedbacks=[{"passed": True}],
                failure_attribution="solved",
                passed=True,
                repair_iterations=0,
                elapsed_seconds=0.1,
            )
            with patch.object(pipeline, "_load_benchmark", return_value=[problem]), patch.object(
                pipeline, "_run_problem", return_value=fake_trace
            ), patch.object(
                pipeline, "_compute_metrics", return_value=[{"pass@1": 1.0}, {}, []]
            ), patch("lcb_runner.dual_loop.pipeline.os.getcwd", return_value=tmpdir):
                summary = pipeline.run()

            self.assertEqual(summary["pass_at_1"], 1.0)
            self.assertIn("failure_attribution_counts", summary)
            self.assertIn("average_initial_sas", summary)
            self.assertIn("repair_effect_counts", summary)
            self.assertTrue(os.path.exists(os.path.join(pipeline.output_dir, "summary.json")))
            self.assertTrue(os.path.exists(os.path.join(pipeline.output_dir, "traces.json")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "summary.json")))
            self.assertTrue(os.path.exists(os.path.join(tmpdir, "traces.json")))

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_refine_spec_keeps_last_valid_spec_when_refine_parse_fails(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.repair_max_iters = 3
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.side_effect = [
                ("- malformed spec", {"prompt_chars": 1, "completion_chars": 1}),
                ("still not json", {"prompt_chars": 1, "completion_chars": 1}),
            ]
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve", rules=["valid output"])

            with patch.object(
                pipeline,
                "_score_spec",
                side_effect=[
                    SpecScore(
                        coverage=20,
                        faithfulness=20,
                        precision=20,
                        overall=20,
                        missing_constraints=["missing executable rule"],
                        parse_ok=True,
                        requires_refine=True,
                        target_fields=["rules"],
                        edit_plan=["Add the missing rule"],
                    ),
                    SpecScore(coverage=90, faithfulness=90, precision=90, overall=90),
                ],
            ):
                refined, score_trace, refine_meta = pipeline._refine_spec(problem, spec)

            self.assertEqual(refined.task, "solve")
            self.assertEqual(refined.rules, ["valid output"])
            self.assertEqual(len(score_trace), 1)
            self.assertEqual(len(refine_meta["raw_spec_outputs"]), 2)

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_refine_spec_skips_ambiguity_only_feedback(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve", rules=["valid output"])

            with patch.object(
                pipeline,
                "_score_spec",
                return_value=SpecScore(
                    coverage=88,
                    faithfulness=92,
                    precision=87,
                    overall=79,
                    parse_ok=True,
                    ambiguities=["Minor wording ambiguity"],
                    requires_refine=True,
                ),
            ), patch.object(pipeline.llm, "generate") as mock_generate:
                refined, score_trace, refine_meta = pipeline._refine_spec(problem, spec)

            self.assertEqual(refined.task, "solve")
            self.assertEqual(len(score_trace), 1)
            self.assertEqual(refine_meta["effectiveness_steps"][0]["reason"], "ambiguity_only")
            mock_generate.assert_not_called()

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_refine_spec_skips_schema_meta_ambiguity(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve", edge_cases=["empty input"])

            score = SpecScore(
                coverage=80,
                faithfulness=90,
                precision=75,
                overall=79,
                parse_ok=True,
                ambiguities=["The term 'edge_cases' is not clearly defined."],
                issue_types=["ambiguous_decision_rule"],
                supporting_evidence=["The JSON field edge_cases is ambiguous."],
                requires_refine=True,
                blocking_issues=["The field edge_cases is ambiguous."],
                target_fields=["edge_cases"],
                edit_plan=["Clarify edge_cases"],
                proposed_patch={"edge_cases": ["empty input", "single element"]},
            )

            with patch.object(
                pipeline,
                "_score_spec",
                return_value=pipeline._sanitize_spec_score(score),
            ), patch.object(pipeline.llm, "generate") as mock_generate:
                refined, score_trace, refine_meta = pipeline._refine_spec(problem, spec)

            self.assertEqual(refined.edge_cases, ["empty input"])
            self.assertFalse(score_trace[0]["requires_refine"])
            self.assertEqual(refine_meta["effectiveness_steps"][0]["reason"], "no_material_issue")
            mock_generate.assert_not_called()

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_refine_spec_rejects_unjustified_must_not_assume_patch(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve", constraints=["values are distinct"])

            with patch.object(
                pipeline,
                "_score_spec",
                return_value=SpecScore(
                    coverage=70,
                    faithfulness=80,
                    precision=70,
                    overall=75,
                    parse_ok=True,
                    issue_types=["missing_constraint"],
                    requires_refine=True,
                    blocking_issues=["Missing executable condition"],
                    target_fields=["must_not_assume"],
                    edit_plan=["Add guard"],
                    proposed_patch={"must_not_assume": ["values are distinct"]},
                ),
            ):
                refined, score_trace, refine_meta = pipeline._refine_spec(problem, spec)

            self.assertEqual(refined.must_not_assume, [])
            self.assertEqual(
                refine_meta["effectiveness_steps"][0]["reason"],
                "rejected_unjustified_must_not_assume_patch",
            )

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_refine_spec_rejects_candidate_without_gain(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.return_value = (
                json.dumps(
                    {
                        "task": "solve",
                        "rules": ["valid output", "same logic"],
                    }
                ),
                {"prompt_chars": 1, "completion_chars": 1},
            )
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve", rules=["valid output"])

            with patch.object(
                pipeline,
                "_score_spec",
                side_effect=[
                    SpecScore(
                        coverage=70,
                        faithfulness=80,
                        precision=70,
                        overall=75,
                        missing_constraints=["missing executable rule"],
                        parse_ok=True,
                        requires_refine=True,
                        target_fields=["rules"],
                        edit_plan=["Clarify the rule"],
                    ),
                    SpecScore(
                        coverage=70,
                        faithfulness=80,
                        precision=70,
                        overall=75,
                        missing_constraints=["missing executable rule"],
                        parse_ok=True,
                    ),
                ],
            ):
                refined, score_trace, refine_meta = pipeline._refine_spec(problem, spec)

            self.assertEqual(refined.rules, ["valid output"])
            self.assertEqual(len(score_trace), 1)
            self.assertEqual(refine_meta["effectiveness_steps"][0]["reason"], "rejected_no_gain")
            self.assertFalse(refine_meta["effectiveness_steps"][0]["accepted"])

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_refine_spec_accepts_candidate_with_overall_gain(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.return_value = (
                json.dumps(
                    {
                        "task": "solve",
                        "rules": ["valid output", "new executable rule"],
                    }
                ),
                {"prompt_chars": 1, "completion_chars": 1},
            )
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve", rules=["valid output"])

            with patch.object(
                pipeline,
                "_score_spec",
                side_effect=[
                    SpecScore(
                        coverage=70,
                        faithfulness=80,
                        precision=70,
                        overall=75,
                        missing_constraints=["missing executable rule"],
                        parse_ok=True,
                        requires_refine=True,
                        target_fields=["rules"],
                        edit_plan=["Add one executable rule"],
                    ),
                    SpecScore(
                        coverage=72,
                        faithfulness=80,
                        precision=72,
                        overall=77,
                        parse_ok=True,
                    ),
                    SpecScore(
                        coverage=95,
                        faithfulness=95,
                        precision=95,
                        overall=95,
                        parse_ok=True,
                    ),
                ],
            ):
                refined, score_trace, refine_meta = pipeline._refine_spec(problem, spec)

            self.assertEqual(refined.rules, ["valid output", "new executable rule"])
            self.assertEqual(len(score_trace), 2)
            self.assertEqual(refine_meta["effectiveness_steps"][0]["reason"], "accepted_improved_overall")
            self.assertTrue(refine_meta["effectiveness_steps"][0]["accepted"])

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_refine_spec_uses_judge_proposed_patch_without_refine_call(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve", rules=["valid output"])

            with patch.object(
                pipeline,
                "_score_spec",
                side_effect=[
                    SpecScore(
                        coverage=70,
                        faithfulness=80,
                        precision=70,
                        overall=75,
                        missing_constraints=["missing executable rule"],
                        parse_ok=True,
                        requires_refine=True,
                        target_fields=["rules"],
                        edit_plan=["Add one executable rule"],
                        proposed_patch={"rules": ["valid output", "new executable rule"]},
                    ),
                    SpecScore(
                        coverage=72,
                        faithfulness=80,
                        precision=72,
                        overall=77,
                        parse_ok=True,
                    ),
                    SpecScore(
                        coverage=95,
                        faithfulness=95,
                        precision=95,
                        overall=95,
                        parse_ok=True,
                    ),
                ],
            ), patch.object(pipeline.llm, "generate") as mock_generate:
                refined, score_trace, refine_meta = pipeline._refine_spec(problem, spec)

            self.assertEqual(refined.rules, ["valid output", "new executable rule"])
            self.assertEqual(len(score_trace), 2)
            self.assertEqual(
                refine_meta["effectiveness_steps"][0]["patch_source"],
                "judge_proposed_patch",
            )
            mock_generate.assert_not_called()

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_repair_code_keeps_current_code_when_model_returns_non_code(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.side_effect = [
                ("- not code", {"prompt_chars": 1, "completion_chars": 1}),
                ("```python\n\n```", {"prompt_chars": 1, "completion_chars": 1}),
                ("- still not code", {"prompt_chars": 1, "completion_chars": 1}),
                ("```python\n\n```", {"prompt_chars": 1, "completion_chars": 1}),
            ]
            mock_adapter.extract_code.side_effect = lambda output: output
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve")
            failed_feedback = VerifierFeedback(
                passed=False,
                error_type="wrong_answer",
                field="Rules",
                message="bad answer",
            )

            with patch.object(
                pipeline,
                "_verify",
                return_value=failed_feedback,
            ):
                final_code, feedback_trace = pipeline._repair_code(
                    problem,
                    spec,
                    "print('keep')",
                )

            self.assertEqual(final_code, "print('keep')")
            self.assertEqual(len(feedback_trace), 3)
            self.assertEqual(len(spec._repair_outputs), 4)
            self.assertEqual(
                [step["effect"] for step in spec._repair_effectiveness],
                ["no_effect", "no_effect"],
            )

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_repair_code_retries_when_model_returns_unchanged_program(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.side_effect = [
                ("```python\nprint('same')\n```", {"prompt_chars": 1, "completion_chars": 1}),
                ("```python\nprint('fixed')\n```", {"prompt_chars": 1, "completion_chars": 1}),
            ]
            mock_adapter.extract_code.side_effect = lambda output: output.replace("```python", "").replace("```", "").strip()
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve")
            feedbacks = [
                VerifierFeedback(
                    passed=False,
                    error_type="wrong_answer",
                    field="Rules",
                    message="bad answer",
                ),
                VerifierFeedback(
                    passed=False,
                    error_type="wrong_answer",
                    field="Rules",
                    message="still bad",
                ),
                VerifierFeedback(
                    passed=True,
                    error_type="accepted",
                    field="checkable_subset",
                    message="ok",
                ),
            ]

            with patch.object(
                pipeline,
                "_verify",
                side_effect=feedbacks,
            ):
                final_code, feedback_trace = pipeline._repair_code(
                    problem,
                    spec,
                    "print('same')",
                )

            self.assertEqual(final_code, "print('fixed')")
            self.assertEqual(len(feedback_trace), 3)
            self.assertEqual(
                [step["effect"] for step in spec._repair_effectiveness],
                ["no_effect", "solved"],
            )

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_repair_code_candidate_search_selects_passing_candidate(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.repair_num_candidates = 2
            args.repair_max_iters = 1
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.side_effect = [
                ("```python\nprint('bad')\n```", {"prompt_chars": 1, "completion_chars": 1}),
                ("```python\nprint('fixed')\n```", {"prompt_chars": 1, "completion_chars": 1}),
            ]
            mock_adapter.extract_code.side_effect = (
                lambda output: output.replace("```python", "").replace("```", "").strip()
            )
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve")
            feedbacks = [
                VerifierFeedback(
                    passed=False,
                    error_type="wrong_answer",
                    field="Rules",
                    message="initial bad answer",
                ),
                VerifierFeedback(
                    passed=False,
                    error_type="wrong_answer",
                    field="Rules",
                    message="candidate one still bad",
                ),
                VerifierFeedback(
                    passed=True,
                    error_type="accepted",
                    field="checkable_subset",
                    message="ok",
                ),
            ]

            with patch.object(pipeline, "_verify", side_effect=feedbacks):
                final_code, feedback_trace = pipeline._repair_code(
                    problem,
                    spec,
                    "print('start')",
                )

            self.assertEqual(final_code, "print('fixed')")
            self.assertTrue(feedback_trace[-1]["passed"])
            self.assertEqual(spec._repair_effectiveness[0]["candidate_count"], 2)
            self.assertEqual(spec._repair_effectiveness[0]["selected_candidate_index"], 2)
            self.assertIn(
                "selection_summary",
                spec._repair_effectiveness[0]["candidate_feedbacks"][0],
            )

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_conservative_attribution_records_confidence_and_evidence(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.attribution_mode = "conservative"
            args.attribution_spec_margin = 3
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            trace = ProblemTrace(
                question_id="q1",
                question_title="q",
                pipeline_mode="full",
                raw_problem="problem",
                initial_spec_score={"overall": 84},
                final_spec_score={"overall": 70},
                spec_issue_types=["missing_constraint"],
                verifier_feedbacks=[
                    {
                        "passed": False,
                        "error_type": "wrong_answer",
                        "property_feedbacks": [{"property_type": "numeric_output"}],
                    }
                ],
            )

            pipeline._finalize_trace(trace)

            self.assertEqual(trace.failure_attribution, "spec_induced")
            self.assertGreater(trace.failure_attribution_confidence, 0.7)
            self.assertIn("spec_issue:missing_constraint", trace.failure_attribution_evidence)

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_repair_code_uses_counterexample_prompt_after_repeated_wrong_answers(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.side_effect = [
                ("```python\nprint('same')\n```", {"prompt_chars": 1, "completion_chars": 1}),
                ("```python\nprint('fixed')\n```", {"prompt_chars": 1, "completion_chars": 1}),
            ]
            mock_adapter.extract_code.side_effect = (
                lambda output: output.replace("```python", "").replace("```", "").strip()
            )
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve")
            feedbacks = [
                VerifierFeedback(
                    passed=False,
                    error_type="wrong_answer",
                    field="Rules",
                    message="Wrong answer at output_line_idx=0: 1 != 2",
                    input="1\n",
                    output="1\n",
                    expected="2\n",
                ),
                VerifierFeedback(
                    passed=False,
                    error_type="wrong_answer",
                    field="Rules",
                    message="Wrong answer at output_line_idx=0: 1 != 2",
                    input="1\n",
                    output="1\n",
                    expected="2\n",
                ),
                VerifierFeedback(
                    passed=True,
                    error_type="accepted",
                    field="checkable_subset",
                    message="ok",
                ),
            ]

            with patch.object(pipeline, "_verify", side_effect=feedbacks):
                final_code, feedback_trace = pipeline._repair_code(problem, spec, "print('same')")

            self.assertEqual(final_code, "print('fixed')")
            self.assertEqual(len(feedback_trace), 3)
            first_prompt = mock_adapter.generate.call_args_list[0].kwargs.get("prompt")
            second_prompt = mock_adapter.generate.call_args_list[1].kwargs.get("prompt")
            self.assertIsNone(first_prompt)
            self.assertIsNone(second_prompt)
            first_prompt = mock_adapter.generate.call_args_list[0].args[0]
            second_prompt = mock_adapter.generate.call_args_list[1].args[0]
            self.assertIn("Verifier feedback", first_prompt)
            self.assertIn("Counterexample:", second_prompt)
            self.assertIn("Expected output:", second_prompt)

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_repair_code_uses_rewrite_prompt_after_multiple_wrong_answers(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.repair_max_iters = 3
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.side_effect = [
                ("```python\nprint('same')\n```", {"prompt_chars": 1, "completion_chars": 1}),
                ("```python\nprint('same')\n```", {"prompt_chars": 1, "completion_chars": 1}),
                ("```python\nprint('fixed')\n```", {"prompt_chars": 1, "completion_chars": 1}),
            ]
            mock_adapter.extract_code.side_effect = (
                lambda output: output.replace("```python", "").replace("```", "").strip()
            )
            pipeline = DualLoopPipeline(args)
            problem = make_problem()
            spec = StructuredSpec(task="solve")
            feedbacks = [
                VerifierFeedback(
                    passed=False,
                    error_type="wrong_answer",
                    field="Rules",
                    message="Wrong answer at output_line_idx=0: 1 != 2",
                    input="1\n",
                    output="1\n",
                    expected="2\n",
                ),
                VerifierFeedback(
                    passed=False,
                    error_type="wrong_answer",
                    field="Rules",
                    message="Wrong answer at output_line_idx=0: 1 != 2",
                    input="1\n",
                    output="1\n",
                    expected="2\n",
                ),
                VerifierFeedback(
                    passed=False,
                    error_type="wrong_answer",
                    field="Rules",
                    message="Wrong answer at output_line_idx=0: 1 != 2",
                    input="1\n",
                    output="1\n",
                    expected="2\n",
                ),
                VerifierFeedback(
                    passed=True,
                    error_type="accepted",
                    field="checkable_subset",
                    message="ok",
                ),
            ]

            with patch.object(pipeline, "_verify", side_effect=feedbacks):
                final_code, feedback_trace = pipeline._repair_code(problem, spec, "print('same')")

            self.assertEqual(final_code, "print('fixed')")
            self.assertEqual(len(feedback_trace), 4)
            third_prompt = mock_adapter.generate.call_args_list[2].args[0]
            self.assertIn("write a fresh solution from scratch", third_prompt)
            self.assertIn("Counterexample:", third_prompt)

    def test_diagnostic_report_aggregates_repair_effectiveness(self):
        summary = {
            "model": "fake-model",
            "pipeline_mode": "full",
            "num_problems": 1,
            "pass_at_1": 1.0,
            "average_initial_sas": 80.0,
            "average_final_sas": 82.0,
            "average_repairs": 2.0,
            "output_dir": "output/test",
            "failure_attribution_counts": {"solved": 1},
            "verifier_error_counts": {"wrong_answer": 1, "accepted": 1},
            "repair_effect_counts": {"no_effect": 1, "solved": 1},
            "spec_refine_effect_counts": {},
        }
        traces = [
            {
                "question_id": "q1",
                "effectiveness": {
                    "spec_draft": {"effect": "produced_parseable_spec"},
                    "spec_score_initial": {"effect": "signal_available"},
                    "spec_score_final": {"effect": "improved"},
                    "codegen": {"effect": "produced_candidate"},
                    "repair_steps": [
                        {
                            "attempt_index": 1,
                            "strategy": "repair",
                            "effect": "no_effect",
                            "reason": "unchanged_candidate",
                            "matching_lines_before": 1,
                            "matching_lines_after": None,
                            "verifier_signature_before": "wrong_answer:a",
                            "verifier_signature_after": "",
                        },
                        {
                            "attempt_index": 2,
                            "strategy": "repair_rewrite",
                            "effect": "solved",
                            "reason": "passed_verifier",
                            "matching_lines_before": 1,
                            "matching_lines_after": 2,
                            "verifier_signature_before": "wrong_answer:a",
                            "verifier_signature_after": "accepted",
                        },
                    ],
                },
            }
        ]

        report = build_diagnostic_report(summary, traces)
        markdown = render_diagnostic_markdown(report)

        self.assertEqual(report["repair_strategy_counts"]["repair"], 1)
        self.assertEqual(report["repair_strategy_counts"]["repair_rewrite"], 1)
        self.assertEqual(report["repair_strategy_effect_counts"]["repair"]["no_effect"], 1)
        self.assertEqual(report["repair_strategy_effect_counts"]["repair_rewrite"]["solved"], 1)
        self.assertTrue(report["consistency_checks"]["repair_effect_counts_match_summary"])
        self.assertIn("repair_rewrite", markdown)

    def test_rq_suite_plan_includes_core_runs(self):
        plan = build_rq_suite_plan()
        run_names = [item.run_name for item in plan]
        self.assertEqual(
            run_names,
            [
                "baseline_direct",
                "decomposition_only",
                "self_refine_style",
                "reflexion_style",
                "full_dual_loop",
            ],
        )

    def test_rq_suite_plan_includes_pipeline_ablations_when_enabled(self):
        plan = build_rq_suite_plan(include_pipeline_ablations=True)
        run_names = [item.run_name for item in plan]
        self.assertEqual(
            run_names,
            [
                "baseline_direct",
                "decomposition_only",
                "self_refine_style",
                "reflexion_style",
                "full_dual_loop",
                "loop_b_only",
                "loop_a_only",
            ],
        )

    def test_apply_run_config_overrides_mode_and_tag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            config = build_rq_suite_plan(include_repair_ablations=True)[5]
            configured = apply_run_config(args, config)
            self.assertEqual(configured.pipeline_mode, "full")
            self.assertEqual(configured.run_tag, "full_no_counterexample")
            self.assertTrue(configured.disable_counterexample_repair)
            self.assertFalse(configured.disable_rewrite_repair)

    def test_build_rq_csv_rows_computes_rq_metrics(self):
        run_results = [
            {
                "config": {
                    "suite_name": "rq_core",
                    "run_name": "baseline_direct",
                    "pipeline_mode": "baseline",
                    "disable_counterexample_repair": False,
                    "disable_rewrite_repair": False,
                    "spec_max_iters": None,
                    "repair_max_iters": None,
                    "spec_score_threshold": None,
                },
                "summary": {
                    "model": "fake-model",
                    "pipeline_mode": "baseline",
                    "release_version": "release_v6",
                    "run_tag": "baseline_direct",
                    "num_problems": 2,
                    "pass_at_1": 0.25,
                    "average_initial_sas": 0.0,
                    "average_final_sas": 0.0,
                    "average_delta_sas": 0.0,
                    "average_initial_coverage": 0.0,
                    "average_final_coverage": 0.0,
                    "average_initial_faithfulness": 0.0,
                    "average_final_faithfulness": 0.0,
                    "average_initial_precision": 0.0,
                    "average_final_precision": 0.0,
                    "average_llm_calls": 1.0,
                    "average_spec_calls": 0.0,
                    "average_judge_calls": 0.0,
                    "average_codegen_calls": 1.0,
                    "average_repair_calls": 0.0,
                    "average_loop_b_iterations": 0.0,
                    "average_loop_a_iterations": 0.0,
                    "average_repairs": 0.0,
                    "average_prompt_chars": 100.0,
                    "average_completion_chars": 40.0,
                    "average_elapsed_seconds": 1.0,
                    "failure_attribution_counts": {"solved": 1, "implementation_induced": 1},
                    "verifier_error_counts": {"accepted": 1, "wrong_answer": 1},
                    "output_dir": "output/baseline",
                    "spec_max_iters": 3,
                    "repair_max_iters": 3,
                },
                "traces": [
                    {
                        "initial_spec_score": {},
                        "final_spec_score": {},
                        "effectiveness": {},
                        "stage_times": {"codegen": 1.5},
                    },
                    {
                        "initial_spec_score": {},
                        "final_spec_score": {},
                        "effectiveness": {},
                        "stage_times": {"codegen": 0.5},
                    },
                ],
            },
            {
                "config": {
                    "suite_name": "rq_core",
                    "run_name": "decomposition_only",
                    "pipeline_mode": "decomposition",
                    "disable_counterexample_repair": False,
                    "disable_rewrite_repair": False,
                    "spec_max_iters": None,
                    "repair_max_iters": None,
                    "spec_score_threshold": None,
                },
                "summary": {
                    "model": "fake-model",
                    "pipeline_mode": "decomposition",
                    "release_version": "release_v6",
                    "run_tag": "decomposition_only",
                    "num_problems": 2,
                    "pass_at_1": 0.4,
                    "average_initial_sas": 81.0,
                    "average_final_sas": 81.0,
                    "average_delta_sas": 0.0,
                    "average_initial_coverage": 80.0,
                    "average_final_coverage": 80.0,
                    "average_initial_faithfulness": 82.0,
                    "average_final_faithfulness": 82.0,
                    "average_initial_precision": 81.0,
                    "average_final_precision": 81.0,
                    "average_llm_calls": 3.0,
                    "average_spec_calls": 1.0,
                    "average_judge_calls": 1.0,
                    "average_codegen_calls": 1.0,
                    "average_repair_calls": 0.0,
                    "average_loop_b_iterations": 0.0,
                    "average_loop_a_iterations": 0.0,
                    "average_repairs": 0.0,
                    "average_prompt_chars": 300.0,
                    "average_completion_chars": 90.0,
                    "average_elapsed_seconds": 2.0,
                    "failure_attribution_counts": {"solved": 1, "implementation_induced": 1},
                    "verifier_error_counts": {"accepted": 1, "wrong_answer": 1},
                    "output_dir": "output/decomposition",
                    "spec_max_iters": 3,
                    "repair_max_iters": 3,
                },
                "traces": [
                    {
                        "initial_spec_score": {"overall": 80},
                        "final_spec_score": {"overall": 80},
                        "effectiveness": {},
                        "stage_times": {"spec_draft": 0.8, "spec_score_initial": 0.4, "codegen": 0.6},
                    },
                    {
                        "initial_spec_score": {"overall": 82},
                        "final_spec_score": {"overall": 82},
                        "effectiveness": {},
                        "stage_times": {"spec_draft": 1.0, "spec_score_initial": 0.6, "codegen": 0.8},
                    },
                ],
            },
            {
                "config": {
                    "suite_name": "rq_core",
                    "run_name": "self_refine_style",
                    "pipeline_mode": "self_refine",
                    "disable_counterexample_repair": False,
                    "disable_rewrite_repair": False,
                    "spec_max_iters": None,
                    "repair_max_iters": None,
                    "spec_score_threshold": None,
                },
                "summary": {
                    "model": "fake-model",
                    "pipeline_mode": "self_refine",
                    "release_version": "release_v6",
                    "run_tag": "self_refine_style",
                    "num_problems": 2,
                    "pass_at_1": 0.55,
                    "average_initial_sas": 80.0,
                    "average_final_sas": 80.0,
                    "average_delta_sas": 0.0,
                    "average_initial_coverage": 80.0,
                    "average_final_coverage": 80.0,
                    "average_initial_faithfulness": 80.0,
                    "average_final_faithfulness": 80.0,
                    "average_initial_precision": 80.0,
                    "average_final_precision": 80.0,
                    "average_llm_calls": 5.0,
                    "average_spec_calls": 1.0,
                    "average_judge_calls": 2.0,
                    "average_codegen_calls": 1.0,
                    "average_repair_calls": 1.0,
                    "average_loop_b_iterations": 0.0,
                    "average_loop_a_iterations": 1.0,
                    "average_repairs": 1.0,
                    "average_prompt_chars": 420.0,
                    "average_completion_chars": 120.0,
                    "average_elapsed_seconds": 3.0,
                    "failure_attribution_counts": {"solved": 1, "implementation_induced": 1},
                    "verifier_error_counts": {"accepted": 1, "wrong_answer": 2},
                    "output_dir": "output/self_refine",
                    "spec_max_iters": 3,
                    "repair_max_iters": 3,
                },
                "traces": [
                    {
                        "initial_spec_score": {"overall": 80},
                        "final_spec_score": {"overall": 80},
                        "effectiveness": {
                            "repair_steps": [
                                {"strategy": "repair", "effect": "no_effect"},
                                {"strategy": "repair_rewrite", "effect": "solved"},
                            ]
                        },
                        "stage_times": {"repair": 1.2},
                    },
                    {
                        "initial_spec_score": {"overall": 80},
                        "final_spec_score": {"overall": 80},
                        "effectiveness": {
                            "repair_steps": [
                                {"strategy": "repair", "effect": "improved"},
                            ]
                        },
                        "stage_times": {"repair": 0.8},
                    },
                ],
            },
            {
                "config": {
                    "suite_name": "rq_core",
                    "run_name": "reflexion_style",
                    "pipeline_mode": "reflexion",
                    "disable_counterexample_repair": False,
                    "disable_rewrite_repair": False,
                    "spec_max_iters": None,
                    "repair_max_iters": None,
                    "spec_score_threshold": None,
                },
                "summary": {
                    "model": "fake-model",
                    "pipeline_mode": "reflexion",
                    "release_version": "release_v6",
                    "run_tag": "reflexion_style",
                    "num_problems": 2,
                    "pass_at_1": 0.5,
                    "average_initial_sas": 0.0,
                    "average_final_sas": 0.0,
                    "average_delta_sas": 0.0,
                    "average_initial_coverage": 0.0,
                    "average_final_coverage": 0.0,
                    "average_initial_faithfulness": 0.0,
                    "average_final_faithfulness": 0.0,
                    "average_initial_precision": 0.0,
                    "average_final_precision": 0.0,
                    "average_llm_calls": 6.0,
                    "average_spec_calls": 0.0,
                    "average_judge_calls": 0.0,
                    "average_codegen_calls": 1.0,
                    "average_repair_calls": 2.0,
                    "average_loop_b_iterations": 0.0,
                    "average_loop_a_iterations": 2.0,
                    "average_repairs": 2.0,
                    "average_prompt_chars": 500.0,
                    "average_completion_chars": 150.0,
                    "average_elapsed_seconds": 3.5,
                    "failure_attribution_counts": {"solved": 1, "implementation_induced": 1},
                    "verifier_error_counts": {"accepted": 1, "wrong_answer": 2},
                    "output_dir": "output/reflexion",
                    "spec_max_iters": 3,
                    "repair_max_iters": 3,
                },
                "traces": [
                    {
                        "initial_spec_score": {},
                        "final_spec_score": {},
                        "effectiveness": {
                            "repair_steps": [
                                {"strategy": "reflexion_repair", "effect": "improved"}
                            ]
                        },
                        "stage_times": {"repair": 1.1},
                    },
                    {
                        "initial_spec_score": {},
                        "final_spec_score": {},
                        "effectiveness": {
                            "repair_steps": [
                                {"strategy": "reflexion_repair", "effect": "solved"},
                                {"strategy": "reflexion_repair", "effect": "no_effect"},
                            ]
                        },
                        "stage_times": {"repair": 1.3},
                    },
                ],
            },
            {
                "config": {
                    "suite_name": "rq_core",
                    "run_name": "full_dual_loop",
                    "pipeline_mode": "full",
                    "disable_counterexample_repair": False,
                    "disable_rewrite_repair": False,
                    "spec_max_iters": None,
                    "repair_max_iters": None,
                    "spec_score_threshold": None,
                },
                "summary": {
                    "model": "fake-model",
                    "pipeline_mode": "full",
                    "release_version": "release_v6",
                    "run_tag": "full_dual_loop",
                    "num_problems": 2,
                    "pass_at_1": 0.7,
                    "average_initial_sas": 76.0,
                    "average_final_sas": 86.0,
                    "average_delta_sas": 10.0,
                    "average_initial_coverage": 75.0,
                    "average_final_coverage": 85.0,
                    "average_initial_faithfulness": 76.0,
                    "average_final_faithfulness": 87.0,
                    "average_initial_precision": 77.0,
                    "average_final_precision": 86.0,
                    "average_llm_calls": 8.0,
                    "average_spec_calls": 2.0,
                    "average_judge_calls": 3.0,
                    "average_codegen_calls": 1.0,
                    "average_repair_calls": 2.0,
                    "average_loop_b_iterations": 2.0,
                    "average_loop_a_iterations": 2.0,
                    "average_repairs": 2.0,
                    "average_prompt_chars": 650.0,
                    "average_completion_chars": 200.0,
                    "average_elapsed_seconds": 4.0,
                    "failure_attribution_counts": {"solved": 2},
                    "verifier_error_counts": {"accepted": 2, "wrong_answer": 2},
                    "output_dir": "output/full",
                    "spec_max_iters": 3,
                    "repair_max_iters": 3,
                },
                "traces": [
                    {
                        "initial_spec_score": {"overall": 72},
                        "final_spec_score": {"overall": 85},
                        "effectiveness": {
                            "spec_refine_steps": [
                                {"effect": "artifact_changed", "reason": "spec_updated"}
                            ],
                            "repair_steps": [
                                {"strategy": "repair", "effect": "no_effect"},
                                {"strategy": "repair_rewrite", "effect": "solved"},
                            ],
                        },
                        "stage_times": {
                            "spec_refine": 0.6,
                            "spec_score_refine": 0.5,
                            "repair": 1.4,
                        },
                    },
                    {
                        "initial_spec_score": {"overall": 80},
                        "final_spec_score": {"overall": 87},
                        "effectiveness": {
                            "spec_refine_steps": [
                                {"effect": "artifact_changed", "reason": "spec_updated"}
                            ],
                            "repair_steps": [
                                {"strategy": "repair_counterexample", "effect": "improved"},
                                {"strategy": "repair_rewrite", "effect": "solved"},
                            ],
                        },
                        "stage_times": {
                            "spec_refine": 0.8,
                            "spec_score_refine": 0.7,
                            "repair": 1.0,
                        },
                    },
                ],
            },
        ]

        rows = build_rq_csv_rows(run_results)
        by_name = {row["run_name"]: row for row in rows}

        self.assertEqual(by_name["full_dual_loop"]["delta_pass_at_1_vs_baseline"], 0.45)
        self.assertEqual(by_name["decomposition_only"]["delta_pass_at_1_vs_baseline"], 0.15)
        self.assertEqual(by_name["self_refine_style"]["repair_solved_count"], 1)
        self.assertEqual(by_name["reflexion_style"]["repair_improved_count"], 1)
        self.assertEqual(by_name["full_dual_loop"]["repair_strategy_repair_rewrite_solved"], 2)
        self.assertEqual(by_name["full_dual_loop"]["delta_pass_at_1_vs_best_iterative_baseline"], 0.15)
        self.assertEqual(by_name["full_dual_loop"]["cost_ratio_llm_calls_vs_baseline"], 8.0)


class NeurIPS27V2UpgradeTests(unittest.TestCase):
    def make_args(self, output_root: str) -> Namespace:
        return DualLoopPipelineTests().make_args(output_root)

    def test_example_grounded_sal_prompt_and_gate(self):
        from lcb_runner.dual_loop.prompts import build_spec_score_prompt

        problem = make_problem()
        spec = StructuredSpec(
            task="Two sum",
            complexity_bounds=["N <= 1e5 requires O(N)"],
            rules=["Return two indices"],
        )
        prompt = build_spec_score_prompt(problem, spec, include_public_examples=True)
        self.assertIn("Visible I/O Examples", prompt)
        self.assertIn("[2,7,11,15]", prompt)

        prompt_no_ex = build_spec_score_prompt(problem, spec, include_public_examples=False)
        self.assertNotIn("Visible I/O Examples", prompt_no_ex)

        bad_score = SpecScore.from_llm_output(
            json.dumps(
                {
                    "coverage": 85,
                    "faithfulness": 88,
                    "precision": 82,
                    "overall": 85,
                    "example_consistent": False,
                    "example_mismatches": ["Spec says 1-indexed but Example 1 outputs 0 1"],
                    "requires_refine": True,
                    "target_fields": ["outputs"],
                    "edit_plan": ["Specify 0-based indices"],
                }
            )
        )
        self.assertFalse(bad_score.example_consistent)
        self.assertTrue(DualLoopPipeline._has_hard_refine_signal(bad_score))

    def test_tier2_executable_assertions_and_zero_fp_public_gate(self):
        from lcb_runner.dual_loop.property_oracle import (
            evaluate_executable_assertions,
            is_safe_python_snippet,
            parse_contract_probes,
            parse_executable_assertions,
            validate_assertions_on_public_tests,
        )

        unsafe_ok, unsafe_reason = is_safe_python_snippet("import os\ndef check_bad(x, y): return True, ''")
        self.assertFalse(unsafe_ok)
        self.assertIn("forbidden_import", unsafe_reason)

        llm_code = """```python
def check_two_indices(raw_input: str, actual_output: str):
    parts = actual_output.strip().split()
    if len(parts) != 2:
        return False, "must output exactly two indices"
    i, j = int(parts[0]), int(parts[1])
    if i == j or i < 0 or j < 0:
        return False, "indices must be distinct and non-negative"
    return True, ""

def check_overly_strict_false_positive(raw_input: str, actual_output: str):
    # Rejects valid index 0 on purpose to test zero-false-positive gate
    parts = [int(x) for x in actual_output.strip().split()]
    if 0 in parts:
        return False, "wrongly assumed 1-based indexing"
    return True, ""
```"""
        assertions = parse_executable_assertions(llm_code)
        self.assertEqual(len(assertions), 2)

        retained, records = validate_assertions_on_public_tests(
            assertions,
            [("[2,7,11,15]\n9", "0 1")],
        )
        self.assertEqual(len(retained), 1)
        self.assertEqual(retained[0].name, "check_two_indices")
        self.assertFalse(records[1]["retained"])

        violations = evaluate_executable_assertions(
            retained,
            raw_input="[2,7,11,15]\n9",
            actual_output="0 0",
        )
        self.assertEqual(len(violations), 1)
        self.assertEqual(violations[0].property_type, "exec_assertion:check_two_indices")

        probe_json = json.dumps(
            {
                "corner_probes": [
                    {"name": "two_elements", "trigger": "minimal array", "input": "[3,3]\n6"}
                ],
                "scale_generator": "def build_scale_input() -> str:\n    arr = ','.join(['1']*50)\n    return f'[{arr}]\\n2'",
            }
        )
        probes = parse_contract_probes(probe_json, functional=False)
        self.assertEqual(len(probes), 2)
        self.assertEqual(probes[1].kind, "scale_stress")

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_decoupled_attribution_fixes_high_threshold_misclassification(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.spec_score_threshold = 90
            args.attribution_mode = "conservative"
            args.attribution_sas_threshold = 78
            args.attribution_spec_margin = 3
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)

            # Previously SAS=84 <= 87 with resolved initial 'ambiguity' was mislabeled spec_induced!
            trace = ProblemTrace(
                question_id="q_tle",
                question_title="Fast Sum",
                pipeline_mode="full",
                raw_problem="problem",
                initial_spec_score={"overall": 80, "ambiguities": ["minor wording"]},
                final_spec_score={"overall": 84, "issue_types": [], "requires_refine": False},
                spec_issue_types=["ambiguity"],
                residual_spec_issue_types=[],
                verifier_feedbacks=[{"passed": False, "error_type": "time_limit_exceeded"}],
            )
            pipeline._finalize_trace(trace)
            self.assertEqual(trace.failure_attribution, "implementation_induced")
            self.assertEqual(
                trace.failure_sub_attribution,
                "algorithmic_or_complexity_bottleneck",
            )

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_best_of_n_and_reopenable_contract_modes(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.pipeline_mode = "best_of_n"
            args.best_of_n_candidates = 3
            mock_adapter = mock_adapter_cls.return_value
            mock_adapter.model.model_repr = "fake-model"
            mock_adapter.generate.side_effect = [
                ("```python\nprint('wrong')\n```", {"prompt_tokens": 10, "completion_tokens": 5}),
                ("```python\nprint('0 1')\n```", {"prompt_tokens": 10, "completion_tokens": 5}),
                ("```python\nprint('0 1')\n```", {"prompt_tokens": 10, "completion_tokens": 5}),
            ]
            mock_adapter.extract_code.side_effect = (
                lambda s: s.replace("```python", "").replace("```", "").strip()
            )
            pipeline = DualLoopPipeline(args)
            problem = make_problem()

            with patch.object(
                pipeline,
                "_verify",
                side_effect=[
                    VerifierFeedback(passed=False, error_type="wrong_answer", field="Rules", message="wa", output="9 9"),
                    VerifierFeedback(passed=True, error_type="accepted", field="checkable_subset", message="ok"),
                    VerifierFeedback(passed=True, error_type="accepted", field="checkable_subset", message="ok"),
                ],
            ):
                trace = pipeline._run_problem(problem)

            self.assertTrue(trace.passed)
            self.assertEqual(trace.final_code, "print('0 1')")
            self.assertEqual(trace.token_usage["total_tokens"], 45)

            # Now verify budget-matched reopenable_full spends exact round_budget (1 spec + 2 code = 3 calls)
            args_reopen = self.make_args(tmpdir)
            args_reopen.pipeline_mode = "reopenable_full"
            args_reopen.repair_max_iters = 1
            args_reopen.repair_num_candidates = 3
            reopen_pipe = DualLoopPipeline(args_reopen)
            reopen_pipe.llm.generate.side_effect = [
                (json.dumps({"rules": [" indices must be 0-based "]}), {"prompt_tokens": 20, "completion_tokens": 8}),
                ("```python\nprint('still_bad')\n```", {"prompt_tokens": 20, "completion_tokens": 8}),
                ("```python\nprint('0 1')\n```", {"prompt_tokens": 20, "completion_tokens": 8}),
            ]
            reopen_pipe.llm.extract_code.side_effect = (
                lambda s: s.replace("```python", "").replace("```", "").strip()
            )
            seed_spec = StructuredSpec(task="Two sum", rules=["return indices"])
            with patch.object(
                reopen_pipe,
                "_verify",
                side_effect=[
                    VerifierFeedback(passed=False, error_type="wrong_answer", field="Rules", message="wa"),
                    VerifierFeedback(passed=False, error_type="wrong_answer", field="Rules", message="wa2"),
                    VerifierFeedback(passed=True, error_type="accepted", field="checkable_subset", message="ok"),
                ],
            ):
                mutated_spec, fixed_code, fb_trace, meta = reopen_pipe._repair_code_reopenable(
                    problem, seed_spec, "print('init')"
                )
            self.assertEqual(fixed_code, "print('0 1')")
            self.assertEqual(meta["summary"]["reopen_accepted"], 1)
            self.assertEqual(meta["summary"]["drifted_fields"], ["rules"])
            self.assertEqual(len(meta["spec_usages"]) + len(seed_spec._repair_usages), 3)

    def test_audit_pack_cohens_kappa_and_unittest_harness(self):
        from scripts.prepare_manual_audit_pack import compute_cohens_kappa
        from lcb_runner.evaluation.testing_util import run_test

        kappa_perfect = compute_cohens_kappa(
            ["solved", "spec_induced", "implementation_induced"],
            ["solved", "spec_induced", "implementation_induced"],
        )
        self.assertEqual(kappa_perfect, 1.0)

        sample = {
            "input_output": json.dumps(
                {
                    "inputs": [
                        "import unittest\nclass TestTask(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(task_func(2, 3), 5)\n"
                    ],
                    "outputs": ["OK"],
                    "fn_name": "__UNITTEST_HARNESS__",
                }
            )
        }
        res_ok, _ = run_test(sample, test="def task_func(a, b):\n    return a + b\n", debug=False, timeout=3)
        self.assertEqual(res_ok, [True])
        res_fail, meta_fail = run_test(sample, test="def task_func(a, b):\n    return a - b\n", debug=False, timeout=3)
        self.assertEqual(res_fail, [False])
        self.assertEqual(meta_fail["error_code"], -2)

    @patch("lcb_runner.dual_loop.pipeline.build_runner")
    @patch("lcb_runner.dual_loop.pipeline.resolve_language_model")
    def test_wavefront_dynamic_batching_coalesces_concurrent_problems(
        self, mock_resolve_model, mock_build_runner
    ):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.pipeline_mode = "baseline"
            args.wavefront_batch_size = 6
            args.batch_coalesce_ms = 30
            args.cwd_output_dir = os.path.join(tmpdir, "wave_out")

            mock_resolve_model.return_value = types.SimpleNamespace(
                model_style=LMStyle.CodeQwenInstruct,
                model_repr="fake-qwen",
            )
            batch_sizes: list[int] = []

            def fake_run_batch(prompts):
                batch_sizes.append(len(prompts))
                mock_runner.last_batch_token_stats = [
                    {"prompt_tokens": 20, "completion_tokens": 10, "token_source": "vllm_exact"}
                    for _ in prompts
                ]
                return [[f"```python\nprint({i})\n```"] for i in range(len(prompts))]

            mock_runner = mock_build_runner.return_value
            mock_runner.sampling_params = types.SimpleNamespace(temperature=0.2, max_tokens=512)
            mock_runner.run_batch.side_effect = fake_run_batch

            adapter = LLMAdapter(args)
            pipeline = DualLoopPipeline(args, llm=adapter)
            problems = [make_problem(f"q{i}") for i in range(6)]

            with patch.object(
                pipeline,
                "_verify",
                return_value=VerifierFeedback(
                    passed=True,
                    error_type="accepted",
                    field="checkable_subset",
                    message="ok",
                ),
            ), patch.object(
                pipeline,
                "_compute_metrics",
                return_value=[{"pass@1": 1.0}, {i: [[True]] for i in range(6)}, [[json.dumps({})] for _ in range(6)]],
            ):
                summary = pipeline.run(benchmark=problems)

            self.assertEqual(summary["num_problems"], 6)
            self.assertEqual(summary["pass_at_1"], 1.0)
            self.assertEqual(summary["average_total_tokens"], 30.0)
            # Coalescer packs concurrent requests so fewer than 6 separate GPU batches run
            self.assertGreater(max(batch_sizes), 1)
            self.assertEqual(sum(batch_sizes), 6)

    @patch("lcb_runner.dual_loop.pipeline.LLMAdapter")
    def test_per_problem_checkpoint_resume_skips_completed_problems(self, mock_adapter_cls):
        with tempfile.TemporaryDirectory() as tmpdir:
            args = self.make_args(tmpdir)
            args.pipeline_mode = "baseline"
            args.cwd_output_dir = os.path.join(tmpdir, "ckpt_run")
            mock_adapter_cls.return_value.model.model_repr = "fake-model"
            pipeline = DualLoopPipeline(args)
            problems = [make_problem("q1"), make_problem("q2"), make_problem("q3")]

            # Pre-seed q1 as already finished in traces_checkpoint.jsonl
            ckpt_path = pipeline._checkpoint_file_path()
            preseeded = ProblemTrace(
                question_id="q1",
                question_title="Two Sum",
                pipeline_mode="baseline",
                raw_problem="p1",
                code_initial="print('cached_q1')",
                final_code="print('cached_q1')",
                passed=True,
            )
            pipeline._append_checkpoint_trace(ckpt_path, preseeded)

            executed_qids: list[str] = []

            def fake_run_problem(prob):
                executed_qids.append(prob.question_id)
                return ProblemTrace(
                    question_id=prob.question_id,
                    question_title=prob.question_title,
                    pipeline_mode="baseline",
                    raw_problem=prob.question_content,
                    code_initial=f"print('{prob.question_id}')",
                    final_code=f"print('{prob.question_id}')",
                    passed=True,
                )

            with patch.object(pipeline, "_run_problem", side_effect=fake_run_problem), patch.object(
                pipeline,
                "_compute_metrics",
                return_value=[{"pass@1": 1.0}, {0: [[True]], 1: [[True]], 2: [[True]]}, [[json.dumps({})] for _ in range(3)]],
            ):
                summary = pipeline.run(benchmark=problems)

            self.assertEqual(executed_qids, ["q2", "q3"])
            self.assertEqual(summary["num_problems"], 3)
            with open(os.path.join(args.cwd_output_dir, "traces.json"), "r", encoding="utf-8") as f:
                saved_traces = json.load(f)
            self.assertEqual([t["question_id"] for t in saved_traces], ["q1", "q2", "q3"])
            self.assertEqual(saved_traces[0]["final_code"], "print('cached_q1')")

    def test_offline_pareto_slicer_and_r1_think_stripping(self):
        from scripts.slice_best_of_n_pareto import compute_pareto_rows_from_results

        # Verify DeepSeek-R1 <think> block with braces does not corrupt JSON extraction
        r1_spec_raw = '<think>\nLet me analyze {"dummy": 1} first.\n</think>\n{"task": "clean task", "rules": ["r1"]}'
        parsed_spec = StructuredSpec.from_llm_output(r1_spec_raw)
        self.assertTrue(parsed_spec.parse_ok)
        self.assertEqual(parsed_spec.task, "clean task")

        traces = [
            {
                "question_id": "q1",
                "effectiveness": {
                    "best_of_n": {
                        "candidates": [
                            {"candidate_index": 1, "code": "c_bad", "passed": False, "feedback_rank": [1, 0], "output_sig": "err", "total_tokens": 100},
                            {"candidate_index": 2, "code": "c_good", "passed": True, "feedback_rank": [0, 0], "output_sig": "__PUBLIC_PASSED__", "total_tokens": 120},
                            {"candidate_index": 3, "code": "c_good", "passed": True, "feedback_rank": [0, 0], "output_sig": "__PUBLIC_PASSED__", "total_tokens": 110},
                        ]
                    }
                },
            }
        ]
        lookup = {("q1", "c_bad"): False, ("q1", "c_good"): True}
        rows = compute_pareto_rows_from_results(traces, [1, 2, 3], lookup)
        self.assertEqual(rows[0]["final_pass_rate"], 0.0)
        self.assertEqual(rows[0]["average_total_tokens"], 100.0)
        self.assertEqual(rows[1]["final_pass_rate"], 1.0)
        self.assertEqual(rows[1]["average_total_tokens"], 220.0)
        self.assertEqual(rows[2]["average_total_tokens"], 330.0)

    def test_pipe_check_correctness_and_bigcodebench_tempdir_teardown(self):
        from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness

        # 1. Standard I/O end-to-end subprocess check_correctness via Pipe
        stdio_sample = {
            "input_output": json.dumps(
                {
                    "inputs": ["2 5\n"],
                    "outputs": ["7\n"],
                    "fn_name": None,
                }
            )
        }
        res_ok, _ = check_correctness(
            stdio_sample,
            "a, b = map(int, input().split())\nprint(a + b)\n",
            timeout=3,
            debug=False,
        )
        self.assertEqual(res_ok, [True])

        # 2. BigCodeBench unittest using os.getcwd() + tempfile + shutil.rmtree() in tearDown
        bcb_harness = """import os, shutil, tempfile, unittest
class TestCases(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
    def tearDown(self):
        shutil.rmtree(self.d)
    def test_file_write(self):
        cwd = os.getcwd()
        self.assertTrue(len(cwd) > 0)
        p = os.path.join(self.d, "out.txt")
        task_func(p, "hello")
        with open(p) as f:
            self.assertEqual(f.read(), "hello")
"""
        bcb_sample = {
            "input_output": json.dumps(
                {
                    "inputs": [bcb_harness],
                    "outputs": ["OK"],
                    "fn_name": "__UNITTEST_HARNESS__",
                }
            )
        }
        bcb_res, _ = check_correctness(
            bcb_sample,
            "def task_func(path, text):\n    with open(path, 'w') as f:\n        f.write(text)\n",
            timeout=4,
            debug=False,
        )
        self.assertEqual(bcb_res, [True])

    def test_vllm_runner_save_cache_and_token_cache_roundtrip(self):
        import importlib
        import sys
        from types import ModuleType, SimpleNamespace

        # Stub lcb_runner.runner.base_runner if optional third-party deps (e.g. attrs) are absent locally
        injected = {}
        try:
            from lcb_runner.runner.vllm_runner import VLLMRunner
        except ModuleNotFoundError:
            fake_base = ModuleType("lcb_runner.runner.base_runner")

            class _DummyBaseRunner:
                pass

            fake_base.BaseRunner = _DummyBaseRunner
            injected["lcb_runner.runner.base_runner"] = sys.modules.get("lcb_runner.runner.base_runner")
            sys.modules["lcb_runner.runner.base_runner"] = fake_base
            sys.modules.pop("lcb_runner.runner.vllm_runner", None)
            VLLMRunner = importlib.import_module("lcb_runner.runner.vllm_runner").VLLMRunner

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                cache_path = os.path.join(tmpdir, "cache", "vllm_cache.json")
                runner = VLLMRunner.__new__(VLLMRunner)
                runner.args = SimpleNamespace(use_cache=True, n=1)
                runner.cache_path = cache_path
                runner.cache = {}
                runner.token_cache = {}
                runner._cache_dirty = False
                runner.last_batch_token_stats = []
                runner.sampling_params = SimpleNamespace(n=1, temperature=0.0)

                class FakeLLM:
                    def __init__(self):
                        self.calls = 0

                    def generate(self, prompts, sampling_params):
                        self.calls += 1
                        outs = []
                        for p in prompts:
                            outs.append(
                                SimpleNamespace(
                                    prompt_token_ids=[1, 2, 3, 4],
                                    outputs=[SimpleNamespace(text=f"ans:{p}", token_ids=[10, 11, 12])],
                                )
                            )
                        return outs

                runner.llm = FakeLLM()
                out1 = runner.run_batch(["hello"])
                self.assertEqual(out1, [["ans:hello"]])
                self.assertEqual(runner.llm.calls, 1)
                self.assertEqual(runner.last_batch_token_stats[0]["prompt_tokens"], 4)
                self.assertEqual(runner.last_batch_token_stats[0]["completion_tokens"], 3)

                # save_cache writes both main cache and .tokens.json atomically
                runner.save_cache()
                self.assertTrue(os.path.exists(cache_path))
                self.assertTrue(os.path.exists(f"{cache_path}.tokens.json"))
                self.assertFalse(runner._cache_dirty)

                # Second deterministic call hits cache without invoking llm.generate
                out2 = runner.run_batch(["hello"])
                self.assertEqual(out2, [["ans:hello"]])
                self.assertEqual(runner.llm.calls, 1)
                self.assertEqual(runner.last_batch_token_stats[0]["total_tokens"], 7)

                # Stochastic call (temperature > 0) bypasses cache
                runner.sampling_params.temperature = 0.6
                out3 = runner.run_batch(["hello"])
                self.assertEqual(out3, [["ans:hello"]])
                self.assertEqual(runner.llm.calls, 2)
        finally:
            for mod_name, prev in injected.items():
                if prev is None:
                    sys.modules.pop(mod_name, None)
                else:
                    sys.modules[mod_name] = prev
                sys.modules.pop("lcb_runner.runner.vllm_runner", None)

    def test_load_local_hf_dataset_fallback_without_version_tag(self):
        import importlib
        import sys
        from types import ModuleType

        calls = []

        def fake_load_from_disk(path):
            calls.append(("load_from_disk", path))
            raise ValueError("Feature type mismatch")

        def fake_load_dataset(*args, **kwargs):
            calls.append(("load_dataset", args, kwargs))
            if "version_tag" in kwargs:
                raise ValueError("BuilderConfig ArrowConfig doesn't have a 'version_tag' key.")
            return [{"question_id": "mbpp_1"}]

        fake_datasets = ModuleType("datasets")
        fake_datasets.load_from_disk = fake_load_from_disk
        fake_datasets.load_dataset = fake_load_dataset

        prev_datasets = sys.modules.get("datasets")
        prev_cg = sys.modules.get("lcb_runner.benchmarks.code_generation")
        sys.modules["datasets"] = fake_datasets
        sys.modules.pop("lcb_runner.benchmarks.code_generation", None)
        try:
            cg = importlib.import_module("lcb_runner.benchmarks.code_generation")
            with tempfile.TemporaryDirectory() as tmpdir:
                rows = cg._load_local_hf_dataset(tmpdir, release_version="release_v6")
            self.assertEqual(rows, [{"question_id": "mbpp_1"}])
            self.assertTrue(any(c[0] == "load_dataset" and "version_tag" not in c[2] for c in calls))
        finally:
            if prev_datasets is None:
                sys.modules.pop("datasets", None)
            else:
                sys.modules["datasets"] = prev_datasets
            if prev_cg is None:
                sys.modules.pop("lcb_runner.benchmarks.code_generation", None)
            else:
                sys.modules["lcb_runner.benchmarks.code_generation"] = prev_cg

    def test_prepare_mbpp_plus_supports_evalplus_and_legacy_schemas(self):
        import importlib.util
        import sys
        from types import ModuleType, SimpleNamespace

        prev_datasets = sys.modules.get("datasets")
        replaced_datasets = prev_datasets is None or not hasattr(prev_datasets, "Dataset")
        if replaced_datasets:
            fake_datasets = ModuleType("datasets")
            fake_datasets.Dataset = object
            fake_datasets.DatasetDict = dict
            sys.modules["datasets"] = fake_datasets

        spec = importlib.util.spec_from_file_location(
            "prepare_mbpp_plus_dataset_mod",
            os.path.join(os.path.dirname(__file__), "..", "scripts", "prepare_mbpp_plus_dataset.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
            args = SimpleNamespace(
                max_public_tests=2,
                max_private_tests=8,
                max_case_json_chars=20000,
                max_int_digits=10000,
            )

            # 1. EvalPlus get_mbpp_plus() schema (base_input / plus_input / entry_point)
            evalplus_task = {
                "task_id": "Mbpp/2",
                "prompt": '"""\nWrite a function to find shared elements.\nassert similar_elements((3, 4), (4, 5)) == [4]\n"""',
                "entry_point": "similar_elements",
                "canonical_solution": "def similar_elements(a, b):\n    return sorted(set(a) & set(b))\n",
                "base_input": [[[3, 4], [4, 5]], [[1, 2], [2, 3]], [[7], [7, 8]]],
                "plus_input": [[[9, 10], [10, 11]]],
            }
            row_ep = mod._task_to_lcb_row("Mbpp/2", evalplus_task, args)
            pub_ep = json.loads(row_ep["public_test_cases"])
            priv_ep = json.loads(row_ep["private_test_cases"])
            self.assertEqual(len(pub_ep), 2)
            self.assertEqual(len(priv_ep), 2)
            self.assertEqual(pub_ep[0]["output"], "[4]")

            # 2. Legacy raw MBPP schema (test_list / code)
            legacy_task = {
                "task_id": "10",
                "text": "Return sum of two numbers.",
                "code": "def add_two(a, b):\n    return a + b\n",
                "test_list": ["assert add_two(1, 2) == 3", "assert add_two(4, 5) == 9"],
                "challenge_test_list": ["assert add_two(10, 20) == 30"],
            }
            row_leg = mod._task_to_lcb_row("10", legacy_task, args)
            pub_leg = json.loads(row_leg["public_test_cases"])
            priv_leg = json.loads(row_leg["private_test_cases"])
            self.assertEqual(len(pub_leg), 2)
            self.assertEqual(len(priv_leg), 1)
            self.assertEqual(pub_leg[0]["output"], "3")
        finally:
            if replaced_datasets:
                if prev_datasets is None:
                    sys.modules.pop("datasets", None)
                else:
                    sys.modules["datasets"] = prev_datasets


if __name__ == "__main__":
    unittest.main()
