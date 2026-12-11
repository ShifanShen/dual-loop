import ast
import json
import multiprocessing
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from lcb_runner.dual_loop.spec import StructuredSpec

if TYPE_CHECKING:
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem


OBSERVATION_SENTINEL = "__CONTRACT_PROBE_OBSERVATION_SENTINEL__"

_FORBIDDEN_AST_MODULES = {
    "os",
    "sys",
    "subprocess",
    "socket",
    "shutil",
    "pathlib",
    "urllib",
    "http",
    "multiprocessing",
    "threading",
    "ctypes",
    "signal",
    "resource",
    " tempfile",
    "tempfile",
    " inspect",
    "inspect",
    "builtins",
    "importlib",
}

_FORBIDDEN_AST_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "globals",
    "locals",
    "getattr",
    "setattr",
    "delattr",
}


@dataclass
class PropertyClause:
    property_type: str
    description: str
    source_field: str
    parameters: dict[str, Any] = field(default_factory=dict)
    executable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PropertyFeedback:
    property_type: str
    source_field: str
    message: str
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ExecutableAssertion:
    name: str
    code: str
    description: str = ""
    validated_on_public: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ContractProbe:
    name: str
    kind: str  # "corner" or "scale_stress"
    input_text: str
    trigger: str = ""

    def to_dict(self) -> dict[str, Any]:
        preview = self.input_text
        if len(preview) > 300:
            preview = preview[:300] + f"... [len={len(self.input_text)}]"
        return {
            "name": self.name,
            "kind": self.kind,
            "trigger": self.trigger,
            "input_preview": preview,
            "input_chars": len(self.input_text),
        }


def compile_property_clauses(spec: StructuredSpec) -> list[PropertyClause]:
    clauses: list[PropertyClause] = []
    seen: set[str] = set()
    sources = [
        ("checkable_properties", spec.checkable_properties),
        ("rules", spec.rules),
        ("outputs", spec.outputs),
        ("constraints", spec.constraints),
        ("edge_cases", spec.edge_cases),
    ]
    for source_field, items in sources:
        for item in items:
            for clause in _clauses_from_text(item, source_field):
                signature = json.dumps(
                    {
                        "property_type": clause.property_type,
                        "description": clause.description,
                        "source_field": clause.source_field,
                        "parameters": clause.parameters,
                    },
                    ensure_ascii=True,
                    sort_keys=True,
                )
                if signature in seen:
                    continue
                seen.add(signature)
                clauses.append(clause)
    return clauses


def evaluate_property_clauses(
    clauses: list[PropertyClause],
    *,
    actual_output: str,
    expected_output: str,
    raw_input: str = "",
) -> list[PropertyFeedback]:
    feedbacks: list[PropertyFeedback] = []
    for clause in clauses:
        feedback = _evaluate_clause(
            clause,
            actual_output=actual_output,
            expected_output=expected_output,
            raw_input=raw_input,
        )
        if feedback is not None:
            feedbacks.append(feedback)
    return feedbacks


def evaluate_reference_free_clauses(
    clauses: list[PropertyClause],
    *,
    actual_output: str,
    raw_input: str = "",
) -> list[PropertyFeedback]:
    """Evaluate Tier-1 clauses that do not require ground-truth expected_output."""
    feedbacks: list[PropertyFeedback] = []
    for clause in clauses:
        feedback = _evaluate_clause_reference_free(
            clause,
            actual_output=actual_output,
            raw_input=raw_input,
        )
        if feedback is not None:
            feedbacks.append(feedback)
    return feedbacks


def render_property_feedback(feedbacks: list[PropertyFeedback]) -> str:
    if not feedbacks:
        return "None."
    lines: list[str] = []
    for feedback in feedbacks:
        lines.append(f"- {feedback.property_type}: {feedback.message}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tier-2: Sandboxed Python Post-Condition Assertions + Public Validation Gate
# ---------------------------------------------------------------------------


def is_safe_python_snippet(code: str) -> tuple[bool, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax_error:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0].strip()
                if root_mod in _FORBIDDEN_AST_MODULES:
                    return False, f"forbidden_import:{root_mod}"
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0].strip()
            if root_mod in _FORBIDDEN_AST_MODULES:
                return False, f"forbidden_import_from:{root_mod}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_AST_CALLS:
                return False, f"forbidden_call:{node.func.id}"
            if isinstance(node.func, ast.Attribute) and node.func.attr in {
                "system",
                "popen",
                "Popen",
                "run",
                "check_output",
                "rmtree",
                "unlink",
                "remove",
            }:
                return False, f"forbidden_attr_call:{node.func.attr}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return False, f"forbidden_dunder_attr:{node.attr}"
    return True, "ok"


def _extract_code_blocks(raw_output: str) -> list[str]:
    fenced = re.findall(r"```(?:python)?\s*([\s\S]*?)```", raw_output or "")
    if fenced:
        return [block.strip() for block in fenced if block.strip()]
    stripped = (raw_output or "").strip()
    return [stripped] if "def check_" in stripped else []


def parse_executable_assertions(
    raw_output: str,
    *,
    max_assertions: int = 4,
) -> list[ExecutableAssertion]:
    blocks = _extract_code_blocks(raw_output)
    assertions: list[ExecutableAssertion] = []
    seen_names: set[str] = set()

    for block in blocks:
        safe, _ = is_safe_python_snippet(block)
        if not safe:
            continue
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue

        top_imports: list[str] = []
        helpers: list[str] = []
        check_defs: list[ast.FunctionDef] = []
        for stmt in tree.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                segment = ast.get_source_segment(block, stmt)
                if segment:
                    top_imports.append(segment)
            elif isinstance(stmt, ast.FunctionDef):
                if stmt.name.startswith("check_"):
                    check_defs.append(stmt)
                else:
                    segment = ast.get_source_segment(block, stmt)
                    if segment:
                        helpers.append(segment)

        header = "\n".join([*top_imports, *helpers]).strip()
        for fn_node in check_defs:
            if fn_node.name in seen_names:
                continue
            fn_src = ast.get_source_segment(block, fn_node)
            if not fn_src:
                continue
            full_code = f"{header}\n\n{fn_src}".strip() if header else fn_src.strip()
            safe_fn, _ = is_safe_python_snippet(full_code)
            if not safe_fn:
                continue
            doc = ast.get_docstring(fn_node) or fn_node.name.replace("check_", "").replace("_", " ")
            seen_names.add(fn_node.name)
            assertions.append(
                ExecutableAssertion(
                    name=fn_node.name,
                    code=full_code,
                    description=doc.strip(),
                    validated_on_public=False,
                )
            )
            if len(assertions) >= max_assertions:
                return assertions
    return assertions


def _get_oracle_mp_context():
    import sys as _sys

    if hasattr(multiprocessing, "get_context"):
        if _sys.platform.startswith("linux"):
            for method in ("forkserver", "spawn"):
                try:
                    return multiprocessing.get_context(method)
                except ValueError:
                    continue
        try:
            return multiprocessing.get_context("spawn")
        except ValueError:
            pass
    return multiprocessing


def _assertion_worker(
    code: str,
    fn_name: str,
    raw_input: str,
    actual_output: str,
    send_conn: Any,
) -> None:
    try:
        namespace: dict[str, Any] = {}
        exec(code, namespace)  # noqa: S102 - AST-validated inside isolated child process
        fn = namespace.get(fn_name)
        if not callable(fn):
            send_conn.send(("abstain", "missing_callable"))
            return
        verdict = fn(raw_input, actual_output)
        if isinstance(verdict, tuple) and len(verdict) >= 2:
            ok = bool(verdict[0])
            msg = str(verdict[1] or "").strip()
        elif isinstance(verdict, bool):
            ok = verdict
            msg = "" if ok else f"{fn_name} returned False"
        else:
            send_conn.send(("abstain", "invalid_return_type"))
            return
        if ok:
            send_conn.send(("pass", ""))
        else:
            send_conn.send(("violated", msg or f"violated post-condition {fn_name}"))
    except AssertionError as exc:
        send_conn.send(("violated", str(exc) or f"assertion failed in {fn_name}"))
    except Exception as exc:
        send_conn.send(("abstain", f"exception:{type(exc).__name__}"))
    finally:
        try:
            send_conn.close()
        except Exception:
            pass


def run_executable_assertion(
    assertion: ExecutableAssertion,
    *,
    raw_input: str,
    actual_output: str,
    timeout_sec: float = 1.5,
) -> tuple[str, str]:
    safe, reason = is_safe_python_snippet(assertion.code)
    if not safe:
        return "abstain", reason
    ctx = _get_oracle_mp_context()
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_assertion_worker,
        args=(assertion.code, assertion.name, raw_input, actual_output, send_conn),
    )
    try:
        proc.start()
        send_conn.close()
        proc.join(timeout=timeout_sec)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=0.5)
            return "abstain", "assertion_timeout"
        if recv_conn.poll(0.05):
            return recv_conn.recv()
        return "abstain", f"worker_exit_{proc.exitcode}"
    except Exception as exc:
        return "abstain", f"ipc_error:{type(exc).__name__}"
    finally:
        for handle in (recv_conn, send_conn):
            try:
                handle.close()
            except Exception:
                pass
        try:
            proc.close()
        except Exception:
            pass


def validate_assertions_on_public_tests(
    assertions: list[ExecutableAssertion],
    public_examples: list[tuple[str, str]],
    *,
    timeout_sec: float = 1.5,
) -> tuple[list[ExecutableAssertion], list[dict[str, Any]]]:
    """Zero-false-positive gate: retain only assertions that pass every public example."""
    retained: list[ExecutableAssertion] = []
    validation_records: list[dict[str, Any]] = []

    for assertion in assertions:
        passed_all = True
        reject_reason = ""
        for example_idx, (inp, expected_out) in enumerate(public_examples, start=1):
            status, detail = run_executable_assertion(
                assertion,
                raw_input=str(inp),
                actual_output=str(expected_out),
                timeout_sec=timeout_sec,
            )
            if status != "pass":
                passed_all = False
                reject_reason = f"example_{example_idx}_{status}:{detail}"
                break
        if passed_all:
            validated = ExecutableAssertion(
                name=assertion.name,
                code=assertion.code,
                description=assertion.description,
                validated_on_public=True,
            )
            retained.append(validated)
            validation_records.append(
                {
                    "name": assertion.name,
                    "retained": True,
                    "checked_public_examples": len(public_examples),
                    "reason": "passed_all_public_examples",
                }
            )
        else:
            validation_records.append(
                {
                    "name": assertion.name,
                    "retained": False,
                    "checked_public_examples": len(public_examples),
                    "reason": reject_reason,
                }
            )
    return retained, validation_records


def evaluate_executable_assertions(
    assertions: list[ExecutableAssertion],
    *,
    raw_input: str,
    actual_output: str,
    timeout_sec: float = 1.5,
) -> list[PropertyFeedback]:
    feedbacks: list[PropertyFeedback] = []
    for assertion in assertions:
        status, detail = run_executable_assertion(
            assertion,
            raw_input=raw_input,
            actual_output=actual_output,
            timeout_sec=timeout_sec,
        )
        if status == "violated":
            feedbacks.append(
                PropertyFeedback(
                    property_type=f"exec_assertion:{assertion.name}",
                    source_field="checkable_properties",
                    message=detail or f"violated contract post-condition `{assertion.name}`",
                    evidence={
                        "assertion_name": assertion.name,
                        "description": assertion.description,
                        "actual_output_preview": (actual_output or "").strip()[:200],
                    },
                )
            )
    return feedbacks


# ---------------------------------------------------------------------------
# Tier-2: Contract-Driven Corner & Scale Stress Probes
# ---------------------------------------------------------------------------


def _scale_generator_worker(code: str, max_chars: int, send_conn: Any) -> None:
    try:
        namespace: dict[str, Any] = {}
        exec(code, namespace)  # noqa: S102 - AST-validated inside isolated child process
        fn = namespace.get("build_scale_input")
        if not callable(fn):
            send_conn.send(("", "missing_build_scale_input"))
            return
        generated = fn()
        if not isinstance(generated, str) or not generated.strip():
            send_conn.send(("", "empty_scale_input"))
            return
        if len(generated) > max_chars:
            send_conn.send(("", "oversized_scale_input"))
            return
        send_conn.send((generated.rstrip("\n"), "ok"))
    except Exception as exc:
        send_conn.send(("", f"exception:{type(exc).__name__}"))
    finally:
        try:
            send_conn.close()
        except Exception:
            pass


def materialize_scale_generator(
    generator_code: str,
    *,
    timeout_sec: float = 1.5,
    max_chars: int = 250_000,
) -> tuple[str, str]:
    cleaned = (generator_code or "").strip()
    if not cleaned or "def build_scale_input" not in cleaned:
        return "", "no_generator"
    safe, reason = is_safe_python_snippet(cleaned)
    if not safe:
        return "", reason
    ctx = _get_oracle_mp_context()
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_scale_generator_worker,
        args=(cleaned, max_chars, send_conn),
    )
    try:
        proc.start()
        send_conn.close()
        proc.join(timeout=timeout_sec)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=0.5)
            return "", "generator_timeout"
        if recv_conn.poll(0.05):
            return recv_conn.recv()
        return "", f"worker_exit_{proc.exitcode}"
    except Exception as exc:
        return "", f"ipc_error:{type(exc).__name__}"
    finally:
        for handle in (recv_conn, send_conn):
            try:
                handle.close()
            except Exception:
                pass
        try:
            proc.close()
        except Exception:
            pass


def _extract_json_dict(raw_output: str) -> dict[str, Any]:
    text = (raw_output or "").strip()
    fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text)
    candidates = [*fenced]
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return {}


def parse_contract_probes(
    raw_output: str,
    *,
    functional: bool,
    max_corner_probes: int = 3,
) -> list[ContractProbe]:
    payload = _extract_json_dict(raw_output)
    if not payload:
        return []

    probes: list[ContractProbe] = []
    seen_inputs: set[str] = set()
    raw_corners = payload.get("corner_probes") or []
    if isinstance(raw_corners, list):
        for idx, item in enumerate(raw_corners):
            if not isinstance(item, dict):
                continue
            raw_inp = item.get("input")
            if raw_inp is None:
                continue
            if functional:
                if isinstance(raw_inp, str):
                    try:
                        parsed_args = json.loads(raw_inp)
                    except json.JSONDecodeError:
                        continue
                else:
                    parsed_args = raw_inp
                if not isinstance(parsed_args, list):
                    continue
                normalized_inp = json.dumps(parsed_args, ensure_ascii=True)
            else:
                if not isinstance(raw_inp, str):
                    continue
                normalized_inp = raw_inp.strip("\n")
            if not normalized_inp or len(normalized_inp) > 20_000 or normalized_inp in seen_inputs:
                continue
            seen_inputs.add(normalized_inp)
            probes.append(
                ContractProbe(
                    name=str(item.get("name") or f"corner_{idx + 1}"),
                    kind="corner",
                    input_text=normalized_inp,
                    trigger=str(item.get("trigger") or ""),
                )
            )
            if len(probes) >= max_corner_probes:
                break

    scale_code = str(payload.get("scale_generator") or "").strip()
    if scale_code:
        scale_inp, status = materialize_scale_generator(scale_code)
        if status == "ok" and scale_inp and scale_inp not in seen_inputs:
            valid_functional = True
            if functional:
                try:
                    valid_functional = isinstance(json.loads(scale_inp), list)
                except json.JSONDecodeError:
                    valid_functional = False
            if valid_functional:
                probes.append(
                    ContractProbe(
                        name="scale_stress_max_n",
                        kind="scale_stress",
                        input_text=scale_inp,
                        trigger="asymptotic_complexity_stress",
                    )
                )
    return probes


def evaluate_candidate_on_probes(
    problem: "CodeGenerationProblem",
    code: str,
    probes: list[ContractProbe],
    *,
    clauses: list[PropertyClause] | None = None,
    executable_assertions: list[ExecutableAssertion] | None = None,
    timeout: int = 3,
) -> list[PropertyFeedback]:
    """Run candidate on synthesized boundary/scale probes without ground-truth outputs."""
    if not code or not probes:
        return []

    from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness

    func_name = (problem.metadata or {}).get("func_name", None)
    sentinel_expected = json.dumps(OBSERVATION_SENTINEL) if func_name else OBSERVATION_SENTINEL
    feedbacks: list[PropertyFeedback] = []

    for probe in probes:
        sample = {
            "input_output": json.dumps(
                {
                    "inputs": [probe.input_text],
                    "outputs": [sentinel_expected],
                    "fn_name": func_name,
                }
            )
        }
        try:
            _, metadata = check_correctness(sample, code, timeout=timeout, debug=False)
        except Exception as exc:
            metadata = {"error_code": -5, "error_message": repr(exc)}

        if not isinstance(metadata, dict):
            continue

        error_code = metadata.get("error_code")
        error_msg = str(metadata.get("error_message", "") or "")
        if error_code == -3:
            feedbacks.append(
                PropertyFeedback(
                    property_type="probe_time_limit_exceeded",
                    source_field="complexity_bounds",
                    message=(
                        f"candidate timed out (>{timeout}s) on contract {probe.kind} probe `{probe.name}`"
                    ),
                    evidence={"probe": probe.to_dict(), "error_message": error_msg[:200]},
                )
            )
            continue
        if error_code in {-4, -5}:
            feedbacks.append(
                PropertyFeedback(
                    property_type="probe_runtime_error",
                    source_field="edge_cases",
                    message=(
                        f"candidate crashed on contract {probe.kind} probe `{probe.name}`: {error_msg[:140]}"
                    ),
                    evidence={"probe": probe.to_dict(), "error_message": error_msg[:200]},
                )
            )
            continue

        observed_output = str(metadata.get("output", "") or "")
        if clauses:
            for rf_fb in evaluate_reference_free_clauses(
                clauses,
                actual_output=observed_output,
                raw_input=probe.input_text,
            ):
                feedbacks.append(
                    PropertyFeedback(
                        property_type=f"probe_{rf_fb.property_type}",
                        source_field=rf_fb.source_field,
                        message=f"on probe `{probe.name}`: {rf_fb.message}",
                        evidence={**rf_fb.evidence, "probe": probe.to_dict()},
                    )
                )
        if executable_assertions:
            for exec_fb in evaluate_executable_assertions(
                executable_assertions,
                raw_input=probe.input_text,
                actual_output=observed_output,
            ):
                feedbacks.append(
                    PropertyFeedback(
                        property_type=exec_fb.property_type,
                        source_field=exec_fb.source_field,
                        message=f"on probe `{probe.name}`: {exec_fb.message}",
                        evidence={**exec_fb.evidence, "probe": probe.to_dict()},
                    )
                )
    return feedbacks


# ---------------------------------------------------------------------------
# Tier-1 Deterministic Clause Extraction & Evaluation
# ---------------------------------------------------------------------------


def _clauses_from_text(text: str, source_field: str) -> list[PropertyClause]:
    lowered = text.lower()
    clauses: list[PropertyClause] = []
    output_protocol_context = source_field in {"outputs", "checkable_properties", "rules"} or _contains_any(
        lowered,
        ("output", "print", "return"),
    )

    if _contains_any(
        lowered,
        (
            "ascending order",
            "sorted ascending",
            "sorted in ascending",
            "nondecreasing",
            "in increasing order",
        ),
    ):
        clauses.append(
            PropertyClause(
                property_type="sorted_order",
                description=text,
                source_field=source_field,
                parameters={"order": "ascending"},
            )
        )

    if _contains_any(
        lowered,
        (
            "descending order",
            "sorted descending",
            "sorted in descending",
            "nonincreasing",
            "in decreasing order",
        ),
    ):
        clauses.append(
            PropertyClause(
                property_type="sorted_order",
                description=text,
                source_field=source_field,
                parameters={"order": "descending"},
            )
        )

    if _contains_any(
        lowered,
        (
            "same multiset",
            "same elements",
            "same integers",
            "same characters",
            "same values",
            "contains exactly the same",
            "permutation of the input",
        ),
    ):
        clauses.append(
            PropertyClause(
                property_type="same_multiset",
                description=text,
                source_field=source_field,
            )
        )

    if _contains_any(
        lowered,
        (
            "same length",
            "length equals input length",
            "output length equals input length",
            "output length must equal input length",
        ),
    ):
        clauses.append(
            PropertyClause(
                property_type="same_length",
                description=text,
                source_field=source_field,
            )
        )

    if output_protocol_context and _contains_any(
        lowered,
        (
            "distinct elements",
            "distinct integers",
            "pairwise distinct",
            "all elements in the output are distinct",
            "no duplicate elements in output",
        ),
    ):
        clauses.append(
            PropertyClause(
                property_type="distinct_output",
                description=text,
                source_field=source_field,
            )
        )

    if _contains_any(
        lowered,
        (
            'output "yes"',
            'output "no"',
            "output 'yes'",
            "output 'no'",
            "output yes",
            "output no",
            "yes or no",
        ),
    ):
        clauses.append(
            PropertyClause(
                property_type="yes_no_output",
                description=text,
                source_field=source_field,
            )
        )

    if output_protocol_context and _contains_any(
        lowered,
        (
            'output "true"',
            'output "false"',
            "output 'true'",
            "output 'false'",
            "true or false",
            "boolean output",
            "return true",
            "return false",
        ),
    ):
        clauses.append(
            PropertyClause(
                property_type="boolean_output",
                description=text,
                source_field=source_field,
            )
        )

    if output_protocol_context and _contains_any(
        lowered,
        (
            "output an integer",
            "output a single integer",
            "print an integer",
            "print a single integer",
            "return an integer",
            "return a single integer",
            "single integer",
            "output the number",
            "return the number",
            "number of",
            "count of",
        ),
    ):
        clauses.append(
            PropertyClause(
                property_type="numeric_output",
                description=text,
                source_field=source_field,
            )
        )

    if output_protocol_context and _contains_any(
        lowered,
        (
            "non-negative",
            "nonnegative",
            "at least 0",
            "greater than or equal to 0",
        ),
    ):
        clauses.append(
            PropertyClause(
                property_type="non_negative_output",
                description=text,
                source_field=source_field,
            )
        )

    modulo = _extract_modulus(lowered) if output_protocol_context else None
    if modulo is not None:
        clauses.append(
            PropertyClause(
                property_type="modulo_output",
                description=text,
                source_field=source_field,
                parameters={"mod": modulo},
            )
        )

    return clauses


def _evaluate_clause_reference_free(
    clause: PropertyClause,
    *,
    actual_output: str,
    raw_input: str = "",
) -> PropertyFeedback | None:
    property_type = clause.property_type
    if property_type == "sorted_order":
        actual_values = _coerce_numeric_sequence(_parse_sequence(actual_output))
        if len(actual_values) < 2:
            return None
        order = clause.parameters.get("order", "ascending")
        ok = (
            all(actual_values[i] <= actual_values[i + 1] for i in range(len(actual_values) - 1))
            if order == "ascending"
            else all(actual_values[i] >= actual_values[i + 1] for i in range(len(actual_values) - 1))
        )
        if ok:
            return None
        return PropertyFeedback(
            property_type=property_type,
            source_field=clause.source_field,
            message=f"output is not sorted in {order} order",
            evidence={"actual_output": actual_output.strip()[:200]},
        )

    if property_type == "distinct_output":
        seq = _parse_sequence(actual_output)
        if len(seq) < 2:
            return None
        if len(seq) == len(set(seq)):
            return None
        return PropertyFeedback(
            property_type=property_type,
            source_field=clause.source_field,
            message="output contains duplicate values where distinct elements are required",
            evidence={"actual_output": actual_output.strip()[:200]},
        )

    if property_type == "yes_no_output":
        tokens = _tokenize_scalars(actual_output)
        if not tokens:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output is empty but should contain YES/NO token(s)",
                evidence={"actual_output": actual_output.strip()},
            )
        invalid_tokens = [token for token in tokens if str(token).upper() not in {"YES", "NO"}]
        if invalid_tokens:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output contains token(s) other than YES or NO",
                evidence={"invalid_tokens": invalid_tokens[:20]},
            )
        return None

    if property_type == "numeric_output":
        actual_tokens = _tokenize_scalars(actual_output)
        if not actual_tokens:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output is empty but expected numeric token(s)",
                evidence={},
            )
        actual_numbers = _numeric_tokens(actual_tokens)
        if len(actual_numbers) != len(actual_tokens):
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output contains non-numeric token(s) where numeric output is expected",
                evidence={"actual_tokens": actual_tokens[:20]},
            )
        return None

    if property_type == "modulo_output":
        actual_tokens = _tokenize_scalars(actual_output)
        actual_numbers = _numeric_tokens(actual_tokens)
        if not actual_numbers or len(actual_numbers) != len(actual_tokens):
            return None
        mod = int(clause.parameters.get("mod", 1000000007) or 1000000007)
        out_of_range = [val for val in actual_numbers if val < -1 or val >= mod]
        if out_of_range:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message=f"output contains value(s) outside modulo range for mod={mod}",
                evidence={"out_of_range_values": out_of_range[:20], "mod": mod},
            )
        return None

    return None


def _evaluate_clause(
    clause: PropertyClause,
    *,
    actual_output: str,
    expected_output: str,
    raw_input: str = "",
) -> PropertyFeedback | None:
    property_type = clause.property_type
    if property_type == "sorted_order":
        actual_values = _coerce_numeric_sequence(_parse_sequence(actual_output))
        if len(actual_values) < 2:
            return None
        order = clause.parameters.get("order", "ascending")
        if order == "ascending":
            ok = all(actual_values[idx] <= actual_values[idx + 1] for idx in range(len(actual_values) - 1))
        else:
            ok = all(actual_values[idx] >= actual_values[idx + 1] for idx in range(len(actual_values) - 1))
        if ok:
            return None
        return PropertyFeedback(
            property_type=property_type,
            source_field=clause.source_field,
            message=f"output is not sorted in {order} order",
            evidence={"actual_output": actual_output.strip()},
        )

    if property_type == "distinct_output":
        expected_seq = _parse_sequence(expected_output)
        if len(expected_seq) >= 2 and len(expected_seq) != len(set(expected_seq)):
            return None
        actual_seq = _parse_sequence(actual_output)
        if len(actual_seq) < 2 or len(actual_seq) == len(set(actual_seq)):
            return None
        return PropertyFeedback(
            property_type=property_type,
            source_field=clause.source_field,
            message="output contains duplicate elements where distinct values are required",
            evidence={"actual_output": actual_output.strip()[:200]},
        )

    if property_type == "same_length":
        actual_tokens = _tokenize_scalars(actual_output)
        expected_tokens = _tokenize_scalars(expected_output)
        if not actual_tokens or not expected_tokens:
            return None
        if len(actual_tokens) == len(expected_tokens):
            return None
        return PropertyFeedback(
            property_type=property_type,
            source_field=clause.source_field,
            message="output length differs from the expected answer",
            evidence={
                "actual_length": len(actual_tokens),
                "expected_length": len(expected_tokens),
            },
        )

    if property_type == "same_multiset":
        actual_tokens = _tokenize_scalars(actual_output)
        expected_tokens = _tokenize_scalars(expected_output)
        if not actual_tokens or not expected_tokens:
            return None
        if Counter(actual_tokens) == Counter(expected_tokens):
            return None
        return PropertyFeedback(
            property_type=property_type,
            source_field=clause.source_field,
            message="output does not preserve the expected multiset of values",
            evidence={
                "actual_tokens": actual_tokens[:20],
                "expected_tokens": expected_tokens[:20],
            },
        )

    if property_type == "yes_no_output":
        tokens = _tokenize_scalars(actual_output)
        expected_tokens = _tokenize_scalars(expected_output)
        if not tokens:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output is empty but should contain YES/NO token(s)",
                evidence={"actual_output": actual_output.strip()},
            )
        invalid_tokens = [token for token in tokens if str(token).upper() not in {"YES", "NO"}]
        if invalid_tokens:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output contains token(s) other than YES or NO",
                evidence={"invalid_tokens": invalid_tokens[:20]},
            )
        expected_yes_no_tokens = [
            token for token in expected_tokens if str(token).upper() in {"YES", "NO"}
        ]
        if expected_yes_no_tokens and len(tokens) != len(expected_yes_no_tokens):
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="number of YES/NO outputs differs from the expected answer",
                evidence={
                    "actual_count": len(tokens),
                    "expected_count": len(expected_yes_no_tokens),
                },
            )
        if not expected_yes_no_tokens or len(tokens) == len(expected_yes_no_tokens):
            return None
        return PropertyFeedback(
            property_type=property_type,
            source_field=clause.source_field,
            message="output does not satisfy the YES/NO protocol",
            evidence={"actual_output": actual_output.strip()},
        )

    if property_type == "boolean_output":
        tokens = _tokenize_scalars(actual_output)
        expected_tokens = _tokenize_scalars(expected_output)
        expected_bool_tokens = [
            token for token in expected_tokens if str(token).lower() in {"true", "false"}
        ]
        if not expected_bool_tokens:
            return None
        if not tokens:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output is empty but should contain boolean token(s)",
                evidence={"actual_output": actual_output.strip()},
            )
        invalid_tokens = [
            token for token in tokens if str(token).lower() not in {"true", "false"}
        ]
        if invalid_tokens:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output contains token(s) other than true or false",
                evidence={"invalid_tokens": invalid_tokens[:20]},
            )
        if len(tokens) != len(expected_bool_tokens):
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="number of boolean outputs differs from the expected answer",
                evidence={
                    "actual_count": len(tokens),
                    "expected_count": len(expected_bool_tokens),
                },
            )
        return None

    if property_type == "numeric_output":
        actual_tokens = _tokenize_scalars(actual_output)
        expected_tokens = _tokenize_scalars(expected_output)
        expected_numbers = _numeric_tokens(expected_tokens)
        if not expected_numbers or len(expected_numbers) != len(expected_tokens):
            return None
        actual_numbers = _numeric_tokens(actual_tokens)
        if not actual_tokens:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output is empty but expected numeric token(s)",
                evidence={"expected_tokens": expected_tokens[:20]},
            )
        if len(actual_numbers) != len(actual_tokens):
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output contains non-numeric token(s) where numeric output is expected",
                evidence={"actual_tokens": actual_tokens[:20]},
            )
        return None

    if property_type == "non_negative_output":
        actual_tokens = _tokenize_scalars(actual_output)
        expected_tokens = _tokenize_scalars(expected_output)
        expected_numbers = _numeric_tokens(expected_tokens)
        if not expected_numbers or any(value < 0 for value in expected_numbers):
            return None
        actual_numbers = _numeric_tokens(actual_tokens)
        if not actual_numbers or len(actual_numbers) != len(actual_tokens):
            return None
        negative_values = [value for value in actual_numbers if value < 0]
        if negative_values:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message="output contains negative value(s) where non-negative output is expected",
                evidence={"negative_values": negative_values[:20]},
            )
        return None

    if property_type == "modulo_output":
        actual_tokens = _tokenize_scalars(actual_output)
        expected_tokens = _tokenize_scalars(expected_output)
        mod = int(clause.parameters.get("mod", 1000000007) or 1000000007)
        expected_numbers = _numeric_tokens(expected_tokens)
        if not expected_numbers or any(value < 0 or value >= mod for value in expected_numbers):
            return None
        actual_numbers = _numeric_tokens(actual_tokens)
        if not actual_numbers or len(actual_numbers) != len(actual_tokens):
            return None
        out_of_range = [value for value in actual_numbers if value < 0 or value >= mod]
        if out_of_range:
            return PropertyFeedback(
                property_type=property_type,
                source_field=clause.source_field,
                message=f"output contains value(s) outside the modulo range [0, {mod})",
                evidence={"out_of_range_values": out_of_range[:20], "mod": mod},
            )
        return None

    return None


def _contains_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def _extract_modulus(text: str) -> int | None:
    if not _contains_any(text, ("modulo", " mod ", "1000000007", "1e9+7", "10^9")):
        return None
    if "998244353" in text:
        return 998244353
    return 1000000007


def _parse_sequence(text: str) -> list[Any]:
    stripped = text.strip()
    if not stripped:
        return []

    for parser in (json.loads, ast.literal_eval):
        try:
            value = parser(stripped)
        except (json.JSONDecodeError, SyntaxError, ValueError):
            continue
        if isinstance(value, list) and value:
            if all(isinstance(item, (int, float, str)) for item in value):
                return value

    tokens = _tokenize_scalars(stripped)
    if len(tokens) > 1:
        return tokens
    return []


def _coerce_numeric_sequence(values: list[Any]) -> list[int | float]:
    coerced: list[int | float] = []
    for value in values:
        if isinstance(value, bool):
            return []
        if isinstance(value, (int, float)):
            coerced.append(value)
            continue
        if isinstance(value, str):
            value = value.strip()
            if re.fullmatch(r"-?\d+", value):
                coerced.append(int(value))
                continue
            if re.fullmatch(r"-?\d+\.\d+", value):
                coerced.append(float(value))
                continue
        return []
    return coerced


def _numeric_tokens(values: list[Any]) -> list[int | float]:
    numeric_values: list[int | float] = []
    for value in values:
        if isinstance(value, bool):
            return []
        if isinstance(value, (int, float)):
            numeric_values.append(value)
            continue
        return []
    return numeric_values


def _tokenize_scalars(text: str) -> list[Any]:
    stripped = text.strip()
    if not stripped:
        return []
    tokens = re.split(r"[\s,]+", stripped)
    values: list[Any] = []
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if re.fullmatch(r"-?\d+", token):
            values.append(int(token))
            continue
        if re.fullmatch(r"-?\d+\.\d+", token):
            values.append(float(token))
            continue
        values.append(token)
    return values
