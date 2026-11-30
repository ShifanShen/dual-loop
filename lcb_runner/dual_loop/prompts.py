from typing import TYPE_CHECKING

from lcb_runner.dual_loop.spec import SpecScore, StructuredSpec, VerifierFeedback

if TYPE_CHECKING:
    from lcb_runner.benchmarks.code_generation import CodeGenerationProblem


SPEC_JSON_SCHEMA = """{
  "task": "one-sentence task summary",
  "inputs": ["typed input requirement", "input format rule"],
  "outputs": ["typed output requirement", "output format rule"],
  "constraints": ["explicit numeric or logical constraint"],
  "complexity_bounds": ["input scale and required asymptotic complexity bound if derivable from constraints"],
  "rules": ["core semantic rule", "special return rule"],
  "edge_cases": ["edge case 1", "edge case 2"],
  "checkable_properties": ["property that can be checked automatically"],
  "must_not_assume": ["tempting but unsupported assumption to avoid"],
  "corner_triggers": ["minimal condition that triggers a common semantic mistake"],
  "tie_break": ["rule for multiple valid outputs if applicable"],
  "reference_strategy": "validator_only or reference_solver",
  "algorithmic_notes": ["optional implementation hint grounded in the prompt"],
  "non_checkable_notes": ["requirements that are descriptive only"]
}"""


SPEC_PATCH_JSON_SCHEMA = """{
  "constraints": ["updated constraint if needed"],
  "complexity_bounds": ["updated scale/complexity obligation if needed"],
  "rules": ["updated rule if needed"],
  "edge_cases": ["updated edge case if needed"],
  "checkable_properties": ["updated checkable property if needed"],
  "must_not_assume": ["updated unsupported assumption guard if needed"],
  "corner_triggers": ["updated trigger condition if needed"],
  "outputs": ["updated output protocol if needed"],
  "tie_break": ["updated tie-breaking rule if needed"]
}"""

SPEC_PATCH_ALLOWED_FIELDS = (
    "task",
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
    "reference_strategy",
    "algorithmic_notes",
    "non_checkable_notes",
)


def _format_visible_examples(problem: "CodeGenerationProblem", max_examples: int = 3) -> str:
    public_cases = list(getattr(problem, "public_test_cases", None) or [])[: max(0, max_examples)]
    if not public_cases:
        return ""
    blocks: list[str] = []
    for idx, case in enumerate(public_cases, start=1):
        inp = str(getattr(case, "input", "") or "").strip()
        out = str(getattr(case, "output", "") or "").strip()
        if len(inp) > 600:
            inp = inp[:600] + " ...[truncated]"
        if len(out) > 400:
            out = out[:400] + " ...[truncated]"
        blocks.append(f"Example {idx}:\nInput:\n{inp}\nExpected Output:\n{out}")
    return "\n\n".join(blocks)


def build_spec_draft_prompt(problem: "CodeGenerationProblem") -> str:
    return f"""You are building a structured specification for a programming problem.
Return JSON only. Do not include markdown, prose, or code fences.

Use this schema exactly:
{SPEC_JSON_SCHEMA}

Guidelines:
- Keep only requirements supported by the problem statement.
- Put executable requirements under constraints, rules, edge_cases, and checkable_properties.
- When explicit input size limits are given (e.g., N <= 2*10^5), record the implied asymptotic upper bound in complexity_bounds (e.g., "N <= 2e5 requires O(N log N) or O(N); O(N^2) will TLE"). Leave complexity_bounds as [] if no size bounds are stated.
- Use must_not_assume for tempting but unsupported assumptions that a solver might incorrectly introduce.
- Do not put guaranteed input facts in must_not_assume. For example, if the prompt says values are distinct, record that under constraints, not must_not_assume.
- Use corner_triggers for concise trigger conditions that are likely to expose semantic mistakes.
- If multiple valid outputs are allowed and no unique canonical answer is required, set reference_strategy to "validator_only".
- If correctness depends on a unique optimal output that is hard to validate without solving the task, set reference_strategy to "reference_solver".
- Prefer concrete, checkable items over broad paraphrases.
- Leave fields as [] when the problem statement does not justify them.

Problem:
{problem.question_content}
"""


def build_plan_draft_prompt(problem: "CodeGenerationProblem") -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    return f"""You are writing a concise natural-language solution plan for a competitive programming problem.
Return plain text only. Do not return code, JSON, or markdown fences.

Write the plan in four short parts:
1. Goal
2. Key constraints and invariants
3. Solution steps
4. Edge cases

Requirements:
- Focus on how the task should be solved.
- Mention critical constraints from the prompt.
- Keep the plan concise and implementation-oriented.
- Do not write pseudocode or Python code.

Problem:
{problem.question_content}
{starter}
"""


def build_pseudocode_draft_prompt(problem: "CodeGenerationProblem") -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    return f"""You are writing language-agnostic pseudocode for a competitive programming problem.
Return plain text only. Do not return Python code, JSON, or markdown fences.

Requirements:
- Capture the main algorithm and control flow.
- Mention important constraints and special cases in comments when needed.
- Keep the pseudocode precise enough to implement directly.
- Do not output executable Python.

Problem:
{problem.question_content}
{starter}
"""


def build_spec_score_prompt(
    problem: "CodeGenerationProblem",
    spec: StructuredSpec,
    *,
    include_public_examples: bool = True,
) -> str:
    examples_block = ""
    walkthrough_rule = ""
    if include_public_examples:
        rendered_examples = _format_visible_examples(problem, max_examples=3)
        if rendered_examples:
            examples_block = f"""
Visible I/O Examples (Ground-Truth Anchor — private tests remain held out):
{rendered_examples}
"""
            walkthrough_rule = (
                "- Example Walkthrough Check (perform FIRST): trace the spec's inputs, rules, outputs, "
                "edge_cases, and tie_break on each visible example. Set example_consistent to false and "
                "explain any contradiction or under-specification in example_mismatches if following the "
                "spec literally could produce an output inconsistent with Expected Output.\n"
            )
    return f"""You are judging whether a structured spec is aligned with a programming problem.
Return JSON only with the following schema:
{{
  "coverage": 0,
  "faithfulness": 0,
  "precision": 0,
  "overall": 0,
  "example_consistent": true,
  "example_mismatches": [],
  "missing_constraints": ["..."],
  "unsupported_constraints": ["..."],
  "ambiguities": ["..."],
  "issue_types": ["missing_constraint"],
  "supporting_evidence": ["quote or short evidence grounded in the problem statement"],
  "judge_confidence": 0,
  "requires_refine": false,
  "blocking_issues": ["..."],
  "target_fields": ["constraints", "rules", "must_not_assume"],
  "edit_plan": ["Add one executable rule ...", "Add one unsupported-assumption guard ..."],
  "do_not_change": ["task", "inputs", "outputs"],
  "proposed_patch": {{"rules": ["updated executable rule"], "constraints": ["updated constraint"]}},
  "action": "one short revision instruction"
}}

Output rules:
- Return a single raw JSON object.
- Do not use markdown, code fences, headings, or explanatory text.
- Every score must be an integer from 0 to 100.
- If a list is empty, return [].

Scoring rules:
{walkthrough_rule}- coverage: whether the spec covers the problem requirements and scale/complexity bounds
- faithfulness: whether the spec avoids unsupported assumptions
- precision: whether the spec is clear enough to drive code generation
- overall: rounded weighted score using 0.4 coverage, 0.4 faithfulness, 0.2 precision
- issue_types: choose only from concrete semantic issues such as missing_constraint, unsupported_assumption, missing_edge_case, weak_output_protocol, weak_checkable_property, ambiguous_decision_rule, example_walkthrough_mismatch
- supporting_evidence: cite short evidence grounded in the problem statement or visible examples; do not invent rationale that is not visible in the prompt
- judge_confidence: confidence that the identified issues are truly grounded in the problem statement
- requires_refine: true only if a revision is likely to improve downstream code generation
- blocking_issues: concrete issues that materially block code generation
- target_fields: list the fields that should be edited; keep the list minimal
- edit_plan: provide concrete field-level edits; avoid generic advice like "clarify the spec"
- do_not_change: fields that are already adequate and should be preserved verbatim
- proposed_patch: provide a concrete candidate update for the target fields; address the blocking issues and omit unchanged fields
- proposed_patch should add or remove semantic content, not merely paraphrase an existing line

Decision rules:
- Judge the problem requirements, not the JSON schema. Never flag field names such as edge_cases, corner_triggers, must_not_assume, checkable_properties, complexity_bounds, tie_break, reference_strategy, algorithmic_notes, or non_checkable_notes as ambiguous problem terms.
- Do not call a spec ambiguous merely because a schema field name is abstract. Ambiguity must refer to a term, rule, or condition from the original problem statement.
- If an issue is not grounded in the problem statement or visible examples, do not include it in missing_constraints, unsupported_constraints, ambiguities, blocking_issues, or issue_types.
- Set requires_refine to true only for hard semantic problems: an example_walkthrough_mismatch, a missing executable requirement, an unsupported assumption, a missing edge/corner condition, or an output protocol likely to produce wrong code.
- If the spec only has minor wording ambiguity and no missing or unsupported constraints, set requires_refine to false.
- If no revision is needed, return target_fields as [], edit_plan as [], and proposed_patch as {{}}.
- If requires_refine is true, focus on the highest-priority blocking issues first.
- Keep the patch focused and avoid broad rewrites.
- If multiple issues exist, leave lower-priority issues for later iterations.
- Prefer local edits over full rewrites.
- Prefer must_not_assume when the spec risks over-constraining the task.
- Do not use must_not_assume to restate input guarantees that the prompt explicitly gives.
- Prefer corner_triggers when the spec misses concrete failure-trigger conditions.
- If the only possible change is wording cleanup with no semantic delta, set requires_refine to false.
- Keep target_fields to at most 3 fields.

Problem:
{problem.question_content}
{examples_block}
Spec:
{spec.to_json()}
"""


def build_spec_refine_prompt(
    problem: "CodeGenerationProblem", spec: StructuredSpec, score: SpecScore
) -> str:
    return f"""Produce a field-level patch for the structured spec.
Return JSON only. Return a JSON object that contains only the fields you want to update.
Do not return the full spec. If no safe update is possible, return {{}}.

Example patch schema:
{SPEC_PATCH_JSON_SCHEMA}

Problem:
{problem.question_content}

Current spec:
{spec.to_json()}

Review feedback:
{score.to_json()}

Requirements:
- If requires_refine is false, return {{}}.
- Use proposed_patch from the review feedback as the primary candidate to normalize or minimally adjust.
- Modify only the fields listed in target_fields.
- Preserve every field listed in do_not_change exactly unless changing it is absolutely necessary to remove an unsupported assumption.
- Return only updated field values. Omit every unchanged field.
- Preserve supported constraints.
- Add missing constraints.
- Remove unsupported assumptions.
- Do not add problem guarantees to must_not_assume. must_not_assume is only for assumptions that are tempting but not supported by the original problem.
- Do not edit a field just to rename, define, or clarify JSON schema labels such as edge_cases or corner_triggers.
- Prefer adding concrete items under constraints, rules, edge_cases, checkable_properties, must_not_assume, and corner_triggers.
- Keep the spec concise and executable.
- Do not rewrite the whole spec.
- Do not introduce edits outside target_fields or broad wording-only rewrites.
- Apply the edit_plan concretely and avoid generic wording-only changes.
- If the safest possible change is only wording cleanup with no semantic gain, return {{}}.
"""


def build_spec_search_mutation_prompt(
    problem: "CodeGenerationProblem",
    spec: StructuredSpec,
    score: SpecScore,
    *,
    round_index: int,
    candidate_index: int,
) -> str:
    return f"""Generate one local semantic mutation for a structured specification.
Return JSON only. Return a JSON object that contains only the fields you want to update.
Do not return the full spec. If no safe semantic mutation is possible, return {{}}.

This is candidate {candidate_index} in search round {round_index}. Prefer a mutation that explores a different semantic emphasis from previous generic refinements.

Allowed patch schema:
{SPEC_PATCH_JSON_SCHEMA}

Problem:
{problem.question_content}

Current spec:
{spec.to_json()}

Current semantic review:
{score.to_json()}

Mutation operators:
- add_missing_constraint: add a problem-grounded numeric, logical, or validity constraint.
- strengthen_output_protocol: make the required output shape or special return rule explicit.
- add_corner_trigger: add a concrete condition likely to expose a wrong solution.
- convert_rule_to_checkable_property: restate a supported obligation as a checkable property.
- remove_unsupported_assumption: delete or guard an assumption not supported by the problem.
- split_compound_rule: split a broad rule into smaller executable obligations.

Rules:
- The mutation must be grounded in the original problem statement.
- Modify only constraints, rules, edge_cases, checkable_properties, must_not_assume, corner_triggers, outputs, or tie_break.
- Do not edit schema labels, algorithmic_notes, non_checkable_notes, reference_strategy, parse_ok, or parse_source.
- Do not put guaranteed input facts in must_not_assume.
- Do not rewrite the whole spec.
- Prefer one high-value semantic change over many broad edits.
- If the mutation would only paraphrase existing content, return {{}}.
"""


def build_spec_json_repair_prompt(raw_output: str) -> str:
    return f"""Convert the following response into one valid JSON object using this schema exactly:
{SPEC_JSON_SCHEMA}

Rules:
- Return JSON only.
- Do not add markdown, code fences, or commentary.
- If a field is missing, return [] for list fields and "validator_only" for reference_strategy.
- Preserve the original meaning when possible.

Response to normalize:
{raw_output}
"""


def build_spec_score_json_repair_prompt(raw_output: str) -> str:
    return f"""Convert the following response into one valid JSON object with this schema exactly:
{{
  "coverage": 0,
  "faithfulness": 0,
  "precision": 0,
  "overall": 0,
  "missing_constraints": ["..."],
  "unsupported_constraints": ["..."],
  "ambiguities": ["..."],
  "issue_types": ["missing_constraint"],
  "supporting_evidence": ["quote or short evidence grounded in the problem statement"],
  "judge_confidence": 0,
  "requires_refine": false,
  "blocking_issues": ["..."],
  "target_fields": ["constraints", "rules", "must_not_assume"],
  "edit_plan": ["Add one executable rule ...", "Add one unsupported-assumption guard ..."],
  "do_not_change": ["task", "inputs", "outputs"],
  "proposed_patch": {{"rules": ["updated executable rule"], "constraints": ["updated constraint"]}},
  "action": "one short revision instruction"
}}

Rules:
- Return JSON only.
- Do not add markdown, code fences, or commentary.
- Every score must be an integer from 0 to 100.
- Preserve the original judgment when possible.
- Keep target_fields minimal and focused on the blocking issues.
- Keep edit_plan concrete and field-level.
- Keep proposed_patch focused on targeted local updates rather than broad rewrites.
- Do not introduce issues about JSON schema field names such as edge_cases, corner_triggers, must_not_assume, checkable_properties, tie_break, reference_strategy, algorithmic_notes, or non_checkable_notes.
- requires_refine should be true only for a problem-grounded missing requirement, unsupported assumption, missing edge/corner condition, or output protocol issue.

Response to normalize:
{raw_output}
"""


def build_spec_patch_json_repair_prompt(raw_output: str) -> str:
    return f"""Convert the following response into one valid JSON patch object.

Rules:
- Return JSON only.
- Do not add markdown, code fences, or commentary.
- The object may contain only these fields:
  {", ".join(SPEC_PATCH_ALLOWED_FIELDS)}
- Omit unchanged fields.
- If no valid patch is recoverable, return {{}}.

Response to normalize:
{raw_output}
"""


def build_code_block_repair_prompt(raw_output: str) -> str:
    return f"""Extract Python code from the following response.

Rules:
- Return exactly one fenced Python code block and nothing else.
- Preserve the original code when possible.
- If there is no recoverable Python code in the response, return an empty Python code block.
- Do not invent new logic that is not already present.

Response to normalize:
{raw_output}
"""


def build_code_from_spec_prompt(
    problem: "CodeGenerationProblem", spec: StructuredSpec
) -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    return f"""You are an expert Python programmer.
Write a complete Python solution that satisfies the structured spec and solves the original problem.
Return only one Python code block.

Original problem:
{problem.question_content}

Structured spec:
{spec.to_text()}
{starter}
Requirements:
- Follow the stated input/output protocol.
- Treat must_not_assume as forbidden solver assumptions, not as guaranteed input facts.
- Use corner_triggers as an internal checklist for cases your code must handle.
- If the structured spec and original problem conflict, trust the original problem.
- Do not print extra text.
- Prefer a direct, contest-style solution.
"""


def build_code_from_plan_prompt(problem: "CodeGenerationProblem", plan_text: str) -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    return f"""You are an expert Python programmer.
Write a complete Python solution using the natural-language solution plan below.
Return only one Python code block.

Original problem:
{problem.question_content}

Solution plan:
{plan_text}
{starter}
Requirements:
- Follow the exact input/output contract from the original problem.
- Use the plan as guidance, but resolve any missing implementation details from the original problem statement.
- Do not print extra text.
- Prefer a direct, contest-style solution.
"""


def build_code_from_pseudocode_prompt(
    problem: "CodeGenerationProblem", pseudocode_text: str
) -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    return f"""You are an expert Python programmer.
Write a complete Python solution using the pseudocode below.
Return only one Python code block.

Original problem:
{problem.question_content}

Pseudocode:
{pseudocode_text}
{starter}
Requirements:
- Follow the exact input/output contract from the original problem.
- Preserve the logic of the pseudocode while fixing any language-level gaps.
- Do not print extra text.
- Prefer a direct, contest-style solution.
"""


def build_direct_codegen_prompt(problem: "CodeGenerationProblem") -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    return f"""You are an expert Python programmer.
Solve the following programming problem.
Return exactly one complete Python code block and nothing else.

Problem:
{problem.question_content}
{starter}
Requirements:
- Follow the exact input/output contract.
- Do not print extra text.
- Prefer a direct, contest-style solution.
"""


def build_repair_prompt(
    problem: "CodeGenerationProblem",
    spec: StructuredSpec,
    code: str,
    feedback: VerifierFeedback,
    *,
    require_change: bool = False,
) -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    change_requirement = ""
    if require_change:
        change_requirement = (
            "\n- Your previous repair attempt did not change the failing behavior."
            "\n- Do not return the same program again."
            "\n- Change the logic that causes the reported mismatch."
        )
    return f"""You are repairing a Python program for a competitive programming problem.
First identify the issue briefly, then return a complete fixed program in exactly one Python code block.

Original problem:
{problem.question_content}

Structured spec:
{spec.to_text()}
{starter}
Current code:
```python
{code}
```

Verifier feedback:
{feedback.to_json()}

Repair target:
- Fix the failure without breaking the input/output contract.
- Satisfy the checkable subset of the structured spec.
- If property_feedbacks are present, treat them as the highest-priority semantic obligations to fix.
{change_requirement}
"""


def build_self_refine_repair_prompt(
    problem: "CodeGenerationProblem",
    code: str,
    feedback: VerifierFeedback,
    *,
    require_change: bool = False,
) -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    change_requirement = ""
    if require_change:
        change_requirement = (
            "\n- Your previous revision did not fix the failure."
            "\n- Do not return the same program again."
            "\n- Change the failing logic."
        )
    return f"""You are refining a Python solution after execution feedback.
Briefly think about why the program failed, then return exactly one complete Python code block.

Problem:
{problem.question_content}
{starter}
Current code:
```python
{code}
```

Execution feedback:
{feedback.to_json()}

Requirements:
- Fix the reported failure.
- Preserve the input/output contract.
- Return only the revised program.
{change_requirement}
"""


def build_reflexion_prompt(
    problem: "CodeGenerationProblem",
    code: str,
    feedback: VerifierFeedback,
    reflections: list[str],
) -> str:
    prior_reflections = "\n".join(f"- {item}" for item in reflections) or "- None yet."
    return f"""You are writing a short reflection for a failed Python solution.
Return 1 to 3 bullet points only. Do not return code.

Problem:
{problem.question_content}

Current code:
```python
{code}
```

Execution feedback:
{feedback.to_json()}

Previous reflections:
{prior_reflections}

Write reflections that identify:
- the likely root cause
- what to change next
- what to avoid repeating
"""


def build_reflexion_repair_prompt(
    problem: "CodeGenerationProblem",
    code: str,
    feedback: VerifierFeedback,
    reflections: list[str],
) -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    reflection_block = "\n".join(f"- {item}" for item in reflections) or "- No reflections available."
    return f"""You are revising a Python solution using accumulated reflections from prior failures.
Return exactly one complete Python code block and nothing else.

Problem:
{problem.question_content}
{starter}
Current code:
```python
{code}
```

Execution feedback:
{feedback.to_json()}

Reflections:
{reflection_block}

Requirements:
- Use the reflections to fix the root cause.
- If property_feedbacks are present, prioritize fixing those violated properties.
- Do not repeat the same failing logic.
- Preserve the input/output contract.
"""


def build_counterexample_repair_prompt(
    problem: "CodeGenerationProblem",
    spec: StructuredSpec,
    code: str,
    feedback: VerifierFeedback,
    counterexample: str,
) -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    return f"""You are fixing a wrong-answer bug in a Python program.
Return exactly one complete Python code block and nothing else.

Original problem:
{problem.question_content}

Structured spec:
{spec.to_text()}
{starter}
Current code:
```python
{code}
```

Bug summary:
- The current program fails on this concrete counterexample.
- Fix the logic that causes this mismatch.
- If property_feedbacks are present, use them to identify which semantic obligation is violated.
- Do not return the same program again.

Counterexample:
{counterexample}

Verifier feedback:
{feedback.to_json()}
"""


def build_rewrite_from_counterexample_prompt(
    problem: "CodeGenerationProblem",
    spec: StructuredSpec,
    feedback: VerifierFeedback,
    counterexample: str,
) -> str:
    starter = ""
    if problem.starter_code:
        starter = f"\nStarter code:\n```python\n{problem.starter_code}\n```\n"
    return f"""You are rewriting a Python solution for a competitive programming problem after multiple failed repair attempts.
Return exactly one complete Python code block and nothing else.

Original problem:
{problem.question_content}

Structured spec:
{spec.to_text()}
{starter}
Requirements:
- Ignore the previous implementation and write a fresh solution from scratch.
- Follow the exact input/output protocol.
- Fix the wrong-answer behavior shown in the counterexample.
- If property_feedbacks are present, ensure the rewritten program satisfies those violated properties.
- Prefer the simplest correct contest-style solution.

Counterexample:
{counterexample}

Verifier feedback:
{feedback.to_json()}
"""


def build_post_failure_spec_refine_prompt(
    problem: "CodeGenerationProblem",
    spec: StructuredSpec,
    feedback: VerifierFeedback,
) -> str:
    return f"""Revise the structured spec only if the verifier failure exposes a missing or incorrect semantic obligation.
Return JSON only. Return a JSON object that contains only the fields you want to update.
Do not return the full spec. If the failure is likely an implementation bug rather than a spec problem, return {{}}.

Allowed patch schema:
{SPEC_PATCH_JSON_SCHEMA}

Original problem:
{problem.question_content}

Current spec:
{spec.to_json()}

Verifier failure:
{feedback.to_json()}

Rules:
- Ground every edit in the original problem and the concrete verifier failure.
- Prefer adding executable obligations to constraints, rules, edge_cases, checkable_properties, corner_triggers, outputs, or tie_break.
- Do not add broad algorithmic advice.
- Do not change schema labels, reference_strategy, algorithmic_notes, or non_checkable_notes.
- Do not put guaranteed input facts in must_not_assume.
- Use a small local patch, not a rewrite.
- If the patch would only paraphrase the current spec, return {{}}.
"""


def build_executable_assertion_prompt(
    problem: "CodeGenerationProblem",
    spec: StructuredSpec,
    *,
    max_assertions: int = 4,
) -> str:
    func_name = str((problem.metadata or {}).get("func_name", "") or "")
    io_mode_note = (
        f'This is a functional task (`{func_name}`): `raw_input` is a JSON array of positional arguments and `actual_output` is the JSON-serialized return value.'
        if func_name
        else "This is a standard-I/O task: `raw_input` is the exact stdin string and `actual_output` is the exact stdout string."
    )
    examples_block = _format_visible_examples(problem, max_examples=3)
    return f"""Compile checkable post-conditions from the frozen semantic contract into reference-free Python assertion functions.
Return exactly one fenced Python code block containing 1 to {max_assertions} functions named `check_<property_name>(raw_input: str, actual_output: str) -> tuple[bool, str]`.

Task mode:
- {io_mode_note}

Rules for every `check_*` function:
- Must accept `(raw_input: str, actual_output: str)` and return `(True, "")` when satisfied or when the check is not applicable, and `(False, "concise violation reason")` ONLY when `actual_output` provably violates an explicit obligation of the problem and contract.
- Reference-free only: NEVER solve the full optimization/counting problem from scratch and NEVER hardcode sample answers. Check structural, protocol, range, length, parity, Feasibility/Sentinel, ordering, multiset, or solution-validity invariants.
- Use only Python standard library modules (`json`, `math`, `re`, `collections`, `itertools`). Never use `open`, `os`, `sys`, `subprocess`, `eval`, or `exec`.
- Be conservative: every function will be tested against the visible ground-truth examples below, and any function that rejects a valid example will be discarded.

Problem:
{problem.question_content}

Frozen semantic contract:
{spec.to_text()}

Visible ground-truth examples:
{examples_block or "None provided."}
"""


def build_contract_probe_prompt(
    problem: "CodeGenerationProblem",
    spec: StructuredSpec,
    *,
    max_corner_probes: int = 3,
) -> str:
    func_name = str((problem.metadata or {}).get("func_name", "") or "")
    if func_name:
        format_note = (
            'Each corner probe `"input"` must be a JSON-encoded list of positional arguments '
            f'for `{func_name}` (for example `"[1, 2]"`). For `"scale_generator"`, write a short Python '
            "`build_scale_input() -> str` function returning a JSON-encoded argument list at large valid size, or `\"\"` if not applicable."
        )
    else:
        format_note = (
            'Each corner probe `"input"` must be a valid complete stdin string (including newlines). '
            'For `"scale_generator"`, write a short Python `build_scale_input() -> str` function returning a valid large-scale stdin string near the stated upper constraint bound, or `""` if not applicable.'
        )
    return f"""Synthesize contract-driven boundary inputs and one scale-stress generator from the frozen semantic contract.
Return JSON only with this schema:
{{
  "corner_probes": [
    {{"name": "min_boundary", "trigger": "which edge_case or corner_trigger it tests", "input": "..."}}
  ],
  "scale_generator": "def build_scale_input() -> str:\\n    ..."
}}

Requirements:
- Generate at most {max_corner_probes} `corner_probes` targeting `edge_cases` and `corner_triggers` in the contract.
- Every generated input MUST strictly satisfy all input constraints of the original problem statement (no invalid inputs).
- Do not include expected outputs.
- {format_note}

Problem:
{problem.question_content}

Frozen semantic contract:
{spec.to_text()}
"""


def build_counterexample_attribution_prompt(
    problem: "CodeGenerationProblem",
    spec: StructuredSpec,
    code: str,
    feedback: VerifierFeedback,
) -> str:
    return f"""Diagnose the primary root cause of an unresolved program failure by comparing the problem statement, frozen semantic contract, final Python code, and concrete failing test.
Return JSON only with this schema:
{{
  "primary_source": "spec_induced or implementation_induced",
  "sub_category": "spec_fault or contract_violating_impl_bug or algorithmic_or_complexity_bottleneck",
  "spec_adequate_for_failing_case": true,
  "confidence": 0.85,
  "rationale": "one-sentence grounded explanation"
}}

Classification rules:
- Choose `"spec_induced"` (`"spec_fault"`) ONLY when the frozen semantic contract itself misstates a rule, adds an unsupported assumption, or omits a required condition that directly explains why the code failed on this test.
- Choose `"implementation_induced"` with `"contract_violating_impl_bug"` when the frozen contract states the right requirements, yet the Python code has a coding/indexing/parsing/boundary bug or crashes.
- Choose `"implementation_induced"` with `"algorithmic_or_complexity_bottleneck"` when the frozen contract states the objective accurately, yet the code uses an incorrect algorithm/greedy heuristic or exceeds the time limit.

Problem:
{problem.question_content}

Frozen semantic contract:
{spec.to_text()}

Final code:
```python
{code[:6000]}
```

Failing verifier evidence:
{feedback.to_json()}
"""
