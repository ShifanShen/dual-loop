import ast
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any


_SPEC_FIELD_NAMES = (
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


_SPEC_SCORE_FIELD_ALIASES = {
    "coverage": ["coverage", "覆盖率", "覆盖", "完整性"],
    "faithfulness": ["faithfulness", "忠实度", "忠实性", "faithful"],
    "precision": ["precision", "精确度", "精确性", "明确性"],
    "overall": ["overall", "总分", "综合得分", "overall_score"],
    "example_consistent": ["example_consistent", "example consistent", "examples_consistent"],
    "example_mismatches": ["example_mismatches", "example mismatches", "walkthrough_mismatches"],
    "missing_constraints": [
        "missing_constraints",
        "missing constraints",
        "缺失约束",
        "遗漏约束",
    ],
    "unsupported_constraints": [
        "unsupported_constraints",
        "unsupported constraints",
        "不支持的约束",
        "臆造约束",
    ],
    "ambiguities": ["ambiguities", "ambiguity", "歧义", "模糊点"],
    "requires_refine": ["requires_refine", "requires refine"],
    "issue_types": ["issue_types", "issue types"],
    "supporting_evidence": ["supporting_evidence", "supporting evidence", "evidence"],
    "judge_confidence": ["judge_confidence", "judge confidence", "confidence"],
    "blocking_issues": ["blocking_issues", "blocking issues"],
    "target_fields": ["target_fields", "target fields"],
    "edit_plan": ["edit_plan", "edit plan"],
    "do_not_change": ["do_not_change", "do not change"],
    "proposed_patch": ["proposed_patch", "candidate_patch", "suggested_patch", "patch"],
    "action": ["action", "建议", "修订建议", "revision", "next_action"],
}


def _normalize_text(text: str) -> str:
    return (
        text.replace("：", ":")
        .replace("，", ",")
        .replace("（", "(")
        .replace("）", ")")
        .replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
    )


def _ensure_list(value: Any) -> list[str]:
    if value is None:
        return []
    items: list[str]
    if isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
    elif isinstance(value, str):
        stripped = value.strip()
        items = [stripped] if stripped else []
    else:
        items = [str(value).strip()]

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        compact = " ".join(item.split())
        if not compact:
            continue
        signature = compact.lower()
        if signature in seen:
            continue
        seen.add(signature)
        normalized.append(compact)
    return normalized


def _ensure_patch_payload(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {
        field_name: value[field_name]
        for field_name in _SPEC_FIELD_NAMES
        if field_name in value
    }


def _extract_json_block(text: str) -> dict[str, Any] | None:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = _normalize_text(text)
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidates = fenced or re.findall(r"(\{.*\})", text, flags=re.DOTALL)
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def _field_aliases(field: str) -> list[str]:
    return _SPEC_SCORE_FIELD_ALIASES.get(field, [field])


def _extract_int_field(text: str, field: str) -> int:
    text = _normalize_text(text)
    for alias in _field_aliases(field):
        pattern = rf'["\']?{re.escape(alias)}["\']?\s*[:=]\s*(-?\d+)(?:\s*/\s*100|%)?'
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
        pattern = rf"{re.escape(alias)}\s*(?:score)?\s*[:=]\s*(-?\d+)(?:\s*/\s*100|%)?"
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return 0


def _parse_list_candidate(candidate: str) -> list[str]:
    for parser in (json.loads, ast.literal_eval):
        try:
            value = parser(candidate)
            return _ensure_list(value)
        except (json.JSONDecodeError, SyntaxError, ValueError):
            continue
    return []


def _extract_list_field(text: str, field: str) -> list[str]:
    text = _normalize_text(text)
    for alias in _field_aliases(field):
        bracket_pattern = rf'["\']?{re.escape(alias)}["\']?\s*[:=]\s*(\[[\s\S]*?\])'
        match = re.search(bracket_pattern, text, flags=re.IGNORECASE)
        if match:
            parsed = _parse_list_candidate(match.group(1))
            if parsed:
                return parsed

        line_pattern = rf'["\']?{re.escape(alias)}["\']?\s*[:=]\s*(.+)'
        match = re.search(line_pattern, text, flags=re.IGNORECASE)
        if not match:
            continue

        value = match.group(1).strip().splitlines()[0].strip()
        if not value or value.lower() in {"[]", "none", "null", "n/a"}:
            return []
        if value.startswith("[") and value.endswith("]"):
            parsed = _parse_list_candidate(value)
            if parsed:
                return parsed
        return [item.strip(" -\"'") for item in value.split(",") if item.strip(" -\"'")]
    return []


def _extract_string_field(text: str, field: str) -> str:
    text = _normalize_text(text)
    for alias in _field_aliases(field):
        quoted_pattern = rf'["\']?{re.escape(alias)}["\']?\s*[:=]\s*"([^"]*)"'
        match = re.search(quoted_pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()

        single_quoted_pattern = rf'["\']?{re.escape(alias)}["\']?\s*[:=]\s*\'([^\']*)\''
        match = re.search(single_quoted_pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()

        line_pattern = rf'["\']?{re.escape(alias)}["\']?\s*[:=]\s*(.+)'
        match = re.search(line_pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        value = match.group(1).strip().splitlines()[0].strip()
        return value.strip(" -\"'")
    return ""


def _extract_bool_field(text: str, field: str, default: bool = False) -> bool:
    text = _normalize_text(text)
    for alias in _field_aliases(field):
        pattern = rf'["\']?{re.escape(alias)}["\']?\s*[:=]\s*(true|false|yes|no)'
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip().lower() in {"true", "yes"}
    return default


def _coerce_score_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = {}
    nested_scores = payload.get("scores")
    if isinstance(nested_scores, dict):
        payload = {**nested_scores, **payload}

    for canonical, aliases in _SPEC_SCORE_FIELD_ALIASES.items():
        for alias in aliases:
            if alias in payload:
                normalized[canonical] = payload[alias]
                break
    return normalized or payload


def _to_int_score(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value)
    text = _normalize_text(str(value)).strip()
    match = re.search(r"(-?\d+)(?:\s*/\s*100|%)?", text)
    if match:
        return int(match.group(1))
    return 0


def _to_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = _normalize_text(str(value)).strip().lower()
    if text in {"true", "yes", "1"}:
        return True
    if text in {"false", "no", "0", ""}:
        return False
    return default


@dataclass
class StructuredSpec:
    task: str = ""
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    complexity_bounds: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    edge_cases: list[str] = field(default_factory=list)
    checkable_properties: list[str] = field(default_factory=list)
    must_not_assume: list[str] = field(default_factory=list)
    corner_triggers: list[str] = field(default_factory=list)
    tie_break: list[str] = field(default_factory=list)
    reference_strategy: str = "validator_only"
    algorithmic_notes: list[str] = field(default_factory=list)
    non_checkable_notes: list[str] = field(default_factory=list)
    parse_ok: bool = False
    parse_source: str = "default"

    @classmethod
    def from_llm_output(cls, text: str, fallback_task: str = "") -> "StructuredSpec":
        payload = _extract_json_block(text) or {}
        parse_ok = bool(payload)
        return cls(
            task=str(payload.get("task", fallback_task)).strip(),
            inputs=_ensure_list(payload.get("inputs")),
            outputs=_ensure_list(payload.get("outputs")),
            constraints=_ensure_list(payload.get("constraints")),
            complexity_bounds=_ensure_list(payload.get("complexity_bounds")),
            rules=_ensure_list(payload.get("rules")),
            edge_cases=_ensure_list(payload.get("edge_cases")),
            checkable_properties=_ensure_list(payload.get("checkable_properties")),
            must_not_assume=_ensure_list(payload.get("must_not_assume")),
            corner_triggers=_ensure_list(payload.get("corner_triggers")),
            tie_break=_ensure_list(payload.get("tie_break")),
            reference_strategy=str(
                payload.get("reference_strategy", "validator_only")
            ).strip()
            or "validator_only",
            algorithmic_notes=_ensure_list(payload.get("algorithmic_notes")),
            non_checkable_notes=_ensure_list(payload.get("non_checkable_notes")),
            parse_ok=parse_ok,
            parse_source="json" if parse_ok else "default",
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True, indent=2)

    def to_text(self) -> str:
        sections = [
            ("Task", [self.task] if self.task else []),
            ("Inputs", self.inputs),
            ("Outputs", self.outputs),
            ("Constraints", self.constraints),
            ("Complexity Bounds", self.complexity_bounds),
            ("Rules", self.rules),
            ("Edge Cases", self.edge_cases),
            ("Checkable Properties", self.checkable_properties),
            ("Must Not Assume", self.must_not_assume),
            ("Corner Triggers", self.corner_triggers),
            ("Tie Break", self.tie_break),
            ("Reference Strategy", [self.reference_strategy]),
            ("Algorithmic Notes", self.algorithmic_notes),
            ("Non-checkable Notes", self.non_checkable_notes),
        ]
        chunks = []
        for title, values in sections:
            if not values:
                continue
            chunks.append(f"[{title}]")
            chunks.extend(f"- {value}" for value in values)
            chunks.append("")
        return "\n".join(chunks).strip()


@dataclass
class SpecPatch:
    task: str | None = None
    inputs: list[str] | None = None
    outputs: list[str] | None = None
    constraints: list[str] | None = None
    complexity_bounds: list[str] | None = None
    rules: list[str] | None = None
    edge_cases: list[str] | None = None
    checkable_properties: list[str] | None = None
    must_not_assume: list[str] | None = None
    corner_triggers: list[str] | None = None
    tie_break: list[str] | None = None
    reference_strategy: str | None = None
    algorithmic_notes: list[str] | None = None
    non_checkable_notes: list[str] | None = None
    parse_ok: bool = False
    parse_source: str = "default"

    @classmethod
    def from_llm_output(cls, text: str) -> "SpecPatch":
        payload = _extract_json_block(text) or {}
        parse_ok = bool(payload)
        if not parse_ok:
            return cls(parse_ok=False, parse_source="default")

        def list_or_none(field: str) -> list[str] | None:
            if field not in payload:
                return None
            return _ensure_list(payload.get(field))

        def string_or_none(field: str) -> str | None:
            if field not in payload:
                return None
            return str(payload.get(field, "")).strip()

        return cls(
            task=string_or_none("task"),
            inputs=list_or_none("inputs"),
            outputs=list_or_none("outputs"),
            constraints=list_or_none("constraints"),
            complexity_bounds=list_or_none("complexity_bounds"),
            rules=list_or_none("rules"),
            edge_cases=list_or_none("edge_cases"),
            checkable_properties=list_or_none("checkable_properties"),
            must_not_assume=list_or_none("must_not_assume"),
            corner_triggers=list_or_none("corner_triggers"),
            tie_break=list_or_none("tie_break"),
            reference_strategy=string_or_none("reference_strategy"),
            algorithmic_notes=list_or_none("algorithmic_notes"),
            non_checkable_notes=list_or_none("non_checkable_notes"),
            parse_ok=True,
            parse_source="json",
        )

    def touched_fields(self) -> list[str]:
        fields: list[str] = []
        for field_name in _SPEC_FIELD_NAMES:
            if getattr(self, field_name) is not None:
                fields.append(field_name)
        return fields

    def to_json(self) -> str:
        payload = {
            field_name: getattr(self, field_name)
            for field_name in _SPEC_FIELD_NAMES
            if getattr(self, field_name) is not None
        }
        return json.dumps(payload, ensure_ascii=True, indent=2)

    def apply(self, spec: StructuredSpec) -> StructuredSpec:
        payload = asdict(spec)
        for field_name in _SPEC_FIELD_NAMES:
            value = getattr(self, field_name)
            if value is not None:
                payload[field_name] = value
        payload["parse_ok"] = True
        payload["parse_source"] = "patch_merge"
        return StructuredSpec(**payload)


@dataclass
class SpecScore:
    coverage: int = 0
    faithfulness: int = 0
    precision: int = 0
    overall: int = 0
    example_consistent: bool = True
    example_mismatches: list[str] = field(default_factory=list)
    missing_constraints: list[str] = field(default_factory=list)
    unsupported_constraints: list[str] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)
    issue_types: list[str] = field(default_factory=list)
    supporting_evidence: list[str] = field(default_factory=list)
    judge_confidence: int = 0
    requires_refine: bool = False
    blocking_issues: list[str] = field(default_factory=list)
    target_fields: list[str] = field(default_factory=list)
    edit_plan: list[str] = field(default_factory=list)
    do_not_change: list[str] = field(default_factory=list)
    proposed_patch: dict[str, Any] = field(default_factory=dict)
    action: str = ""
    parse_ok: bool = False
    parse_source: str = "default"

    @classmethod
    def from_llm_output(cls, text: str) -> "SpecScore":
        payload = _extract_json_block(text) or {}
        parse_source = "json"
        if payload:
            payload = _coerce_score_payload(payload)
        if not payload:
            parse_source = "fallback"
            payload = {
                "coverage": _extract_int_field(text, "coverage"),
                "faithfulness": _extract_int_field(text, "faithfulness"),
                "precision": _extract_int_field(text, "precision"),
                "overall": _extract_int_field(text, "overall"),
                "example_consistent": _extract_bool_field(text, "example_consistent", default=True),
                "example_mismatches": _extract_list_field(text, "example_mismatches"),
                "missing_constraints": _extract_list_field(
                    text, "missing_constraints"
                ),
                "unsupported_constraints": _extract_list_field(
                    text, "unsupported_constraints"
                ),
                "ambiguities": _extract_list_field(text, "ambiguities"),
                "issue_types": _extract_list_field(text, "issue_types"),
                "supporting_evidence": _extract_list_field(text, "supporting_evidence"),
                "judge_confidence": _extract_int_field(text, "judge_confidence"),
                "requires_refine": _extract_bool_field(text, "requires_refine"),
                "blocking_issues": _extract_list_field(text, "blocking_issues"),
                "target_fields": _extract_list_field(text, "target_fields"),
                "edit_plan": _extract_list_field(text, "edit_plan"),
                "do_not_change": _extract_list_field(text, "do_not_change"),
                "proposed_patch": {},
                "action": _extract_string_field(text, "action"),
            }
        example_mismatches = _ensure_list(payload.get("example_mismatches"))
        raw_example_consistent = payload.get("example_consistent", True)
        example_consistent = _to_bool(raw_example_consistent, default=True) and not bool(
            example_mismatches
        )
        parse_ok = any(
            [
                _to_int_score(payload.get("coverage", 0)),
                _to_int_score(payload.get("faithfulness", 0)),
                _to_int_score(payload.get("precision", 0)),
                _to_int_score(payload.get("overall", 0)),
                bool(example_mismatches),
                not example_consistent,
                bool(_ensure_list(payload.get("missing_constraints"))),
                bool(_ensure_list(payload.get("unsupported_constraints"))),
                bool(_ensure_list(payload.get("ambiguities"))),
                bool(_ensure_list(payload.get("issue_types"))),
                bool(_ensure_list(payload.get("supporting_evidence"))),
                _to_int_score(payload.get("judge_confidence", 0)),
                _to_bool(payload.get("requires_refine", False)),
                bool(_ensure_list(payload.get("blocking_issues"))),
                bool(_ensure_list(payload.get("target_fields"))),
                bool(_ensure_list(payload.get("edit_plan"))),
                bool(_ensure_patch_payload(payload.get("proposed_patch"))),
                bool(str(payload.get("action", "")).strip()),
            ]
        )
        return cls(
            coverage=_to_int_score(payload.get("coverage", 0)),
            faithfulness=_to_int_score(payload.get("faithfulness", 0)),
            precision=_to_int_score(payload.get("precision", 0)),
            overall=_to_int_score(payload.get("overall", 0)),
            example_consistent=example_consistent,
            example_mismatches=example_mismatches,
            missing_constraints=_ensure_list(payload.get("missing_constraints")),
            unsupported_constraints=_ensure_list(
                payload.get("unsupported_constraints")
            ),
            ambiguities=_ensure_list(payload.get("ambiguities")),
            issue_types=_ensure_list(payload.get("issue_types")),
            supporting_evidence=_ensure_list(payload.get("supporting_evidence")),
            judge_confidence=_to_int_score(payload.get("judge_confidence", 0)),
            requires_refine=_to_bool(payload.get("requires_refine", False)),
            blocking_issues=_ensure_list(payload.get("blocking_issues")),
            target_fields=_ensure_list(payload.get("target_fields")),
            edit_plan=_ensure_list(payload.get("edit_plan")),
            do_not_change=_ensure_list(payload.get("do_not_change")),
            proposed_patch=_ensure_patch_payload(payload.get("proposed_patch")),
            action=str(payload.get("action", "")).strip(),
            parse_ok=parse_ok,
            parse_source=parse_source if parse_ok else "default",
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True, indent=2)

    def to_candidate_patch(self) -> SpecPatch:
        if not self.proposed_patch:
            return SpecPatch(parse_ok=False, parse_source="default")
        return SpecPatch.from_llm_output(json.dumps(self.proposed_patch, ensure_ascii=True))


@dataclass
class VerifierFeedback:
    passed: bool
    error_type: str
    field: str
    message: str
    input: str = ""
    output: str = ""
    expected: str = ""
    violated_spec_items: list[str] = field(default_factory=list)
    property_feedbacks: list[dict[str, Any]] = field(default_factory=list)
    repair_hint: str = ""
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=True, indent=2)
