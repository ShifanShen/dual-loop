import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lcb_runner.dual_loop.diagnostics import load_run_artifacts


BLINDED_FIELDS = [
    "blind_item_id",
    "question_id",
    "question_title",
    "raw_problem",
    "spec_final",
    "final_code",
    "latest_verifier_signature",
    "reviewer_spec_captures_key_requirements",
    "reviewer_primary_failure_source",
    "reviewer_attribution_label",
    "reviewer_notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a deduplicated, blinded dual-annotator audit pack or compute "
            "accuracy and Cohen's kappa on completed annotations."
        )
    )
    parser.add_argument("--suite_dir", type=str, default=None)
    parser.add_argument(
        "--extra_suite_dir",
        type=str,
        action="append",
        default=[],
        help="Optional extra suite directories used to supplement sparse labels.",
    )
    parser.add_argument("--per_label", type=int, default=30)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--score_key_csv",
        type=str,
        default=None,
        help="Path to audit_sheet_key.csv when scoring completed blinded annotations.",
    )
    parser.add_argument(
        "--annotator_a_csv",
        type=str,
        default=None,
        help="Completed blinded CSV from Annotator A.",
    )
    parser.add_argument(
        "--annotator_b_csv",
        type=str,
        default=None,
        help="Optional completed blinded CSV from Annotator B (enables Cohen's kappa).",
    )
    return parser.parse_args()


def _resolve_suite_dir(raw_suite_dir: str) -> Path:
    suite_dir = Path(raw_suite_dir)
    candidates = []

    if suite_dir.is_absolute():
        candidates.append(suite_dir)
    else:
        candidates.extend(
            [
                ROOT / suite_dir,
                ROOT / "output" / "dual_loop_rq_suite" / suite_dir,
                ROOT / "assets" / "output" / "dual_loop_rq_suite" / suite_dir,
            ]
        )

    if not suite_dir.is_absolute():
        normalized = str(suite_dir).replace("\\", "/")
        if normalized.startswith("output/") or normalized.startswith("assets/output/"):
            candidates.insert(0, ROOT / suite_dir)

    for candidate in candidates:
        if (candidate / "run_manifest.json").exists():
            return candidate

    searched = "\n".join(f"- {candidate}" for candidate in candidates)
    raise FileNotFoundError(
        "Could not find run_manifest.json for the requested suite. "
        f"Tried:\n{searched}"
    )


def _load_manifest(suite_dir: Path) -> list[dict]:
    with open(suite_dir / "run_manifest.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _load_run(run_entry: dict) -> tuple[dict, list[dict]]:
    return load_run_artifacts(run_entry["summary_path"], run_entry["traces_path"])


def _latest_feedback_signature(trace: dict) -> str:
    feedbacks = trace.get("verifier_feedbacks", [])
    if not feedbacks:
        return ""
    last = feedbacks[-1]
    return last.get("error_type", "") or last.get("message", "")


def _build_record(trace: dict, *, source_run: str, source_suite: str) -> dict:
    initial_score = trace.get("initial_spec_score") or {}
    final_score = trace.get("final_spec_score") or {}
    return {
        "audit_id": "",
        "blind_item_id": "",
        "source_suite": source_suite,
        "source_run": source_run,
        "question_id": str(trace.get("question_id", "")),
        "question_title": trace.get("question_title", ""),
        "pipeline_mode": trace.get("pipeline_mode", ""),
        "failure_attribution": trace.get("failure_attribution", ""),
        "failure_sub_attribution": trace.get("failure_sub_attribution", ""),
        "passed": trace.get("passed", False),
        "initial_sas": initial_score.get("overall", ""),
        "final_sas": final_score.get("overall", ""),
        "spec_issue_types": "; ".join(trace.get("residual_spec_issue_types") or trace.get("spec_issue_types", [])),
        "property_clause_types": "; ".join(
            clause.get("property_type", "") for clause in trace.get("property_clauses", [])
        ),
        "latest_verifier_signature": _latest_feedback_signature(trace),
        "raw_problem": trace.get("raw_problem", ""),
        "spec_initial": json.dumps(trace.get("spec_initial", {}), ensure_ascii=True),
        "spec_final": json.dumps(trace.get("spec_final", {}), ensure_ascii=True),
        "final_code": trace.get("final_code", ""),
        "reviewer_primary_failure_source": "",
        "reviewer_attribution_label": "",
        "reviewer_agrees_with_system": "",
        "reviewer_spec_captures_key_requirements": "",
        "reviewer_notes": "",
    }


def _collect_pool(
    *,
    label: str,
    preferred_runs: list[str],
    suite_manifests: list[tuple[Path, dict[str, dict]]],
    globally_used_qids: set[str],
) -> list[tuple[str, str, dict]]:
    """Collect unique candidate traces per question_id across all suites and runs."""
    pool: list[tuple[str, str, dict]] = []
    seen_qids: set[str] = set(globally_used_qids)

    for suite_dir, run_entries in suite_manifests:
        for run_name in preferred_runs:
            if run_name not in run_entries:
                continue
            _, traces = _load_run(run_entries[run_name])
            for trace in traces:
                if trace.get("failure_attribution") != label:
                    continue
                qid = str(trace.get("question_id", "")).strip()
                if not qid or qid in seen_qids:
                    continue
                seen_qids.add(qid)
                pool.append((suite_dir.name, run_name, trace))
    return pool


def _normalize_audit_label(raw: str) -> str:
    value = str(raw or "").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "solved": "solved",
        "pass": "solved",
        "spec": "spec_induced",
        "spec_side": "spec_induced",
        "spec_induced": "spec_induced",
        "spec_fault": "spec_induced",
        "semantic": "spec_induced",
        "impl": "implementation_induced",
        "impl_side": "implementation_induced",
        "implementation": "implementation_induced",
        "implementation_side": "implementation_induced",
        "implementation_induced": "implementation_induced",
        "contract_violating_impl_bug": "implementation_induced",
        "algorithmic_bottleneck": "implementation_induced",
        "algorithmic_or_complexity_bottleneck": "implementation_induced",
        "unknown": "unknown",
        "unclear": "unknown",
        "mixed": "unknown",
    }
    return aliases.get(value, value)


def compute_cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    if len(labels_a) != len(labels_b) or not labels_a:
        return 0.0
    n = len(labels_a)
    categories = sorted(set(labels_a) | set(labels_b))
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    counts_a = Counter(labels_a)
    counts_b = Counter(labels_b)
    expected = sum((counts_a[c] / n) * (counts_b[c] / n) for c in categories)
    if abs(1.0 - expected) < 1e-12:
        return 1.0
    return round((observed - expected) / (1.0 - expected), 4)


def score_completed_annotations(
    *,
    key_csv_path: Path,
    annotator_a_path: Path,
    annotator_b_path: Path | None = None,
) -> dict:
    with open(key_csv_path, "r", encoding="utf-8") as f:
        key_by_blind_id = {row["blind_item_id"]: row for row in csv.DictReader(f)}
    with open(annotator_a_path, "r", encoding="utf-8") as f:
        ann_a = {row["blind_item_id"]: row for row in csv.DictReader(f)}

    ann_b = {}
    if annotator_b_path and annotator_b_path.exists():
        with open(annotator_b_path, "r", encoding="utf-8") as f:
            ann_b = {row["blind_item_id"]: row for row in csv.DictReader(f)}

    per_class: dict[str, Counter] = {}
    sys_labels: list[str] = []
    a_labels: list[str] = []
    b_labels: list[str] = []

    for blind_id, key_row in sorted(key_by_blind_id.items()):
        if blind_id not in ann_a:
            continue
        sys_lbl = _normalize_audit_label(key_row.get("failure_attribution", ""))
        a_lbl = _normalize_audit_label(ann_a[blind_id].get("reviewer_attribution_label", ""))
        per_class.setdefault(sys_lbl, Counter())
        per_class[sys_lbl]["total"] += 1
        if a_lbl == sys_lbl:
            per_class[sys_lbl]["agree"] += 1
        else:
            per_class[sys_lbl]["disagree"] += 1
        sys_labels.append(sys_lbl)
        a_labels.append(a_lbl)
        if blind_id in ann_b:
            b_labels.append(
                _normalize_audit_label(ann_b[blind_id].get("reviewer_attribution_label", ""))
            )

    total = len(sys_labels)
    strict_agree = sum(1 for s, a in zip(sys_labels, a_labels) if s == a)
    payload = {
        "evaluated_items": total,
        "strict_agreement_rate_vs_a": round(strict_agree / max(total, 1), 4),
        "kappa_system_vs_annotator_a": compute_cohens_kappa(sys_labels, a_labels),
        "per_system_label_breakdown": {k: dict(v) for k, v in per_class.items()},
    }
    if len(b_labels) == total and total > 0:
        agree_b = sum(1 for s, b in zip(sys_labels, b_labels) if s == b)
        payload["strict_agreement_rate_vs_b"] = round(agree_b / total, 4)
        payload["kappa_system_vs_annotator_b"] = compute_cohens_kappa(sys_labels, b_labels)
        payload["inter_annotator_cohens_kappa"] = compute_cohens_kappa(a_labels, b_labels)
        payload["inter_annotator_raw_agreement"] = round(
            sum(1 for a, b in zip(a_labels, b_labels) if a == b) / total,
            4,
        )
    return payload


def _write_blinded_csv(path: Path, records: list[dict], *, rng: random.Random) -> None:
    shuffled = list(records)
    rng.shuffle(shuffled)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=BLINDED_FIELDS)
        writer.writeheader()
        for record in shuffled:
            writer.writerow({field: record.get(field, "") for field in BLINDED_FIELDS})


def main() -> None:
    args = parse_args()
    if args.score_key_csv and args.annotator_a_csv:
        report = score_completed_annotations(
            key_csv_path=Path(args.score_key_csv),
            annotator_a_path=Path(args.annotator_a_csv),
            annotator_b_path=Path(args.annotator_b_csv) if args.annotator_b_csv else None,
        )
        print(json.dumps(report, indent=2, ensure_ascii=True))
        return

    if not args.suite_dir:
        raise ValueError("--suite_dir is required unless --score_key_csv is used.")

    suite_dir = _resolve_suite_dir(args.suite_dir)
    extra_suite_dirs = [_resolve_suite_dir(raw_dir) for raw_dir in args.extra_suite_dir]
    output_dir = Path(args.output_dir) if args.output_dir else suite_dir / "manual_audit_pack"
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    suite_manifests: list[tuple[Path, dict[str, dict]]] = []
    for current_suite_dir in [suite_dir, *extra_suite_dirs]:
        manifest = _load_manifest(current_suite_dir)
        run_entries = {entry["run_name"]: entry for entry in manifest}
        suite_manifests.append((current_suite_dir, run_entries))

    sampled_records: list[dict] = []
    globally_used_qids: set[str] = set()
    source_map = {
        "solved": ["full_v2_executable_oracle", "full_dual_loop", "loop_a_only"],
        "spec_induced": ["full_v2_executable_oracle", "full_dual_loop", "loop_b_only", "loop_a_only"],
        "implementation_induced": ["full_v2_executable_oracle", "full_dual_loop", "loop_a_only", "loop_b_only"],
    }

    for label, preferred_runs in source_map.items():
        pool = _collect_pool(
            label=label,
            preferred_runs=preferred_runs,
            suite_manifests=suite_manifests,
            globally_used_qids=globally_used_qids,
        )
        rng.shuffle(pool)
        for idx, (source_suite_name, run_name, trace) in enumerate(pool[: args.per_label], start=1):
            record = _build_record(trace, source_run=run_name, source_suite=source_suite_name)
            record["audit_id"] = f"{label}-{idx:02d}"
            globally_used_qids.add(record["question_id"])
            sampled_records.append(record)

    blind_order = list(range(len(sampled_records)))
    rng.shuffle(blind_order)
    for blind_rank, record_index in enumerate(blind_order, start=1):
        sampled_records[record_index]["blind_item_id"] = f"BLIND-{blind_rank:03d}"

    key_sheet_path = output_dir / "audit_sheet_key.csv"
    legacy_sheet_path = output_dir / "audit_sheet.csv"
    for target_path in (key_sheet_path, legacy_sheet_path):
        with open(target_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(sampled_records[0].keys()) if sampled_records else []
            )
            if sampled_records:
                writer.writeheader()
                for record in sampled_records:
                    writer.writerow(record)

    annotator_a_path = output_dir / "audit_sheet_blinded_annotator_A.csv"
    annotator_b_path = output_dir / "audit_sheet_blinded_annotator_B.csv"
    if sampled_records:
        _write_blinded_csv(annotator_a_path, sampled_records, rng=random.Random(args.seed + 101))
        _write_blinded_csv(annotator_b_path, sampled_records, rng=random.Random(args.seed + 202))

    with open(output_dir / "audit_samples.jsonl", "w", encoding="utf-8") as f:
        for record in sampled_records:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")

    summary = {
        "suite_dir": str(suite_dir),
        "extra_suite_dirs": [str(path) for path in extra_suite_dirs],
        "output_dir": str(output_dir),
        "num_samples": len(sampled_records),
        "unique_question_ids": len(globally_used_qids),
        "counts_by_label": {
            label: sum(1 for record in sampled_records if record["failure_attribution"] == label)
            for label in source_map
        },
        "audit_sheet_key": str(key_sheet_path),
        "blinded_annotator_a_sheet": str(annotator_a_path),
        "blinded_annotator_b_sheet": str(annotator_b_path),
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)

    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
