import argparse
import csv
import json
import sys
import tarfile
from argparse import Namespace
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lcb_runner.dual_loop.pipeline import DualLoopPipeline, ProblemTrace
from lcb_runner.dual_loop.spec import SpecScore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recalibrate saved Dual-Loop v1 traces using the decoupled v2 residual "
            "attribution logic and evaluate agreement against human_audit.csv."
        )
    )
    parser.add_argument(
        "--traces_archive",
        type=str,
        default="paper/ICLR/experiment_data/main_full/source_traces.tar.gz",
    )
    parser.add_argument(
        "--human_audit_csv",
        type=str,
        default="paper/ICLR/experiment_data/mechanism/human_audit.csv",
    )
    parser.add_argument("--attribution_sas_threshold", type=int, default=78)
    parser.add_argument("--attribution_spec_margin", type=int, default=3)
    return parser.parse_args()


def _load_traces_from_archive(path: Path) -> list[dict]:
    if path.suffixes[-2:] == [".tar", ".gz"]:
        with tarfile.open(path, "r:gz") as tf:
            member = tf.getmembers()[0]
            return json.load(tf.extractfile(member))
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _dict_to_problem_trace(raw: dict) -> ProblemTrace:
    final_score_dict = raw.get("final_spec_score") or {}
    score_obj = SpecScore.from_llm_output(json.dumps(final_score_dict)) if final_score_dict else SpecScore()
    residual_issues = DualLoopPipeline._extract_residual_hard_spec_issues(score_obj)
    return ProblemTrace(
        question_id=str(raw.get("question_id", "")),
        question_title=str(raw.get("question_title", "")),
        pipeline_mode=str(raw.get("pipeline_mode", "full")),
        raw_problem=str(raw.get("raw_problem", "")),
        spec_initial=raw.get("spec_initial"),
        spec_final=raw.get("spec_final"),
        initial_spec_score=raw.get("initial_spec_score"),
        final_spec_score=raw.get("final_spec_score"),
        property_clauses=list(raw.get("property_clauses") or []),
        spec_scores=list(raw.get("spec_scores") or []),
        spec_issue_types=list(raw.get("spec_issue_types") or []),
        residual_spec_issue_types=residual_issues,
        code_initial=str(raw.get("code_initial", "")),
        final_code=str(raw.get("final_code", "")),
        verifier_feedbacks=list(raw.get("verifier_feedbacks") or []),
        effectiveness=dict(raw.get("effectiveness") or {}),
        passed=bool(raw.get("passed", False)),
        repair_iterations=int(raw.get("repair_iterations", 0) or 0),
    )


def main() -> None:
    args = parse_args()
    fake_llm = MagicMock()
    fake_llm.model.model_repr = "recalibrator"
    pipe_args = Namespace(
        output_root="/tmp/dual_loop_recal",
        pipeline_mode="full",
        run_tag="recal",
        attribution_mode="conservative",
        attribution_sas_threshold=args.attribution_sas_threshold,
        attribution_spec_margin=args.attribution_spec_margin,
        spec_score_threshold=90,
    )
    pipeline = DualLoopPipeline(pipe_args, llm=fake_llm)

    raw_traces = _load_traces_from_archive(ROOT / args.traces_archive)
    old_counts = Counter(str(t.get("failure_attribution", "unknown")) for t in raw_traces)
    new_counts = Counter()
    sub_counts = Counter()
    path_counts = Counter()
    by_qid: dict[str, ProblemTrace] = {}

    for raw in raw_traces:
        pt = _dict_to_problem_trace(raw)
        pipeline._finalize_trace(pt)
        new_counts[pt.failure_attribution] += 1
        sub_counts[pt.failure_sub_attribution] += 1
        path_counts[pt.transition_path] += 1
        by_qid[pt.question_id] = pt

    audit_path = ROOT / args.human_audit_csv
    audit_eval = {}
    if audit_path.exists():
        with open(audit_path, "r", encoding="utf-8") as f:
            audit_rows = list(csv.DictReader(f))
        old_agree = 0
        new_agree = 0
        dedup_seen: set[str] = set()
        dedup_total = 0
        dedup_new_agree = 0
        spec_12_reassigned = Counter()

        for row in audit_rows:
            qid = str(row["question_id"])
            row_run = str(row.get("source_run", ""))
            rev_label = str(row["reviewer_attribution_label"]).strip().replace("-", "_")
            if row["reviewer_agrees_with_system"].strip().lower() == "yes":
                old_agree += 1
            if row_run == "full_dual_loop" and qid in by_qid:
                recal_label = by_qid[qid].failure_attribution
            else:
                row_passed = str(row.get("passed", "")).lower() == "true"
                row_issues = [
                    s.strip()
                    for s in str(row.get("spec_issue_types", "")).split(";")
                    if s.strip()
                ]
                pt = _dict_to_problem_trace(
                    {
                        "question_id": qid,
                        "question_title": row.get("question_title", ""),
                        "pipeline_mode": row.get("pipeline_mode", "full"),
                        "passed": row_passed,
                        "initial_spec_score": {"overall": int(row["initial_sas"] or 0)},
                        "final_spec_score": {
                            "overall": int(row["final_sas"] or 0),
                            "issue_types": row_issues,
                        },
                        "spec_issue_types": row_issues,
                        "verifier_feedbacks": [
                            {
                                "passed": False,
                                "error_type": row.get("latest_verifier_signature", "wrong_answer") or "wrong_answer",
                            }
                        ]
                        if not row_passed
                        else [{"passed": True, "error_type": "accepted"}],
                    }
                )
                pipeline._finalize_trace(pt)
                recal_label = pt.failure_attribution

            if row["failure_attribution"] == "spec_induced":
                spec_12_reassigned[recal_label] += 1
            matched = recal_label == rev_label
            if matched:
                new_agree += 1
            if qid not in dedup_seen:
                dedup_seen.add(qid)
                dedup_total += 1
                if matched:
                    dedup_new_agree += 1

        audit_eval = {
            "total_audit_rows": len(audit_rows),
            "v1_strict_agree": f"{old_agree}/{len(audit_rows)} ({round(old_agree / len(audit_rows) * 100, 1)}%)",
            "v2_recalibrated_strict_agree": f"{new_agree}/{len(audit_rows)} ({round(new_agree / len(audit_rows) * 100, 1)}%)",
            "v2_deduplicated_strict_agree": f"{dedup_new_agree}/{dedup_total} ({round(dedup_new_agree / max(dedup_total, 1) * 100, 1)}%)",
            "former_12_spec_induced_reassigned_to": dict(spec_12_reassigned),
        }

    report = {
        "num_traces": len(raw_traces),
        "v1_attribution_counts": dict(old_counts),
        "v2_attribution_counts": dict(new_counts),
        "v2_sub_attribution_counts": dict(sub_counts),
        "v2_objective_transition_paths": dict(path_counts),
        "human_audit_comparison": audit_eval,
    }
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
