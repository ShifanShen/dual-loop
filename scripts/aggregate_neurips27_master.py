import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate all completed NeurIPS 2027 single-4090 stages into master CSV & Markdown."
    )
    parser.add_argument("--master_dir", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    master_dir = Path(args.master_dir)
    stages_dir = master_dir / "stages"
    all_rows: list[dict[str, Any]] = []

    if stages_dir.exists():
        for stage_path in sorted(stages_dir.iterdir()):
            csv_file = stage_path / "rq_results.csv"
            if not csv_file.exists():
                csv_file = stage_path / "rq_results.partial.csv"
            if not csv_file.exists():
                continue
            with open(csv_file, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    all_rows.append(
                        {
                            "stage": stage_path.name,
                            "run_name": row.get("run_name", ""),
                            "model": row.get("model", ""),
                            "benchmark": row.get("release_version", ""),
                            "num_problems": row.get("num_problems", ""),
                            "complete_suite_pass_at_1": row.get(
                                "complete_suite_pass_at_1", row.get("pass_at_1", "")
                            ),
                            "private_pass_at_1": row.get("pass_at_1", ""),
                            "average_llm_calls": row.get("average_llm_calls", ""),
                            "average_total_tokens": row.get("average_total_tokens", ""),
                            "average_elapsed_seconds": row.get("average_elapsed_seconds", ""),
                            "spec_induced_count": row.get("spec_induced_count", ""),
                            "implementation_induced_count": row.get("implementation_induced_count", ""),
                            "unknown_failure_count": row.get("unknown_failure_count", ""),
                        }
                    )

    pareto_json = master_dir / "pareto" / "best_of_k_pareto.json"
    pareto_rows = []
    if pareto_json.exists():
        with open(pareto_json, "r", encoding="utf-8") as f:
            pareto_rows = json.load(f)

    master_csv = master_dir / "master_all_runs.csv"
    if all_rows:
        with open(master_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            for row in all_rows:
                writer.writerow(row)

    md_lines = [
        "# NeurIPS 2027 Dual-Loop v2 — Single-4090 Master Summary",
        "",
        f"- Master directory: `{master_dir}`",
        f"- Total completed run rows: `{len(all_rows)}`",
        "",
        "## 1. Completed Stage Runs",
        "",
        "| Stage | Run | Model | Benchmark | N | Final Pass (Pub+Priv) | Priv Pass | Avg Calls | Avg Tokens | Avg Sec/Prob |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        md_lines.append(
            f"| `{r['stage']}` | `{r['run_name']}` | `{r['model']}` | `{r['benchmark']}` | "
            f"{r['num_problems']} | **{r['complete_suite_pass_at_1']}** | {r['private_pass_at_1']} | {r['average_llm_calls']} | "
            f"{r['average_total_tokens']} | {r['average_elapsed_seconds']} |"
        )

    if pareto_rows:
        md_lines.extend(
            [
                "",
                "## 2. Offline-Sliced Best-of-K Token-Scaling Curve (LCB v6)",
                "",
                "| K | Method | N | Final Pass | Public Pass | Avg Tokens |",
                "|---:|---|---:|---:|---:|---:|",
            ]
        )
        for p in pareto_rows:
            md_lines.append(
                f"| {p['k_budget']} | `{p['method_label']}` | {p['num_problems']} | "
                f"**{p['final_pass_rate']}** | {p['public_pass_rate']} | {p['average_total_tokens']} |"
            )

    summary_md = master_dir / "MASTER_SUMMARY.md"
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(
        json.dumps(
            {
                "master_csv": str(master_csv),
                "master_markdown": str(summary_md),
                "completed_runs": len(all_rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
