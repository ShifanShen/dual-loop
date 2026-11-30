import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline Best-of-K Pareto slicer: evaluates K-prefixes (e.g. 1,2,4,8,11,16,24) "
            "from a single Best-of-N trace file without extra GPU calls."
        )
    )
    parser.add_argument("--traces_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--release_version", type=str, default="release_v6")
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--k_values", type=str, default="1,2,4,8,11,16,24")
    parser.add_argument("--timeout", type=int, default=6)
    parser.add_argument("--num_process_evaluate", type=int, default=8)
    return parser.parse_args()


def select_best_from_prefix(candidates: list[dict[str, Any]], k: int) -> dict[str, Any]:
    prefix = candidates[: max(1, k)]
    if not prefix:
        return {"code": "", "passed": False, "total_tokens": 0, "candidate_index": 1}
    sig_counts = Counter(
        str(item.get("output_sig", "")) for item in prefix if str(item.get("code", "")).strip()
    )
    chosen = min(
        prefix,
        key=lambda item: (
            *tuple(item.get("feedback_rank") or [1, 0]),
            -sig_counts.get(str(item.get("output_sig", "")), 0),
            int(item.get("candidate_index", 1)),
        ),
    )
    prefix_tokens = sum(int(item.get("total_tokens", 0) or 0) for item in prefix)
    return {
        "code": str(chosen.get("code", "")),
        "public_passed": bool(chosen.get("passed", False)),
        "selected_index": int(chosen.get("candidate_index", 1)),
        "prefix_candidates_evaluated": len(prefix),
        "prefix_total_tokens": prefix_tokens,
    }


def compute_pareto_rows_from_results(
    traces: list[dict[str, Any]],
    k_list: list[int],
    private_pass_lookup: dict[tuple[str, str], bool],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n_probs = max(1, len(traces))

    for k in k_list:
        solved = 0
        pub_pass_only = 0
        total_tokens_sum = 0
        total_cands_sum = 0
        for trace in traces:
            qid = str(trace.get("question_id", ""))
            bon = ((trace.get("effectiveness") or {}).get("best_of_n") or {})
            candidates = list(bon.get("candidates") or [])
            if not candidates:
                candidates = [
                    {
                        "candidate_index": 1,
                        "code": str(trace.get("final_code", "")),
                        "passed": bool(trace.get("passed", False)),
                        "feedback_rank": [0 if trace.get("passed") else 1],
                        "output_sig": "__PUBLIC_PASSED__" if trace.get("passed") else "",
                        "total_tokens": int((trace.get("token_usage") or {}).get("total_tokens", 0)),
                    }
                ]
            picked = select_best_from_prefix(candidates, k)
            code = picked["code"]
            pub_ok = picked["public_passed"]
            priv_ok = bool(private_pass_lookup.get((qid, code), False))
            if pub_ok:
                pub_pass_only += 1
            if pub_ok and priv_ok:
                solved += 1
            total_tokens_sum += int(picked["prefix_total_tokens"])
            total_cands_sum += int(picked["prefix_candidates_evaluated"])

        rows.append(
            {
                "k_budget": k,
                "method_label": "Direct@1" if k == 1 else f"Best-of-{k} (Public Verifier)",
                "num_problems": len(traces),
                "solved_count": solved,
                "final_pass_rate": round(solved / n_probs, 6),
                "public_pass_count": pub_pass_only,
                "public_pass_rate": round(pub_pass_only / n_probs, 6),
                "average_candidates_used": round(total_cands_sum / n_probs, 4),
                "average_total_tokens": round(total_tokens_sum / n_probs, 2),
            }
        )
    return rows


def main() -> None:
    args = parse_args()
    with open(args.traces_path, "r", encoding="utf-8") as f:
        traces = json.load(f)

    k_list = sorted({int(x.strip()) for x in args.k_values.split(",") if x.strip()})
    max_avail = max(
        (
            len(((t.get("effectiveness") or {}).get("best_of_n") or {}).get("candidates") or [1])
            for t in traces
        ),
        default=1,
    )
    k_list = [k for k in k_list if 1 <= k <= max_avail] or [1]

    from lcb_runner.benchmarks.code_generation import load_code_generation_dataset
    from lcb_runner.evaluation import codegen_metrics

    dataset = load_code_generation_dataset(
        args.release_version,
        dataset_path=args.dataset_path,
    )
    prob_by_qid = {str(p.question_id): p for p in dataset}

    # Collect unique (qid, selected_code) pairs across all K values so each unique program is evaluated once
    eval_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for trace in traces:
        qid = str(trace.get("question_id", ""))
        if qid not in prob_by_qid:
            continue
        candidates = list((((trace.get("effectiveness") or {}).get("best_of_n") or {}).get("candidates")) or [])
        for k in k_list:
            picked = select_best_from_prefix(candidates, k) if candidates else {"code": str(trace.get("final_code", ""))}
            key = (qid, str(picked["code"]))
            if key not in seen_pairs:
                seen_pairs.add(key)
                eval_pairs.append(key)

    samples = [prob_by_qid[qid].get_final_evaluation_sample() for qid, _ in eval_pairs]
    generations = [[code] for _, code in eval_pairs]
    metrics = codegen_metrics(
        samples,
        generations,
        k_list=[1],
        num_process_evaluate=args.num_process_evaluate,
        timeout=args.timeout,
        debug=False,
    )
    raw_results = metrics[1] if len(metrics) > 1 else {}
    private_lookup: dict[tuple[str, str], bool] = {}
    for idx, pair in enumerate(eval_pairs):
        per_gen = raw_results.get(idx, [])
        first = per_gen[0] if per_gen else []
        if not isinstance(first, list):
            first = [first]
        private_lookup[pair] = bool(first) and all(item is True for item in first)

    rows = compute_pareto_rows_from_results(traces, k_list, private_lookup)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "best_of_k_pareto.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    with open(out_dir / "best_of_k_pareto.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=True)
    print(json.dumps({"pareto_csv": str(csv_path), "rows": rows}, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
