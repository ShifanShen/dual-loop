import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert BigCodeBench (full or hard split) into the local "
            "CodeGenerationProblem schema with disjoint public/private tests."
        )
    )
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--subset",
        choices=["hard", "full"],
        default="hard",
        help="BigCodeBench split to prepare ('hard' ~148 tasks or 'full' ~1,140 tasks).",
    )
    parser.add_argument(
        "--source_jsonl",
        type=str,
        default=None,
        help="Optional local JSON/JSONL file. If omitted, loads bigcode/bigcodebench from Hugging Face.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max_public_assertions", type=int, default=2)
    return parser.parse_args()


def _load_raw_records(source_jsonl: str | None, subset: str) -> list[dict[str, Any]]:
    if source_jsonl:
        path = Path(source_jsonl)
        if not path.exists():
            raise FileNotFoundError(path)
        if path.suffix == ".jsonl":
            with open(path, "r", encoding="utf-8") as f:
                return [json.loads(line) for line in f if line.strip()]
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            return list(payload.values())
        return list(payload)

    from datasets import load_dataset

    repo = "bigcode/bigcodebench-hard" if subset == "hard" else "bigcode/bigcodebench"
    ds = load_dataset(repo)
    split_name = sorted(ds.keys())[-1]
    return [dict(item) for item in ds[split_name]]


def _split_unittest_methods(test_code: str, max_public: int) -> tuple[str, str]:
    """Split unittest.TestCase methods into disjoint public feedback vs held-out private suites."""
    try:
        tree = ast.parse(test_code)
    except SyntaxError:
        return "", test_code

    class_node = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef)),
        None,
    )
    if class_node is None:
        return "", test_code

    test_methods = [
        stmt
        for stmt in class_node.body
        if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("test")
    ]
    if len(test_methods) < 2:
        return "", test_code

    pub_count = max(1, min(max_public, len(test_methods) // 3 or 1))
    pub_names = {fn.name for fn in test_methods[:pub_count]}
    priv_names = {fn.name for fn in test_methods[pub_count:]}

    def _filter_class(keep_names: set[str]) -> str:
        cloned = ast.parse(test_code)
        for node in cloned.body:
            if isinstance(node, ast.ClassDef) and node.name == class_node.name:
                node.body = [
                    stmt
                    for stmt in node.body
                    if not (isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("test"))
                    or stmt.name in keep_names
                ]
        return ast.unparse(cloned)

    return _filter_class(pub_names), _filter_class(priv_names)


def _wrap_unittest_harness_case(harness_code: str) -> dict[str, str]:
    """Encode a disjoint unittest.TestCase suite for native execution in testing_util."""
    return {
        "input": harness_code,
        "output": "OK",
        "testtype": "functional",
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    if out_dir.exists() and (out_dir / "dataset_dict.json").exists() and not args.force:
        print(f"BigCodeBench dataset already exists at {out_dir}")
        return

    from datasets import Dataset, DatasetDict

    records = _load_raw_records(args.source_jsonl, args.subset)
    converted: list[dict[str, Any]] = []
    skipped = 0

    for item in records:
        task_id = str(item.get("task_id", "")).strip()
        prompt = str(item.get("complete_prompt") or item.get("instruct_prompt") or "").strip()
        starter = str(item.get("code_prompt") or "").strip()
        test_code = str(item.get("test") or "").strip()
        entry_point = str(item.get("entry_point") or "task_func").strip()
        if not task_id or not prompt or not test_code:
            skipped += 1
            continue

        pub_suite, priv_suite = _split_unittest_methods(
            test_code, max_public=args.max_public_assertions
        )
        if not pub_suite or not priv_suite:
            skipped += 1
            continue

        converted.append(
            {
                "question_title": f"{task_id}:{entry_point}",
                "question_content": prompt,
                "platform": "leetcode",
                "question_id": task_id.replace("/", "_"),
                "contest_id": f"bigcodebench_{args.subset}",
                "contest_date": "2025-01-01T00:00:00",
                "starter_code": starter,
                "difficulty": "hard" if args.subset == "hard" else "medium",
                "public_test_cases": json.dumps([_wrap_unittest_harness_case(pub_suite)]),
                "private_test_cases": json.dumps([_wrap_unittest_harness_case(priv_suite)]),
                "metadata": json.dumps(
                    {
                        "benchmark": f"bigcodebench_{args.subset}",
                        "entry_point": entry_point,
                        "func_name": "__UNITTEST_HARNESS__",
                        "unittest_mode": True,
                    }
                ),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    ds_dict = DatasetDict({"test": Dataset.from_list(converted)})
    ds_dict.save_to_disk(str(out_dir))
    summary = {
        "subset": args.subset,
        "output_dir": str(out_dir),
        "retained_tasks": len(converted),
        "skipped_tasks": skipped,
    }
    with open(out_dir / "conversion_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)
    print(json.dumps(summary, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
