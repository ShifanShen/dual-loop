import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a deterministic difficulty/platform-stratified subset of LiveCodeBench "
            "(default N=300) for cross-backbone and 32B scale-up experiments."
        )
    )
    parser.add_argument("--release_version", type=str, default="release_v6")
    parser.add_argument("--dataset_path", type=str, default=None)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--hard_only", action="store_true")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output_json", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from lcb_runner.benchmarks.code_generation import load_code_generation_dataset

    dataset = sorted(
        load_code_generation_dataset(args.release_version, dataset_path=args.dataset_path),
        key=lambda p: str(p.question_id),
    )
    if args.hard_only:
        dataset = [p for p in dataset if p.difficulty.value == "hard"]

    total = len(dataset)
    target = min(args.count, total)
    rng = random.Random(args.seed)

    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for prob in dataset:
        key = (prob.difficulty.value, prob.platform.value)
        strata[key].append(str(prob.question_id))

    for qids in strata.values():
        rng.shuffle(qids)

    selected: list[str] = []
    remainders: list[tuple[float, tuple[str, str]]] = []
    for key, qids in sorted(strata.items()):
        exact = len(qids) * (target / max(total, 1))
        take = min(len(qids), int(exact))
        selected.extend(qids[:take])
        qids[:] = qids[take:]
        remainders.append((exact - take, key))

    remainders.sort(reverse=True)
    for _, key in remainders:
        if len(selected) >= target:
            break
        if strata[key]:
            selected.append(strata[key].pop(0))

    selected = sorted(selected[:target])
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "release_version": args.release_version,
        "seed": args.seed,
        "hard_only": args.hard_only,
        "total_pool": total,
        "selected_count": len(selected),
        "question_ids_csv": ",".join(selected),
        "question_ids": selected,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)
    print(json.dumps({"output_json": str(out_path), "selected_count": len(selected)}, indent=2))


if __name__ == "__main__":
    main()
