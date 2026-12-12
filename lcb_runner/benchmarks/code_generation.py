import glob
import json
import zlib
import pickle
import base64
import os
from enum import Enum
from datetime import datetime
from dataclasses import dataclass

from datasets import load_dataset, load_from_disk


class Platform(Enum):
    LEETCODE = "leetcode"
    CODEFORCES = "codeforces"
    ATCODER = "atcoder"


class Difficulty(Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class TestType(Enum):
    STDIN = "stdin"
    FUNCTIONAL = "functional"


@dataclass
class Test:
    input: str
    output: str
    testtype: TestType

    def __post_init__(self):
        self.testtype = TestType(self.testtype)
        # if self.testtype == TestType.FUNCTIONAL:
        #     self.input = json.loads(self.input)
        #     self.output = json.loads(self.output)


@dataclass
class CodeGenerationProblem:
    question_title: str
    question_content: str
    platform: Platform
    question_id: str
    contest_id: str
    contest_date: datetime
    starter_code: str
    difficulty: Difficulty
    public_test_cases: list[Test]
    private_test_cases: list[Test]
    metadata: dict

    def __post_init__(self):
        self.platform = Platform(self.platform)
        self.difficulty = Difficulty(self.difficulty)
        self.contest_date = datetime.fromisoformat(self.contest_date)

        self.public_test_cases = json.loads(self.public_test_cases)  # type: ignore
        self.public_test_cases = [Test(**t) for t in self.public_test_cases]

        try:
            self.private_test_cases = json.loads(self.private_test_cases)  # type: ignore
        except:
            self.private_test_cases = json.loads(
                pickle.loads(
                    zlib.decompress(
                        base64.b64decode(self.private_test_cases.encode("utf-8"))  # type: ignore
                    )
                )
            )  # type: ignore
        self.private_test_cases = [Test(**t) for t in self.private_test_cases]

        self.metadata = json.loads(self.metadata)  # type: ignore

    def insert_output(self, output_list: list[str], code_list: list[str]) -> dict:
        return {
            "question_title": self.question_title,
            "question_content": self.question_content,
            "platform": self.platform.value,
            "question_id": self.question_id,
            "contest_id": self.contest_id,
            "contest_date": self.contest_date.isoformat(),
            "starter_code": self.starter_code,
            "difficulty": self.difficulty.value,
            "output_list": output_list,
            "code_list": code_list,
        }

    def insert_output_evaluation(
        self,
        output_list: list[str],
        code_list: list[str],
        graded_list: list[bool],
        **kwargs,
    ) -> dict:
        output = self.insert_output(output_list, code_list)
        output["graded_list"] = graded_list
        output["pass@1"] = graded_list.count(True) / len(graded_list)
        for k, v in kwargs.items():
            output[k] = v
        return output

    def _build_evaluation_sample(self, test_cases: list[Test]):
        return {
            "input_output": json.dumps(
                {
                    "inputs": [t.input for t in test_cases],
                    "outputs": [t.output for t in test_cases],
                    "fn_name": self.metadata.get("func_name", None),
                }
            ),
        }

    def get_feedback_evaluation_sample(self):
        """Tests available to candidate selection and iterative repair."""
        return self._build_evaluation_sample(self.public_test_cases)

    def get_final_evaluation_sample(self):
        """Held-out tests used only after the final program has been selected."""
        return self._build_evaluation_sample(self.private_test_cases)

    def get_evaluation_sample(self):
        """Legacy all-test sample retained for non-dual-loop runners."""
        return self._build_evaluation_sample(
            self.public_test_cases + self.private_test_cases
        )


def _load_local_hf_dataset(dataset_path: str, release_version: str | None = None):
    """Load a local HuggingFace dataset directory robustly across datasets versions."""
    try:
        dataset = load_from_disk(dataset_path)
        if hasattr(dataset, "keys") and "test" in dataset:
            return dataset["test"]
        return dataset
    except Exception:
        pass

    test_subdir = os.path.join(dataset_path, "test")
    if os.path.isdir(test_subdir):
        try:
            return load_from_disk(test_subdir)
        except Exception:
            pass

    if release_version:
        try:
            return load_dataset(
                dataset_path,
                split="test",
                version_tag=release_version,
                trust_remote_code=True,
            )
        except (TypeError, ValueError):
            pass

    try:
        return load_dataset(dataset_path, split="test")
    except Exception:
        arrow_files = sorted(
            glob.glob(os.path.join(test_subdir, "*.arrow"))
            or glob.glob(os.path.join(dataset_path, "*.arrow"))
        )
        if arrow_files:
            return load_dataset("arrow", data_files={"test": arrow_files}, split="test")
        raise


def load_code_generation_dataset(
    release_version="release_v1",
    start_date=None,
    end_date=None,
    dataset_path: str | None = None,
) -> list[CodeGenerationProblem]:
    dataset_path = dataset_path or os.environ.get("DATASET_PATH") or None
    if dataset_path:
        dataset = _load_local_hf_dataset(dataset_path, release_version=release_version)
    else:
        try:
            dataset = load_dataset(
                "livecodebench/code_generation_lite",
                split="test",
                version_tag=release_version,
                trust_remote_code=True,
            )
        except Exception as exc:
            raise ConnectionError(
                "Could not load 'livecodebench/code_generation_lite' from the Hub. "
                "If the server cannot reach Hugging Face, prepare a local dataset "
                "directory with save_to_disk and rerun with --dataset_path <dir> "
                "or export DATASET_PATH=<dir>."
            ) from exc
    dataset = [CodeGenerationProblem(**p) for p in dataset]  # type: ignore
    if start_date is not None:
        p_start_date = datetime.strptime(start_date, "%Y-%m-%d")
        dataset = [e for e in dataset if p_start_date <= e.contest_date]

    if end_date is not None:
        p_end_date = datetime.strptime(end_date, "%Y-%m-%d")
        dataset = [e for e in dataset if e.contest_date <= p_end_date]

    print(f"Loaded {len(dataset)} problems")
    return dataset


def load_code_generation_dataset_not_fast(
    release_version="release_v1",
    dataset_path: str | None = None,
) -> list[CodeGenerationProblem]:
    dataset_path = dataset_path or os.environ.get("DATASET_PATH") or None
    if dataset_path:
        dataset = _load_local_hf_dataset(dataset_path, release_version=None)
    else:
        try:
            dataset = load_dataset("livecodebench/code_generation", split="test")
        except Exception as exc:
            raise ConnectionError(
                "Could not load 'livecodebench/code_generation' from the Hub. "
                "If the server cannot reach Hugging Face, prepare a local dataset "
                "directory with save_to_disk and rerun with --dataset_path <dir> "
                "or export DATASET_PATH=<dir>."
            ) from exc
    dataset = [CodeGenerationProblem(**p) for p in dataset]  # type: ignore
    print(f"Loaded {len(dataset)} problems")
    return dataset


if __name__ == "__main__":
    dataset = load_code_generation_dataset()
