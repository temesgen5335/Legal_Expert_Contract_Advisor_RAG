"""Tests for the RAGAS dataset assembly in scripts/evaluation.py.

This covers the exact defect that kept this project from ever producing a score:
`evaluate()` was handed a plain list of answer strings, and the retrieved contexts were
dropped before the call. These tests need no API key and make no network calls.

Run directly:      python tests/test_eval_dataset.py
Or under pytest:   pytest tests/test_eval_dataset.py
"""

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluation import REQUIRED_COLUMNS, build_eval_dataset

RECORDS = [
    {
        "question": "How much is the escrow amount?",
        "answer": "The escrow amount is $1,000,000.",
        "contexts": [
            "Section 2.3 Escrow. An amount equal to $1,000,000 shall be deposited.",
            "Section 2.4 Retention. The Retention Amount shall be $2,000,000.",
        ],
        "ground_truth": "$1,000,000",
    },
    {
        # the adversarial follow-up: correct answer is a bare "No"
        "question": "Is the escrow amount greater than the Retention Amount?",
        "answer": "No.",
        "contexts": ["Section 2.4 Retention. The Retention Amount shall be $2,000,000."],
        "ground_truth": "No",
    },
]


def test_dataset_has_the_four_columns_ragas_validates():
    dataset = build_eval_dataset(RECORDS)
    assert set(dataset.column_names) == set(REQUIRED_COLUMNS)
    assert dataset.num_rows == len(RECORDS)


def test_contexts_are_kept_and_ground_truth_is_a_string():
    """The two shape rules ragas>=0.1 enforces."""
    dataset = build_eval_dataset(RECORDS)
    row = dataset[0]
    # contexts survive as a list of strings -- the notebook discarded these entirely,
    # which left context_precision and context_recall with no input.
    assert isinstance(row["contexts"], list)
    assert all(isinstance(chunk, str) for chunk in row["contexts"])
    assert len(row["contexts"]) == 2
    # ground_truth is a bare string; the plural `ground_truths` list form is deprecated.
    assert isinstance(row["ground_truth"], str)
    assert row["ground_truth"] == "$1,000,000"


def test_incomplete_record_is_rejected_with_a_useful_message():
    broken = [dict(RECORDS[0])]
    del broken[0]["contexts"]
    try:
        build_eval_dataset(broken)
    except ValueError as exc:
        assert "contexts" in str(exc)
    else:
        raise AssertionError("a record missing 'contexts' should not be accepted")


def test_empty_input_is_rejected():
    try:
        build_eval_dataset([])
    except ValueError:
        pass
    else:
        raise AssertionError("an empty record list should not be accepted")


def test_dataset_satisfies_all_four_ragas_metrics():
    """Ask ragas itself whether the dataset is scoreable. No API calls involved."""
    try:
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
        from ragas.validation import validate_column_dtypes, validate_evaluation_modes
    except ImportError:  # pragma: no cover - ragas is optional for this file
        print("  (skipped: ragas not installed)")
        return

    dataset = build_eval_dataset(RECORDS)
    validate_column_dtypes(dataset)
    validate_evaluation_modes(
        dataset, [faithfulness, answer_relevancy, context_precision, context_recall]
    )


if __name__ == "__main__":
    failures = 0
    for name, case in sorted(globals().items()):
        if not name.startswith("test_") or not callable(case):
            continue
        try:
            case()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001 - a tiny standalone runner
            failures += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"\n{'all tests passed' if not failures else f'{failures} failure(s)'}")
    sys.exit(1 if failures else 0)
