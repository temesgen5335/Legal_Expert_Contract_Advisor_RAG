"""Tests that the specimen corpus and its ground truth stay in agreement.

A ground-truth sheet that has drifted from its contract is worse than no sheet: the
scores it produces look valid and measure nothing. These checks are stdlib-only, so they
run before anything is installed.

Run directly:      python tests/test_sample_corpus.py
Or under pytest:   pytest tests/test_sample_corpus.py
"""

import csv
import pathlib
import re
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "data" / "sample"
CONTRACT = SAMPLE_DIR / "northwind_advisory_agreement.txt"
QNA = SAMPLE_DIR / "northwind_advisory_qna.csv"


def _rows():
    with open(QNA, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_the_corpus_is_present_and_tracked():
    assert CONTRACT.exists(), f"missing {CONTRACT}"
    assert QNA.exists(), f"missing {QNA}"


def test_the_contract_is_marked_as_a_specimen():
    """It is a legal-document-shaped artifact, so it must say what it is on its face."""
    head = CONTRACT.read_text(encoding="utf-8")[:400].upper()
    assert "SPECIMEN" in head
    assert "NOT A REAL AGREEMENT" in head


def test_the_contract_is_ascii_so_the_pdf_writer_can_render_it():
    """`_pdf_text` encodes latin-1 with replacement; a stray smart quote would be lost
    silently, and the loss would show up as a retrieval miss, not an error."""
    text = CONTRACT.read_text(encoding="utf-8")
    offenders = sorted({ch for ch in text if ord(ch) > 127})
    assert not offenders, f"non-ASCII characters in the specimen: {offenders}"


def test_every_cited_section_exists_in_the_contract():
    """Each answer cites a clause. If the citation does not resolve, the answer is wrong.

    This is the check that catches an edited contract with a stale Q&A sheet.
    """
    text = CONTRACT.read_text(encoding="utf-8")
    missing = []
    for row in _rows():
        for section in re.findall(r"\(Section (\d+\.\d+)\)", row["Answer"]):
            # Section bodies are headed by the bare number, e.g. "3.01  Fees."
            if not re.search(rf"^{re.escape(section)}\s", text, re.MULTILINE):
                missing.append((section, row["Question"][:50]))
    assert not missing, f"answers cite sections that do not exist: {missing}"


def test_rows_are_adversarial_pairs():
    """Main question, then a trap. The sheet's whole design is this alternation."""
    rows = _rows()
    assert len(rows) % 2 == 0, "rows should come in pairs"
    traps = rows[1::2]
    assert all(row["Answer"].startswith("No.") for row in traps), \
        "every second row should be a trap answered 'No.'"
    assert len(traps) == len(rows) // 2


def test_half_the_answers_are_a_bare_no():
    """The property that makes this corpus able to catch a model that never refuses."""
    rows = _rows()
    no_rows = [r for r in rows if r["Answer"].startswith("No.")]
    assert len(no_rows) == len(rows) // 2, f"{len(no_rows)} of {len(rows)}"


def test_no_question_or_answer_is_empty():
    for index, row in enumerate(_rows()):
        assert row["Question"].strip(), f"row {index} has no question"
        assert row["Answer"].strip(), f"row {index} has no answer"


def test_questions_are_unique():
    """A duplicated question double-weights one clause in the score."""
    questions = [row["Question"] for row in _rows()]
    duplicates = {q for q in questions if questions.count(q) > 1}
    assert not duplicates, f"duplicate questions: {duplicates}"


def test_headers_are_the_canonical_singular_spelling():
    """`Question`/`Answer` is what the notebooks wrote and what utils prefers."""
    with open(QNA, newline="", encoding="utf-8") as fh:
        assert next(csv.reader(fh)) == ["Question", "Answer"]


def test_the_contract_is_long_enough_to_chunk():
    """At 1500/200 a one-chunk document makes retrieval meaningless -- there is nothing
    to choose between, which is precisely the bug this corpus is meant to exercise."""
    assert len(CONTRACT.read_text(encoding="utf-8")) > 6000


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
