# Specimen corpus

A synthetic contract and its ground-truth Q&A sheet, written as a test fixture for the
RAG pipeline. **Everything in it is invented** — the parties, dates, sums and terms. It
records no real transaction and no person or company named in it exists. It is not legal
advice and must not be used as a template for a real agreement.

It exists because the real corpus (`data/evaluation_set/`, `data/contracts/`,
`data/Q&A/`) is gitignored, so a fresh clone had no way to run the pipeline or the
evaluation at all.

## Files

| File | Tracked | What it is |
|---|---|---|
| `northwind_advisory_agreement.txt` | yes | The contract. Plain text, so it diffs. |
| `northwind_advisory_qna.csv` | yes | 24 rows — 12 adversarial pairs. |
| `northwind_advisory_agreement.pdf` | no | Generated; the pipeline's default input. |

Generate the PDF (and optionally a `.docx`):

```bash
python scripts/make_sample_corpus.py --check      # --check parses it back with pdfminer
python scripts/make_sample_corpus.py --docx
```

## Why it is shaped like this

The contract mimics the structure of the real evaluation contract — an Advisory Services
Agreement with numbered sections — for two reasons. Section numbers make clause citation
(`"See Section 3.01"`) meaningful, and section-scoped facts give the retriever something
to actually discriminate between.

The Q&A sheet copies the real corpus's **adversarial pair** design: each main question is
followed by a trap whose correct answer is a bare **"No."** Half the rows are such traps.

```
What is the Advisor's hourly fee?               -> USD 180 per hour. (Section 3.01)
Is the Advisor entitled to an overtime premium? -> No. (Section 3.04)
```

Answering the trap needs two things the metrics are meant to measure: the retriever must
surface a *different* clause than the one that answered the main question, and the
generator must be willing to say no instead of paraphrasing whatever it retrieved. A
pipeline that scores well on the main questions and badly on the traps is the exact
failure mode this project was built to detect — and it is invisible without the scores.

Several traps are deliberately answerable only by combining two clauses — the liability
cap in `9.02` against its carve-outs in `9.03`, the receipt rule in `4.03` against the
pre-approval threshold in `4.02`.

## Scoring against it

```bash
python scripts/evaluation.py --limit 4          # cheap smoke test
python scripts/evaluation.py                   # all 24 rows
```

The scores are **not** a benchmark of the real corpus and should never be reported as
one. This document is short, clean and machine-generated; a 76-page scanned agreement is
a different retrieval problem. Use it to prove the harness runs and to catch regressions.
