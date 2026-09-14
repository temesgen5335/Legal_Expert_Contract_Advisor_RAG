"""Baseline RAGAS evaluation for the served Contract Advisor pipeline.

Every Q&A pair from a ground-truth sheet is run through the *same*
`configure_retrieval_chain` the Flask app serves. The answer **and** the retrieved
contexts are captured, assembled into the `datasets.Dataset` shape ragas>=0.1 requires,
and scored on all four metrics -- the retriever pair (`context_precision`,
`context_recall`) and the generator pair (`faithfulness`, `answer_relevancy`).

Producing this table is the project's missing deliverable. The earlier attempt failed
because it handed `evaluate()` a plain list of answer strings and discarded the retrieved
contexts; see `build_eval_dataset` below.

The chat model and embeddings come from `scripts/providers.py`, so this runs against
whichever provider is configured -- Groq, Gemini, Cerebras, OpenRouter, GitHub Models,
Qwen, Anthropic, a local Ollama/vLLM server, or OpenAI. See `python -m scripts.providers`
for what the current environment resolves to.

Usage:
    python scripts/evaluation.py \
        --contract "data/sample/northwind_advisory_agreement.pdf" \
        --qna      "data/sample/northwind_advisory_qna.csv" \
        --out      "evaluation/baseline_scores.csv"
"""

import argparse
import json
import logging
import os
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# `flask/` is a plain directory, not a package, and its name collides with the Flask
# library -- so put it on sys.path and import `rag_app` directly (the way flask/app.py
# does). The previous `from backend.rag_app import ...` named a `backend/` directory that
# has never existed in this repo, so this module raised ImportError before it could do
# anything at all.
for _entry in (REPO_ROOT, REPO_ROOT / "flask"):
    if str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
LOGGER = logging.getLogger("evaluation")

# The four columns ragas 0.1.x validates against. `faithfulness` and `answer_relevancy`
# need question/answer/contexts; `context_precision` and `context_recall` need
# question/contexts/ground_truth. Note `ground_truth` is a *string* -- the plural
# `ground_truths` list form is deprecated.
REQUIRED_COLUMNS = ("question", "answer", "contexts", "ground_truth")


def build_eval_dataset(records):
    """Assemble evaluation records into the Dataset that ragas>=0.1 expects.

    `records` is an iterable of dicts keyed question / answer / contexts / ground_truth.

    This is the step the original notebook got wrong. Cell 28 called
    `evaluate([prediction['result'] for prediction in predictions], ...)` -- a plain
    Python list of answer strings -- which raised
    `AttributeError: 'list' object has no attribute 'rename_columns'`. The retrieved
    contexts were dropped in cell 20, so the two retriever metrics had no input even if
    the type had been right.
    """
    from datasets import Dataset, Features, Sequence, Value

    records = list(records)
    if not records:
        raise ValueError("no evaluation records to score")

    columns = {name: [] for name in REQUIRED_COLUMNS}
    for index, record in enumerate(records):
        missing = [name for name in REQUIRED_COLUMNS if name not in record]
        if missing:
            raise ValueError(f"record {index} is missing {missing}")

        contexts = [str(chunk) for chunk in record["contexts"]]
        columns["question"].append(str(record["question"]))
        columns["answer"].append(str(record["answer"]))
        columns["contexts"].append(contexts)                      # list[str] per row
        columns["ground_truth"].append(str(record["ground_truth"]))  # str, not list

    # Declare the schema explicitly rather than letting datasets infer it. Inference reads
    # the inner type of `contexts` from the data, so a row whose retrieval returned nothing
    # (contexts == []) yields a Sequence with a null element type -- which ragas rejects
    # with "should be of type Sequence[string]". That never surfaced while scoring the
    # whole set at once (other rows supplied the string type), but scoring row-by-row a
    # single empty-contexts row would crash the run. Pinning the type keeps such a row
    # scoreable (as the retrieval miss it is).
    features = Features({
        "question": Value("string"),
        "answer": Value("string"),
        "contexts": Sequence(Value("string")),
        "ground_truth": Value("string"),
    })
    return Dataset.from_dict(columns, features=features)


def to_file_storage(path):
    """Wrap a file on disk as the FileStorage the served pipeline accepts.

    The evaluation deliberately goes through the upload path rather than around it, so
    the scores describe the pipeline users actually hit.
    """
    from werkzeug.datastructures import FileStorage

    path = pathlib.Path(path)
    content_types = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".doc": "application/msword",
        ".txt": "text/plain",
        ".epub": "application/epub+zip",
    }
    return FileStorage(
        stream=path.open("rb"),
        filename=path.name,
        content_type=content_types.get(path.suffix.lower(), "application/octet-stream"),
    )


def load_prediction_cache(cache_path):
    """Read cached predictions into a dict keyed by question.

    Predictions are the token-expensive half of the run (each one indexes nothing but
    fires a retrieval + a generation call). A killed run used to throw all of them away;
    caching them means a re-run -- after a rate-limit cap, a crash, or just to re-score --
    spends nothing regenerating answers it already has.
    """
    cache = {}
    if cache_path.exists():
        with cache_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                cache[record["question"]] = record
        LOGGER.info("loaded %d cached prediction(s) from %s", len(cache), cache_path.name)
    return cache


def collect_predictions(contract_path, examples, cache_path=None):
    """Return a prediction record per example, running the chain only for cache misses.

    Records are keyed question / answer / contexts / ground_truth. Cached predictions are
    reused as-is; only the missing ones touch the pipeline. Each fresh prediction is
    appended to the cache the instant it is produced, so a run killed mid-way (a token cap
    fires here just as easily as in scoring) still banks every answer it managed to get.
    """
    cache = load_prediction_cache(cache_path) if cache_path else {}

    missing = [ex for ex in examples if ex["question"] not in cache]
    if not missing:
        LOGGER.info("all %d prediction(s) served from cache -- pipeline not invoked",
                    len(examples))
        return [cache[ex["question"]] for ex in examples]

    import rag_app

    handle = to_file_storage(contract_path)
    try:
        # Index once for the whole run -- not once per question.
        chain = rag_app.configure_retrieval_chain([handle])
    finally:
        handle.close()

    empty_contexts = 0
    sink = cache_path.open("a", encoding="utf-8") if cache_path else None
    try:
        for position, example in enumerate(missing, start=1):
            # Each evaluation question must be independent. The chain carries its own
            # conversation memory, so clear it between questions -- otherwise the previous
            # answer leaks into this one's context and contaminates the score.
            chain.memory.clear()

            question = example["question"]
            LOGGER.info("predict [%d/%d] %s", position, len(missing), question[:90])
            result = chain({"question": question})

            contexts = [doc.page_content for doc in result.get("source_documents", [])]
            if not contexts:
                empty_contexts += 1
                LOGGER.warning(
                    "no context survived the EmbeddingsFilter threshold for '%s' -- the "
                    "retriever metrics cannot score this row",
                    question[:60],
                )

            record = {
                "question": question,
                "answer": result["answer"],
                "contexts": contexts,
                "ground_truth": example["ground_truth"],
            }
            cache[question] = record
            if sink:
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
    finally:
        if sink:
            sink.close()

    if empty_contexts:
        LOGGER.warning(
            "%d/%d newly predicted questions retrieved nothing -- lower the "
            "EmbeddingsFilter threshold via EMBEDDINGS_FILTER_THRESHOLD (currently %s)",
            empty_contexts,
            len(missing),
            os.environ.get("EMBEDDINGS_FILTER_THRESHOLD", "0.3"),
        )
    return [cache[ex["question"]] for ex in examples]


def score_dataset(dataset, raise_exceptions=False):
    """Score the assembled dataset on all four RAGAS metrics.

    The metrics are themselves LLM-judged, so the judge is passed explicitly. Left to
    itself ragas constructs its own `ChatOpenAI`/`OpenAIEmbeddings` -- which would mean a
    pipeline running happily on Groq or a local model still failed at scoring time, or
    silently billed a different provider than the one under test.
    """
    from ragas import evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )
    from ragas.run_config import RunConfig

    from scripts.providers import build_chat_model, build_embeddings

    # ragas fans out one job per (row, metric) and defaults to 16 concurrent workers with
    # a 60s per-job timeout. Against a rate-limited free tier (Groq answers 429 and the
    # OpenAI client backs off ~12s per retry) that timeout fires before the retry lands,
    # so faithfulness and answer_relevancy -- the metrics that make the most LLM calls --
    # come back NaN. Throttle the fan-out and widen the timeout so the backoff can finish.
    # Both are env-tunable: raise the workers on a paid tier, lower them if you still 429.
    run_config = RunConfig(
        max_workers=int(os.environ.get("RAGAS_MAX_WORKERS", "2")),
        timeout=int(os.environ.get("RAGAS_TIMEOUT", "300")),
        max_wait=int(os.environ.get("RAGAS_MAX_WAIT", "90")),
    )

    # answer_relevancy generates `strictness` questions from the answer in ONE call by
    # setting the OpenAI `n` parameter. Groq (and several other OpenAI-compatible
    # endpoints) reject n>1 outright -- "'n' : number must be at most 1" -- which 400s
    # every call and leaves the metric NaN. Default to 1 so it works everywhere; raise it
    # (ragas's default is 3, a steadier estimate) on a provider that supports n>1.
    answer_relevancy.strictness = int(
        os.environ.get("RAGAS_ANSWER_RELEVANCY_STRICTNESS", "1")
    )

    return evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=build_chat_model(temperature=0),
        embeddings=build_embeddings(),
        run_config=run_config,
        raise_exceptions=raise_exceptions,
    )


# The metric columns ragas adds to the per-row frame, in report order.
METRIC_COLUMNS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")

# Metrics that need no retrieved context, so they should score even for a retrieval miss.
CONTEXT_FREE_METRICS = frozenset({"answer_relevancy"})


def already_scored_questions(out_path):
    """Return the set of questions already present in an incremental score CSV."""
    if not out_path.exists():
        return set()
    import pandas as pd

    frame = pd.read_csv(out_path)
    if "question" not in frame.columns:
        return set()
    return set(frame["question"].astype(str))


def score_incrementally(records, out_path, batch=None):
    """Score unscored rows one at a time, appending each to `out_path` as it lands.

    Row-at-a-time is the unit of resumability: a token cap or a crash costs at most the
    row in flight, and every row scored before it is already on disk. `batch` caps how
    many *new* rows this run scores, so the work can be spread across several days of a
    daily-limited free tier -- run again tomorrow and it picks up where it stopped.
    Returns (scored_this_run, remaining_after).
    """
    import pandas as pd

    done = already_scored_questions(out_path)
    pending = [r for r in records if r["question"] not in done]
    if not pending:
        LOGGER.info("all %d row(s) already scored in %s", len(records), out_path.name)
        return 0, 0

    todo = pending if batch is None else pending[:batch]
    LOGGER.info(
        "%d row(s) already scored, %d pending; scoring %d this run",
        len(done), len(pending), len(todo),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored = 0
    for position, record in enumerate(todo, start=1):
        LOGGER.info("score [%d/%d] %s", position, len(todo), record["question"][:80])
        dataset = build_eval_dataset([record])
        result = score_dataset(dataset)
        row = result.to_pandas()

        # A NaN metric is either a transient failure (daily token cap / a timeout that
        # score_dataset swallowed) or a genuine, permanent result -- told apart by which
        # metrics *should* have a value for this row. When contexts were retrieved, all
        # four should; when retrieval returned nothing, only the context-free metrics
        # (answer_relevancy) should -- the context metrics are legitimately blank and must
        # not be retried forever. A NaN among the *expected* metrics means a transient
        # failure: don't persist it (that bakes the failure in as "scored"), stop and let a
        # re-run pick it up. Otherwise persist honestly and move on.
        had_contexts = bool(record.get("contexts"))
        present = [c for c in METRIC_COLUMNS if c in row.columns]
        expected = present if had_contexts else [c for c in present if c in CONTEXT_FREE_METRICS]
        if expected and row[expected].isna().any(axis=None):
            failed = [c for c in expected if bool(row[c].isna().any())]
            LOGGER.warning(
                "row not scored (NaN in %s) -- likely the daily token cap or a timeout. "
                "Stopping; re-run to retry this row once budget is back.",
                ", ".join(failed),
            )
            break
        if not had_contexts:
            LOGGER.warning(
                "'%s' retrieved no context -- recording it as a retrieval miss "
                "(context metrics will be blank for this row)",
                record["question"][:60],
            )

        # Append with a header only when the file is new, so repeated runs concatenate.
        write_header = not out_path.exists()
        row.to_csv(out_path, mode="a", header=write_header, index=False)
        scored += 1

    remaining = len(pending) - scored
    return scored, remaining


def summarize(out_path):
    """Print the mean of each metric over every row scored so far."""
    import pandas as pd

    frame = pd.read_csv(out_path)
    print("\n=== RAGAS baseline (mean over %d scored row(s)) ===" % len(frame))
    for column in METRIC_COLUMNS:
        if column in frame.columns:
            value = frame[column].astype(float).mean(skipna=True)
            print(f"  {column:<20} {value:.4f}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # The defaults are the tracked synthetic specimen, so a fresh clone can produce a
    # score table with nothing but a provider key. Point them at the real corpus with
    # --contract / --qna once you have it.
    parser.add_argument(
        "--contract",
        default="data/sample/northwind_advisory_agreement.pdf",
        help="contract to index, relative to the repo root",
    )
    parser.add_argument(
        "--qna",
        default="data/sample/northwind_advisory_qna.csv",
        help="ground-truth Q&A sheet (CSV), relative to the repo root",
    )
    parser.add_argument(
        "--out",
        default="evaluation/baseline_scores.csv",
        help="where to write the per-question score table",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="consider only the first N questions from the Q&A sheet",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="score at most N *new* rows this run, then stop (resume later to do more). "
             "Lets a run fit inside a daily token budget; omit to score everything.",
    )
    parser.add_argument(
        "--predictions",
        default="evaluation/predictions.jsonl",
        help="where cached predictions (answer + contexts per question) live, so a "
             "re-run does not pay to regenerate them. Delete this file to force a rebuild.",
    )
    return parser.parse_args(argv)


def resolve(path):
    """Interpret a path relative to the repo root, so cwd does not matter."""
    candidate = pathlib.Path(path)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def main(argv=None):
    args = parse_args(argv)

    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv())

    # Resolve the provider before doing any work, and say which one won. Constructing
    # nothing here means a misconfiguration is reported in full rather than surfacing as
    # an auth error twenty API calls in.
    from scripts.providers import describe, resolve_chat, settings_from_env

    settings = settings_from_env()
    if not resolve_chat(settings).chosen:
        raise SystemExit(
            "no LLM provider is configured.\n\n"
            + describe(settings)
            + "\n\nSet any one provider key in a .env file at the repo root, or point "
              "CUSTOM_LLM_BASE_URL at a local OpenAI-compatible server."
        )
    print(describe(settings) + "\n")

    contract_path, qna_path = resolve(args.contract), resolve(args.qna)
    missing = [str(p) for p in (contract_path, qna_path) if not p.exists()]
    if missing:
        raise SystemExit(
            "cannot find:\n  "
            + "\n  ".join(missing)
            + "\n\nThe specimen PDF is generated, not committed -- run "
            "`python scripts/make_sample_corpus.py` first. Real contracts are gitignored, "
            "so point --contract and --qna at the corpus on your machine."
        )

    import nest_asyncio

    nest_asyncio.apply()

    from scripts.utils import load_qna_data

    examples = load_qna_data(str(qna_path))
    if args.limit:
        examples = examples[: args.limit]
    LOGGER.info("evaluating %d question(s) against %s", len(examples), contract_path.name)

    out_path = resolve(args.out)
    cache_path = resolve(args.predictions)

    # Phase 1: predictions (cached). Cheap to re-enter -- only cache misses hit the LLM.
    records = collect_predictions(contract_path, examples, cache_path=cache_path)

    # Phase 2: scoring (resumable, optionally batched). Each row is banked as it lands.
    scored, remaining = score_incrementally(records, out_path, batch=args.batch)

    summarize(out_path)
    print(f"\nper-question table -> {out_path}")
    if remaining:
        print(
            f"\n{remaining} row(s) still unscored. Re-run the same command "
            "(optionally after the daily token limit resets) to continue -- predictions "
            "are cached and scored rows are skipped."
        )
    return scored, remaining


if __name__ == "__main__":
    main()
