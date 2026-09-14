# Contract Advisor RAG
Build and Evaluate A High-Precision Legal Expert LLM APP

## Overview

This project aims to develop a high-precision legal expert system for contract Q&A using Retrieval-Augmented Generation (RAG). The system leverages advanced natural language processing (NLP) techniques to provide accurate and context-aware answers to questions about legal contracts and integrates a powerful language model with a custom retrieval mechanism to provide accurate and contextually relevant answers to contract-related queries.



## Features

- Q&A pipeline with RAG using Langchain
- Provider-agnostic models: Groq, Gemini, OpenAI, Anthropic, or a local server, plus
  key-free local embeddings (resolved in `scripts/providers.py`)
- Streaming chatbot UI (React) over a session-based Flask API
- Evaluation framework using RAGAS metrics, cached and resumable
- A tracked synthetic corpus so a fresh clone runs with only a provider key

## Folder Structure

    ├── data
    │   └── sample                 # synthetic contract + Q&A (real corpus is gitignored)
    ├── evaluation
    │   ├── data_processing.ipynb
    │   └── ragas.ipynb
    ├── flask
    │   ├── app.py                 # session API: upload, stream chat, history
    │   └── rag_app.py             # the retrieval pipeline (index once, chat many times)
    ├── frontend                   # React + Vite chatbot UI
    ├── notebooks
    ├── scripts
    │   ├── evaluation.py          # RAGAS baseline (cached + resumable)
    │   ├── make_sample_corpus.py  # renders the specimen PDF
    │   ├── providers.py           # provider-agnostic chat + embeddings
    │   └── utils.py
    ├── tests
    ├── requirements.txt
    └── requirements-notebooks.txt


## Installation

1. Clone the repository

```sh
git clone https://github.com/temesgen5335/Legal_Expert_Contract_Advisor_RAG.git
```

2. Navigate to project directory

```sh
cd Legal_Expert_Contract_Advisor_RAG
```

3. Create a virtual environment (Python 3.12 — the pinned langchain 0.2 / ragas 0.1
   stack does not reconcile on 3.13)

```sh
python3.12 -m venv .venv
source .venv/bin/activate  # On Windows, use .venv\Scripts\activate
```

4. Install the dependencies

```sh
pip install -r requirements.txt
# local, key-free embeddings (Groq has no embeddings endpoint). Pinned via -c so torch
# does not drag the langchain stack forward:
pip install -c requirements.txt "langchain-huggingface<0.1" "sentence-transformers>=3.0"
```

5. LLM routing uses the standalone [agentkit](https://github.com/) at
   `personalAgent/src/agentkit` (`agentkit.llm.build_chain`) — the source of truth for
   the provider table, credential-based admission, and ordering. Make it importable:

```sh
pip install -e /path/to/personalAgent          # or:
export AGENTKIT_SRC=/path/to/personalAgent/src  # add the src dir to sys.path
```

`scripts/providers.py` falls back to `AGENTKIT_SRC` (default
`/Users/temesgeng/repos/personalAgent/src`) if agentkit isn't installed, then wraps
agentkit's chosen provider in the LangChain client the pipeline needs. Embeddings are
resolved locally in this repo (agentkit is chat-only).

6. Add a provider key to a `.env` file at the repo root (any one provider):

```sh
echo 'GROQ_API_KEY=gsk_your_key_here' > .env      # or GEMINI_API_KEY / OPENAI_API_KEY / ...
```

## Running the chatbot

Two processes. **Backend** (Flask, port 5000):

```sh
python flask/app.py
```

> On macOS port 5000 is taken by AirPlay Receiver. Either turn it off (System Settings →
> General → AirDrop & Handoff → AirPlay Receiver) or run on another port:
> `PORT=5001 python flask/app.py`.

**Frontend** (React + Vite, port 5173):

```sh
cd frontend
npm install
npm run dev            # if the backend isn't on :5000, use: VITE_API_BASE=http://localhost:5001 npm run dev
```

Open http://localhost:5173. Start a chat one of two ways:

- **From the library** — pick a document already under `data/` (the tracked specimen, or a
  real corpus you drop in).
- **Upload** — drag &amp; drop a contract (PDF/DOCX/TXT/EPUB).

Answers stream back token by token, each with a collapsible **Sources** panel of the
retrieved clauses. Every chat is a **session**: they're listed in the left rail, you can
switch between them, start a **New chat** on another document while the current one stays
open, and history is saved in your browser (survives reload). Point the UI at a deployed
backend with `VITE_API_BASE=https://your-host npm run build`.

### Backend API

| Method | Route | Purpose |
|---|---|---|
| `GET`  | `/api/documents` | list ingestible files under `data/` |
| `POST` | `/api/sessions` | index an upload (`files`) or a library doc (`document` id) → `session_id` |
| `POST` | `/api/chat` | stream an answer (SSE) for `{session_id, question}` |
| `GET`  | `/api/sessions/<id>/messages` | conversation history |
| `DELETE` | `/api/sessions/<id>` | drop a session |

## Running the evaluation

Produces a per-question RAGAS score table. Predictions are cached and scoring is
resumable, so a run that hits a free-tier daily token cap can be re-run to continue.

```sh
python scripts/make_sample_corpus.py            # render the specimen PDF (first time)
python scripts/evaluation.py --limit 4          # quick smoke test
python scripts/evaluation.py                    # all rows -> evaluation/baseline_scores.csv
```

Use `--batch N` to score at most N new rows per run, and `--contract` / `--qna` to point
at a real corpus. Provider and rate-limit knobs (env): `EMBEDDINGS_FILTER_THRESHOLD`,
`RAGAS_MAX_WORKERS`, `RAGAS_TIMEOUT`, `RAGAS_ANSWER_RELEVANCY_STRICTNESS`.

Run the tests (no key or network needed):

```sh
python tests/test_providers.py && python tests/test_sample_corpus.py && python tests/test_eval_dataset.py
```


## License

This project is licensed under the Apache License - see the  [LICENSE](LICENSE) file for details.


## Challenge by

![10 Academy](https://static.wixstatic.com/media/081e5b_5553803fdeec4cbb817ed4e85e1899b2~mv2.png/v1/fill/w_246,h_106,al_c,q_85,usm_0.66_1.00_0.01,enc_auto/10%20Academy%20FA-02%20-%20transparent%20background%20-%20cropped.png)
