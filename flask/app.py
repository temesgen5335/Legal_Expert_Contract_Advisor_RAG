"""Flask API for the Contract Advisor chatbot.

A *session* is the unit that makes the pipeline usable interactively: one uploaded
document set, indexed once, plus its own conversation memory. Chatting is then cheap and
isolated -- no re-indexing per message, and no memory shared between callers.

    POST   /api/sessions              multipart files  -> {session_id, files}
    POST   /api/chat                  {session_id, question} -> text/event-stream of tokens
    GET    /api/sessions/<id>/messages -> {messages: [{role, content}, ...]}
    DELETE /api/sessions/<id>         -> {ok: true}
    GET    /api/health                -> {status, provider}

Answers stream token-by-token over Server-Sent Events: the chain runs in a worker thread
whose streaming callback drops tokens onto a queue, and the request generator drains the
queue to the browser, then emits a final `done` event carrying the retrieved sources.
"""

import json
import os
import queue
import sys
import threading
import uuid
from pathlib import Path

from flask import Flask, Response, jsonify, request, stream_with_context
from flask_cors import CORS
from langchain_core.callbacks.base import BaseCallbackHandler

# `flask/` is a plain directory; put the repo root and this dir on the path so `rag_app`
# and `scripts.*` import the same way the eval and run entrypoint do.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
for _entry in (REPO_ROOT, HERE):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

# The corpus the document picker offers. Anything ingestible dropped under data/ (the
# tracked sample, or a real corpus a user adds) shows up automatically.
DATA_DIR = Path(REPO_ROOT) / "data"
INGESTIBLE_EXTS = {".pdf", ".docx", ".doc", ".txt", ".epub"}

import rag_app  # noqa: E402
from scripts.providers import describe, resolve_chat, settings_from_env  # noqa: E402
from scripts.utils import init_memory  # noqa: E402

app = Flask(__name__)
# The Vite dev server runs on 5173; allow it (and let an env override widen this in prod).
CORS(app, resources={r"/api/*": {"origins": os.environ.get(
    "CORS_ORIGINS", "http://localhost:5173").split(",")}})

# session_id -> {"retriever", "memory", "files"}. In-process and non-durable by design:
# a restart drops sessions, which is fine for a single-node demo API.
SESSIONS: dict[str, dict] = {}
_LOCK = threading.Lock()

_DONE = object()  # queue sentinel: the worker thread has finished


class QueueCallbackHandler(BaseCallbackHandler):
    """Push each streamed answer token onto a queue for the SSE generator to drain."""

    def __init__(self, sink: "queue.Queue"):
        self.sink = sink

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        if token:
            self.sink.put(token)


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _serialize_messages(memory) -> list[dict]:
    roles = {"human": "user", "ai": "assistant"}
    out = []
    for message in memory.chat_memory.messages:
        out.append({
            "role": roles.get(message.type, message.type),
            "content": message.content,
        })
    return out


def _safe_data_path(doc_id: str) -> Path:
    """Resolve a data/-relative document id to a real path, rejecting traversal.

    `doc_id` comes from the client (the picker, or a stored session source), so it is
    untrusted: a value like `../../etc/passwd` must never resolve outside data/.
    """
    data_root = DATA_DIR.resolve()
    candidate = (data_root / doc_id).resolve()
    if not candidate.is_relative_to(data_root):
        raise ValueError("document id escapes the data directory")
    if not candidate.is_file():
        raise ValueError(f"no such document: {doc_id}")
    if candidate.suffix.lower() not in INGESTIBLE_EXTS:
        raise ValueError(f"unsupported document type: {candidate.suffix}")
    return candidate


@app.get("/api/health")
def health():
    settings = settings_from_env()
    chosen = resolve_chat(settings).chosen
    return jsonify({
        "status": "ok",
        "provider": f"{chosen[0]}/{chosen[1]}" if chosen else None,
    })


@app.get("/api/documents")
def list_documents():
    """List the ingestible documents under data/ for the picker."""
    data_root = DATA_DIR.resolve()
    documents = []
    if data_root.is_dir():
        for path in sorted(data_root.rglob("*")):
            if path.is_file() and path.suffix.lower() in INGESTIBLE_EXTS:
                rel = path.relative_to(data_root)
                documents.append({
                    "id": str(rel),
                    "name": path.name,
                    "relpath": f"data/{rel}",
                    "size": path.stat().st_size,
                })
    return jsonify({"documents": documents})


def _requested_document_ids() -> list[str]:
    """Collect server-side document ids from either a multipart form or a JSON body."""
    ids = request.form.getlist("document")
    if ids:
        return ids
    raw = (request.get_json(silent=True) or {}).get("document")
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list):
        return [str(x) for x in raw]
    return []


@app.post("/api/sessions")
def create_session():
    """Open a chat session from either uploaded files or a document already in data/.

    Index once, keyed by the new session id in an in-memory store so concurrent sessions
    never collide. The source (upload vs server-doc ids) is kept so a data/-backed session
    can be re-indexed after a restart.
    """
    uploaded = request.files.getlist("files")
    doc_ids = _requested_document_ids()

    session_id = uuid.uuid4().hex
    collection = f"session_{session_id}"
    try:
        if uploaded:
            retriever = rag_app.index_files(uploaded, location=":memory:",
                                            collection_name=collection)
            files = [f.filename for f in uploaded]
            source = {"kind": "upload", "names": files}
        elif doc_ids:
            paths = [_safe_data_path(d) for d in doc_ids]
            retriever = rag_app.index_paths(paths, location=":memory:",
                                            collection_name=collection)
            files = [p.name for p in paths]
            source = {"kind": "server", "ids": doc_ids}
        else:
            return jsonify({"error": "attach files under 'files' or name a 'document' "
                                     "id from GET /api/documents"}), 400
    except ValueError as exc:  # bad id / unreadable / traversal
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001 -- surface indexing failures to the client
        app.logger.exception("indexing failed")
        return jsonify({"error": f"could not index the document: {exc}"}), 400

    with _LOCK:
        SESSIONS[session_id] = {
            "retriever": retriever,
            "memory": init_memory(),
            "files": files,
            "source": source,
            # Serializes chats within this session: its ConversationBufferMemory is not
            # thread-safe, and a persisted session is easily opened in two tabs at once.
            "lock": threading.Lock(),
        }
    return jsonify({"session_id": session_id, "files": files, "title": ", ".join(files)})


@app.get("/api/sessions/<session_id>/messages")
def get_messages(session_id):
    session = SESSIONS.get(session_id)
    if session is None:
        return jsonify({"error": "unknown session_id"}), 404
    return jsonify({"messages": _serialize_messages(session["memory"])})


@app.delete("/api/sessions/<session_id>")
def delete_session(session_id):
    with _LOCK:
        existed = SESSIONS.pop(session_id, None) is not None
    return jsonify({"ok": existed})


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id")
    question = (data.get("question") or "").strip()

    session = SESSIONS.get(session_id)
    if session is None:
        return jsonify({"error": "unknown or missing session_id -- upload a document "
                                 "first via POST /api/sessions"}), 404
    if not question:
        return jsonify({"error": "question is required"}), 400

    def generate():
        sink: "queue.Queue" = queue.Queue()
        handler = QueueCallbackHandler(sink)
        # Build the chain per message so this message's streaming handler attaches to just
        # its answer; the session's retriever and memory are reused, so nothing re-indexes.
        chain = rag_app.configure_chain(
            session["retriever"], memory=session["memory"], answer_callbacks=[handler],
        )
        holder: dict = {}

        def run():
            try:
                # Hold the session lock across the whole invoke: it reads and writes the
                # session's shared memory, so concurrent chats on one session must not
                # interleave (different sessions still run in parallel).
                with session["lock"]:
                    holder["result"] = chain.invoke({"question": question})
            except Exception as exc:  # noqa: BLE001 -- reported to the client below
                holder["error"] = exc
            finally:
                sink.put(_DONE)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()

        while True:
            item = sink.get()
            if item is _DONE:
                break
            yield _sse({"type": "token", "data": item})

        worker.join()
        if "error" in holder:
            yield _sse({"type": "error", "message": str(holder["error"])})
            return

        result = holder.get("result", {})
        sources = [
            {"snippet": doc.page_content[:300], "metadata": doc.metadata}
            for doc in result.get("source_documents", [])
        ]
        yield _sse({"type": "done", "answer": result.get("answer", ""),
                    "sources": sources})

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return Response(stream_with_context(generate()),
                    mimetype="text/event-stream", headers=headers)


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")),
            debug=bool(os.environ.get("FLASK_DEBUG")), threaded=True)
