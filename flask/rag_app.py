"""The Contract Advisor retrieval pipeline, factored so it can be *indexed once and then
chatted against many times*.

The served app used to rebuild the whole vector store on every message and share a single
module-level memory across all callers. Both are fixed here by splitting the two jobs:

  * `index_files()` does the expensive part -- load, split, embed, store -- and returns a
    retriever. A session does this once, when its document is uploaded.
  * `configure_chain()` wraps an existing retriever in a conversational chain with *its
    own* memory. Cheap; a session does it per message, which is also how a fresh streaming
    callback gets attached to just that message's answer.

The chat model and embeddings are resolved from `scripts/providers.py`, so this runs
against whatever provider is configured (Groq + local embeddings by default).
"""

from langchain.chains import ConversationalRetrievalChain
from langchain.retrievers.document_compressors import EmbeddingsFilter
from langchain.chains.base import Chain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Qdrant
from langchain.retrievers import ContextualCompressionRetriever
from langchain.schema import BaseRetriever, Document
from dotenv import load_dotenv
import logging
import os, sys
import tempfile
from functools import lru_cache

rpath = os.path.abspath('..')
if rpath not in sys.path:
    sys.path.insert(0, rpath)

from scripts.providers import build_chat_model, build_embeddings, describe
from scripts.utils import load_document, init_memory

logging.basicConfig(encoding="utf-8", level=logging.INFO)
LOGGER = logging.getLogger(__name__)

load_dotenv()


@lru_cache(maxsize=1)
def get_llm():
    """The shared, non-streaming chat model, resolved from the configured provider.

    Built on first use rather than at import time (the old module-level `ChatOpenAI(...)`
    meant importing this file required an OpenAI key). Cached because the batch paths
    (evaluation) reuse one model; the streaming path builds its own per request instead,
    because its callback is per request.
    """
    llm = build_chat_model(temperature=0)
    LOGGER.info("LLM provider ->\n%s", describe())
    return llm


@lru_cache(maxsize=1)
def get_embeddings():
    """The embedding model. Falls back to a local sentence-transformers model, so
    retrieval works with no API key at all."""
    return build_embeddings()


def configure_retriever(
    docs: list[Document],
    *,
    location: str | None = None,
    path: str = "new_embeding",
    collection_name: str = "contract_documents",
) -> BaseRetriever:
    """Split, embed and store `docs`, and return a compression retriever over them.

    `location=":memory:"` keeps the store in-process, which is what the served sessions
    use: an on-disk Qdrant path takes an exclusive lock, so two concurrent sessions
    sharing one path would collide. The batch/eval path keeps the default on-disk `path`.
    """
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    embeddings = get_embeddings()

    store_kwargs = dict(collection_name=collection_name, force_recreate=True)
    if location:
        store_kwargs["location"] = location
    else:
        store_kwargs["path"] = path
    vectordb = Qdrant.from_documents(splits, embeddings, **store_kwargs)

    retriever = vectordb.as_retriever(
        search_type="mmr", search_kwargs={"k": 5, "fetch_k": 20},
    )

    # 0.76 was calibrated for OpenAI's text-embedding-ada-002, whose cosine scores sit
    # high. The default embeddings are now local sentence-transformers (all-MiniLM-L6-v2),
    # which score relevant clauses around 0.3-0.5 -- so the old threshold discarded every
    # retrieved chunk and the retriever metrics had nothing to score. Default to a value
    # that suits the local model and let the environment override it per embedding backend.
    threshold = float(os.environ.get("EMBEDDINGS_FILTER_THRESHOLD", "0.3"))
    embeddings_filter = EmbeddingsFilter(
        embeddings=embeddings, similarity_threshold=threshold
    )
    return ContextualCompressionRetriever(
        base_compressor=embeddings_filter,
        base_retriever=retriever,
    )


def index_files(uploaded_files, *, location: str | None = None,
                collection_name: str = "contract_documents") -> BaseRetriever:
    """Persist each uploaded file to a temp path, load it, and build a retriever once."""
    from werkzeug.utils import secure_filename

    docs = []
    with tempfile.TemporaryDirectory() as temp_dir:
        for file in uploaded_files:
            # The client controls file.filename; secure_filename strips any path so a
            # crafted name like "../../evil" cannot escape the temp directory. Keep the
            # original suffix as a fallback so load_document can still pick a loader.
            safe_name = secure_filename(file.filename or "") or (
                "upload" + os.path.splitext(file.filename or "")[1]
            )
            temp_filepath = os.path.join(temp_dir, safe_name)
            file.save(temp_filepath)
            docs.extend(load_document(temp_filepath))
    if not docs:
        raise ValueError("no readable documents in the upload")
    LOGGER.info("indexing %d document section(s) from %d file(s)",
                len(docs), len(uploaded_files))
    return configure_retriever(docs, location=location, collection_name=collection_name)


def index_paths(paths, *, location: str | None = None,
                collection_name: str = "contract_documents") -> BaseRetriever:
    """Load documents already on disk (e.g. the corpus under data/) and build a retriever.

    The server-side analogue of `index_files`: it takes real filesystem paths rather than
    werkzeug uploads, which lets a session be (re)built from a document that lives in the
    repo -- both for the "pick from data/" picker and for re-indexing after a restart.
    """
    docs = []
    for path in paths:
        docs.extend(load_document(str(path)))
    if not docs:
        raise ValueError("no readable documents at the given paths")
    LOGGER.info("indexing %d document section(s) from %d path(s)", len(docs), len(paths))
    return configure_retriever(docs, location=location, collection_name=collection_name)


def configure_chain(retriever: BaseRetriever, *, memory=None,
                    answer_callbacks=None) -> Chain:
    """Wrap a retriever in a conversational chain.

    `memory` defaults to a *fresh* buffer, so callers no longer share one global memory --
    pass a session's own memory to keep its history isolated. When `answer_callbacks` is
    given the answer is generated by a streaming model carrying those callbacks, while a
    separate non-streaming model condenses the follow-up question, so only the final
    answer's tokens reach the callback (the condense step would otherwise leak into it).
    """
    memory = memory if memory is not None else init_memory()

    if answer_callbacks:
        answer_llm = build_chat_model(temperature=0, streaming=True,
                                      callbacks=answer_callbacks)
        condense_llm = build_chat_model(temperature=0)
    else:
        answer_llm = get_llm()
        condense_llm = None

    params = dict(
        llm=answer_llm,
        retriever=retriever,
        memory=memory,
        verbose=False,
        max_tokens_limit=4000,
        return_source_documents=True,
    )
    if condense_llm is not None:
        params["condense_question_llm"] = condense_llm

    return ConversationalRetrievalChain.from_llm(**params)


def configure_retrieval_chain(uploaded_files, *, memory=None) -> Chain:
    """Index the uploaded files and return a ready conversational chain.

    Kept for the batch/eval path, which indexes and chats in one process. The served app
    uses `index_files` + `configure_chain` separately so it indexes only once per session.
    """
    retriever = index_files(uploaded_files)
    return configure_chain(retriever, memory=memory)
