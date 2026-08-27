from langchain.chains import ConversationalRetrievalChain
from langchain.retrievers.document_compressors import EmbeddingsFilter
from langchain.chains.base import Chain
from langchain_community.document_loaders import TextLoader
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
from scripts.utils import MEMORY, load_document
logging.basicConfig(encoding="utf-8", level=logging.INFO)
LOGGER = logging.getLogger()

load_dotenv()


@lru_cache(maxsize=1)
def get_llm():
    """The chat model, resolved from whatever provider is configured.

    Built on first use rather than at import time. The previous module-level
    `ChatOpenAI(...)` meant importing this file at all required an OpenAI key -- which is
    why `scripts/evaluation.py` and the tests could not even load it without one.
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
    docs: list[Document]
) -> BaseRetriever:
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    embeddings = get_embeddings()

    vectordb = Qdrant.from_documents(
        splits,
        embeddings,
        path='new_embeding',
        collection_name="contract_documents",
        force_recreate=True,    
    )
    
    retriever = vectordb.as_retriever (
        search_type = "mmr", search_kwargs={
            "k": 5,
            "fetch_k": 20
        },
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

    # return retriever

def configure_chain(retriever: BaseRetriever) -> Chain:
    params = dict(
        llm=get_llm(),
        retriever=retriever,
        memory=MEMORY,
        verbose=True,
        max_tokens_limit=4000,
        return_source_documents=True
    )

    return ConversationalRetrievalChain.from_llm(
        **params
    )

def configure_retrieval_chain(
    uploaded_files
) -> Chain:
    print("uploaded Files: ", uploaded_files)
     
    docs = []
    temp_dir = tempfile.TemporaryDirectory()
    for file in uploaded_files:
        temp_filepath = os.path.join(temp_dir.name, file.filename)
        file.save(temp_filepath)
        docs.extend(load_document(temp_filepath))

    retriever = configure_retriever(docs=docs)
    chain = configure_chain(retriever=retriever)
    return chain