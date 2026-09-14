"""Utility functions and constants.
"""
import logging
import pathlib
import pandas as pd

from typing import Any

from langchain_community.document_loaders import (
    TextLoader,
    UnstructuredEPubLoader,
    UnstructuredWordDocumentLoader,
    PDFMinerLoader,
    DirectoryLoader
)

from langchain.memory import ConversationBufferMemory
from langchain.schema import Document


def init_memory():
    """Initialize the memory for contextual conversation.
     """
    return ConversationBufferMemory(
        memory_key='chat_history',
        return_messages=True,
        output_key='answer'
    )


MEMORY = init_memory()

class EpubReader(UnstructuredEPubLoader):
    def __init__(self, file_path: str | list[str], **unstructured_kwargs: Any):
        super().__init__(file_path, **unstructured_kwargs, mode="elements", strategy="fast")


class DocumentLoaderException(Exception):
    pass


class DocumentLoader(object):
    """Loads in a document with a supported extension."""
    supported_extensions = {
        ".pdf": PDFMinerLoader,
        ".txt": TextLoader,
        ".epub": EpubReader,
        ".docx": UnstructuredWordDocumentLoader,
        ".doc": UnstructuredWordDocumentLoader
    }


def load_document(temp_filepath: str) -> list[Document]:
    """Load a file and return it as a list of documents.
    """
    ext = pathlib.Path(temp_filepath).suffix
    loader = DocumentLoader.supported_extensions.get(ext)

    if not loader:
        raise DocumentLoaderException(
            f"Invalid extension type {ext}, cannot load this type of file"
        )

    loaded = loader(temp_filepath)
    docs = loaded.load()
    logging.info("loaded %d section(s) from %s", len(docs), pathlib.Path(temp_filepath).name)
    return docs


def load_data(dir_path: str, glob: str = "**/*.pdf") -> list[Document]:
    """Load every file matching `glob` under a directory and return them as documents.
    """
    loaded = DirectoryLoader(dir_path, glob=glob, loader_cls=PDFMinerLoader)
    docs = loaded.load()
    logging.info("loaded %d document(s) from %s", len(docs), dir_path)
    return docs


# The Q&A sheets have been written with both singular and plural headers over the life of
# this repo. Accept either rather than raising a bare KeyError on the wrong one.
QUESTION_COLUMNS = ("Question", "Questions", "question", "questions")
ANSWER_COLUMNS = ("Answer", "Answers", "answer", "answers")


def resolve_column(frame: pd.DataFrame, candidates: tuple[str, ...], kind: str) -> str:
    """Return the first candidate header present in `frame`, or explain what was found."""
    for name in candidates:
        if name in frame.columns:
            return name
    raise KeyError(
        f"no {kind} column in the Q&A sheet: looked for {list(candidates)}, "
        f"found {list(frame.columns)}"
    )


def load_qna_data(temp_filepath: str) -> list[dict]:
    """Read a Q&A sheet into RAGAS-shaped examples.

    Returns dicts keyed `question` / `ground_truth`, matching the column names
    ragas>=0.1 expects (`ground_truth` is a string, not a list).
    """
    qna = pd.read_csv(temp_filepath)
    q_col = resolve_column(qna, QUESTION_COLUMNS, "question")
    a_col = resolve_column(qna, ANSWER_COLUMNS, "answer")

    examples = [
        {"question": str(row[q_col]).strip(), "ground_truth": str(row[a_col]).strip()}
        for _, row in qna.iterrows()
        if str(row[q_col]).strip() and str(row[q_col]).strip().lower() != "nan"
    ]

    logging.info("loaded %d Q&A pair(s) from %s", len(examples), temp_filepath)
    return examples