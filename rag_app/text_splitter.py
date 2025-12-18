from typing import List

# Prefer LangChain's Document type, but provide a fallback if not present
try:
    from langchain.schema import Document  # type: ignore
except Exception:
    from dataclasses import dataclass, field

    @dataclass
    class Document:
        page_content: str
        metadata: dict = field(default_factory=dict)

try:
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore
except Exception:
    # Lightweight fallback splitter to avoid an external dependency.
    class RecursiveCharacterTextSplitter:
        def __init__(self, chunk_size=800, chunk_overlap=150):
            self.chunk_size = chunk_size
            self.chunk_overlap = chunk_overlap

        def split_documents(self, docs):
            out = []
            for d in docs:
                text = getattr(d, "page_content", str(d))
                start = 0
                L = len(text)
                while start < L:
                    end = min(start + self.chunk_size, L)
                    chunk = text[start:end]
                    # create a new Document-like object
                    try:
                        # if langchain.Document exists, use it
                        from langchain.schema import Document as _LC_Doc  # type: ignore

                        doc_obj = _LC_Doc(page_content=chunk, metadata={})
                    except Exception:
                        from dataclasses import dataclass, field

                        @dataclass
                        class _Doc:
                            page_content: str
                            metadata: dict = field(default_factory=dict)

                        doc_obj = _Doc(page_content=chunk, metadata={})

                    out.append(doc_obj)
                    if end == L:
                        break
                    start = max(0, end - self.chunk_overlap)
            return out

from .config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(docs: List[Document]) -> List[Document]:
    """Split documents into chunks using RecursiveCharacterTextSplitter.

    Returns chunked `Document` objects preserving original metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    split_docs: List[Document] = []
    for d in docs:
        pieces = splitter.split_documents([d])
        # Preserve original metadata
        for p in pieces:
            p.metadata = {**(d.metadata or {}), **(p.metadata or {})}
        split_docs.extend(pieces)

    return split_docs
