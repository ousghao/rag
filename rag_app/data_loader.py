from pathlib import Path
from typing import List, Optional

# Prefer LangChain's Document when available, otherwise provide a minimal fallback
try:
    from langchain.schema import Document  # type: ignore
except Exception:
    from dataclasses import dataclass, field

    @dataclass
    class Document:
        page_content: str
        metadata: dict = field(default_factory=dict)

# Import the PDF loader lazily inside `load_pdf_documents` to avoid heavy imports at module import time.


def load_pdf_documents(data_dir: str | Path) -> List[Document]:
    """Load all PDF files from `data_dir` using PyPDFLoader and return LangChain Documents.

    Each page is returned as a separate `Document`. The `source` metadata is set to
    the original file path for provenance and later display in the UI.
    """
    path = Path(data_dir)
    docs: List[Document] = []

    if not path.exists():
        raise FileNotFoundError(f"Data directory not found: {path}")

    pdf_files = list(path.glob("**/*.pdf"))

    # Import loader here to reduce startup-time dependency loading and avoid
    # importing heavy packages (like sentence-transformers) at module import time.
    # Prefer langchain_community's PyPDFLoader if available, otherwise fall back to pypdf.
    try:
        from langchain_community.document_loaders import PyPDFLoader

        for p in sorted(pdf_files):
            loader = PyPDFLoader(str(p))
            try:
                pages = loader.load()
                # Attach source file path to metadata for provenance
                for d in pages:
                    d.metadata = {**(d.metadata or {}), "source": str(p)}
                docs.extend(pages)
            except Exception as e:
                print(f"Failed to load {p}: {e}")
    except Exception:
        # Lightweight fallback using pypdf to avoid heavy langchain-community imports.
        try:
            from pypdf import PdfReader
        except Exception as e:
            raise RuntimeError(
                "No PDF loader available: %(err)s\nInstall with: pip install langchain-community or pypdf"
                % {"err": e}
            ) from e

        for p in sorted(pdf_files):
            try:
                reader = PdfReader(str(p))
                for i, page in enumerate(reader.pages):
                    text = page.extract_text() or ""
                    # create a lightweight Document-like object
                    try:
                        from langchain.schema import Document as _LC_Doc  # type: ignore
                        d = _LC_Doc(page_content=text, metadata={"source": str(p)})
                    except Exception:
                        from dataclasses import dataclass, field

                        @dataclass
                        class _Doc:
                            page_content: str
                            metadata: dict = field(default_factory=dict)

                        d = _Doc(page_content=text, metadata={"source": str(p)})
                    docs.append(d)
            except Exception as e:
                print(f"Failed to load {p} with pypdf: {e}")

    return docs
