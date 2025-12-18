from pathlib import Path
from typing import Literal

# Configuration constants for the RAG application. Adjust as needed.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
CHROMA_DIR: Path = PROJECT_ROOT / "chroma_db"

# Embedding and model names
LLM_MODEL_NAME: str = "mistralai/Mistral-7B-Instruct-v0.2"
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"

# Text splitting
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150

# Retriever
RETRIEVER_K: int = 4


def print_config() -> None:
    """Print the current configuration for debugging.

    Paths are resolved to absolute paths to avoid confusion in different working directories.
    """
    print("RAG App Configuration:")
    print(f"  PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"  DATA_DIR: {DATA_DIR}")
    print(f"  CHROMA_DIR: {CHROMA_DIR}")
    print(f"  LLM_MODEL_NAME: {LLM_MODEL_NAME}")
    print(f"  EMBEDDING_MODEL_NAME: {EMBEDDING_MODEL_NAME}")
    print(f"  CHUNK_SIZE: {CHUNK_SIZE}")
    print(f"  CHUNK_OVERLAP: {CHUNK_OVERLAP}")
    print(f"  RETRIEVER_K: {RETRIEVER_K}")
