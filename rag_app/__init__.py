"""RAG application package.

Package provides modules for loading documents, splitting text, creating embeddings,
loading a local Hugging Face LLM, building a RAG chain and integrations for CLI and Streamlit.
"""

__all__ = [
    "config",
    "data_loader",
    "text_splitter",
    "embeddings_store",
    "llm_loader",
    "rag_chain",
]
