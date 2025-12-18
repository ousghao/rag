from pathlib import Path
from typing import List

from .config import CHROMA_DIR, EMBEDDING_MODEL_NAME

try:
    from langchain.embeddings import HuggingFaceEmbeddings
    # Try to use LangChain's Chroma wrapper if available
    try:
        from langchain.vectorstores import Chroma  # type: ignore
        _HAS_LANGCHAIN_CHROMA = True
    except Exception:
        _HAS_LANGCHAIN_CHROMA = False
except Exception:
    # Provide a simple fallback embeddings wrapper using sentence-transformers
    _HAS_LANGCHAIN_CHROMA = False
    # Lazy fallback implementations to avoid importing heavy ML libraries at module import time.
    class HuggingFaceEmbeddings:
        def __init__(self, model_name: str):
            self.model_name = model_name
            self._backend = None

        def _init_backend(self):
            if self._backend is not None:
                return
            try:
                from sentence_transformers import SentenceTransformer

                self._backend = SentenceTransformer(self.model_name)
                self._type = "sbert"
            except Exception:
                # Fallback to a lightweight TF-IDF vectorizer (works for testing).
                from sklearn.feature_extraction.text import TfidfVectorizer
                import numpy as np

                self._tfidf = TfidfVectorizer(max_features=2048)
                self._tfidf_fitted = False
                self._type = "tfidf"

        def embed_documents(self, texts):
            self._init_backend()
            if getattr(self, "_type", None) == "sbert":
                return self._backend.encode(list(texts), show_progress_bar=False)
            # TF-IDF fallback
            if not self._tfidf_fitted:
                self._tfidf.fit(texts)
                self._tfidf_fitted = True
            import numpy as np

            return self._tfidf.transform(texts).toarray()

        def embed_query(self, text):
            self._init_backend()
            if getattr(self, "_type", None) == "sbert":
                return self._backend.encode(text)
            # TF-IDF fallback
            if not self._tfidf_fitted:
                # no documents have been fitted; fit on the single query
                self._tfidf.fit([text])
                self._tfidf_fitted = True
            return self._tfidf.transform([text]).toarray()[0]

if not _HAS_LANGCHAIN_CHROMA:
    # Provide a lightweight fallback using chromadb directly
    try:
        import chromadb
    except Exception as e:
        raise RuntimeError(
            "Missing chromadb dependency needed for fallback vectorstore: %(err)s\n"
            "Install with: pip install chromadb"
            % {"err": e}
        ) from e


def get_embeddings() -> HuggingFaceEmbeddings:
    """Return a HuggingFaceEmbeddings instance configured with the chosen model."""
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


if _HAS_LANGCHAIN_CHROMA:

    def create_vectorstore(documents: List["Document"]):
        persist_path = Path(CHROMA_DIR)
        persist_path.mkdir(parents=True, exist_ok=True)

        embeddings = get_embeddings()
        vect = Chroma.from_documents(
            documents,
            embedding=embeddings,
            persist_directory=str(persist_path),
        )
        vect.persist()
        return vect


    def load_vectorstore():
        persist_path = Path(CHROMA_DIR)
        if not persist_path.exists():
            raise RuntimeError(f"Chroma DB not found at {persist_path}. Run ingest.py first.")

        embeddings = get_embeddings()
        vect = Chroma(persist_directory=str(persist_path), embedding_function=embeddings.embed_query)
        return vect

else:
    # Fallback implementations using chromadb directly
    def create_vectorstore(documents: List["Document"]):
        persist_path = Path(CHROMA_DIR)
        persist_path.mkdir(parents=True, exist_ok=True)

        embeddings = get_embeddings()
        texts = [getattr(d, "page_content", str(d)) for d in documents]
        metadatas = [getattr(d, "metadata", {}) for d in documents]
        ids = [str(i) for i in range(len(texts))]

        # compute embeddings (handle empty input)
        client = chromadb.PersistentClient(path=str(persist_path))
        collection = client.get_or_create_collection(name="rag_collection")
        
        if len(texts) == 0:
            # nothing to add
            embs = []
        else:
            embs = embeddings.embed_documents(texts)
            collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embs)

        class _FallbackVectorStore:
            def __init__(self, client, collection, embeddings):
                self._client = client
                self._collection = collection
                self._embeddings = embeddings

            def persist(self):
                try:
                    self._client.persist()
                except Exception:
                    pass

            def as_retriever(self, search_kwargs=None):
                search_kwargs = search_kwargs or {}
                k = int(search_kwargs.get("k", 4))

                class Retriever:
                    def __init__(self, collection, embeddings, k):
                        self._collection = collection
                        self._embeddings = embeddings
                        self._k = k

                    def get_relevant_documents(self, query):
                        q_emb = self._embeddings.embed_query(query)
                        res = self._collection.query(query_embeddings=[q_emb], n_results=self._k)
                        docs = []
                        for docs_list, metas_list in zip(res.get("documents", []), res.get("metadatas", [])):
                            for doc_text, meta in zip(docs_list, metas_list):
                                # Create lightweight Document-like objects
                                from dataclasses import dataclass, field

                                @dataclass
                                class Doc:
                                    page_content: str
                                    metadata: dict = field(default_factory=dict)

                                docs.append(Doc(page_content=doc_text, metadata=meta or {}))
                        return docs

                return Retriever(self._collection, self._embeddings, k)

        return _FallbackVectorStore(client, collection, embeddings)


    def load_vectorstore():
        persist_path = Path(CHROMA_DIR)
        if not persist_path.exists():
            raise RuntimeError(f"Chroma DB not found at {persist_path}. Run ingest.py first.")

        embeddings = get_embeddings()
        client = chromadb.PersistentClient(path=str(persist_path))
        collection = client.get_or_create_collection(name="rag_collection")

        class _LoadedVectorStore:
            def __init__(self, client, collection, embeddings):
                self._client = client
                self._collection = collection
                self._embeddings = embeddings

            def as_retriever(self, search_kwargs=None):
                search_kwargs = search_kwargs or {}
                k = int(search_kwargs.get("k", 4))

                class Retriever:
                    def __init__(self, collection, embeddings, k):
                        self._collection = collection
                        self._embeddings = embeddings
                        self._k = k

                    def get_relevant_documents(self, query):
                        q_emb = self._embeddings.embed_query(query)
                        res = self._collection.query(query_embeddings=[q_emb], n_results=self._k)
                        docs = []
                        for docs_list, metas_list in zip(res.get("documents", []), res.get("metadatas", [])):
                            for doc_text, meta in zip(docs_list, metas_list):
                                from dataclasses import dataclass, field

                                @dataclass
                                class Doc:
                                    page_content: str
                                    metadata: dict = field(default_factory=dict)

                                docs.append(Doc(page_content=doc_text, metadata=meta or {}))
                        return docs

                return Retriever(self._collection, self._embeddings, k)

        return _LoadedVectorStore(client, collection, embeddings)

