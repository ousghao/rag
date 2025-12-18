from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# The API loads vectorstore on startup but defers heavy LLM model loading until requested
app = FastAPI(title="RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QARequest(BaseModel):
    question: str
    k: Optional[int] = None


# Globals to hold runtime resources
_qa = None
_retriever = None
_llm_loaded = False


@app.on_event("startup")
def startup_load_store():
    """Load vectorstore and build retriever on startup. This avoids downloading large LLMs
    at import time and makes the server ready to answer queries once the model is loaded.
    """
    global _retriever
    try:
        # Lazy import to avoid heavy imports at module import time
        from rag_app.embeddings_store import load_vectorstore
        from rag_app.rag_chain import build_retriever

        vect = load_vectorstore()
        _retriever = build_retriever(vect)
        app.state.ready = True
    except Exception as e:
        # If loading fails, keep server running but mark not-ready
        app.state.ready = False
        app.state.startup_error = str(e)


def ensure_qa():
    """Ensure the QA chain is available. Load LLM lazily on demand."""
    global _qa, _llm_loaded
    if _qa is not None:
        return _qa
    # import here to avoid heavy work at module import
    try:
        from rag_app.llm_loader import load_llm
        from rag_app.rag_chain import build_rag_chain
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LLM loader import failed: {e}")

    if not getattr(app.state, "ready", False):
        # surface startup error if vectorstore failed
        raise HTTPException(status_code=500, detail=f"Server startup incomplete: {getattr(app.state,'startup_error', 'unknown')}")

    try:
        llm = load_llm()
        _llm_loaded = True
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load LLM: {e}")

    _qa = build_rag_chain(llm, _retriever)
    return _qa


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ready": getattr(app.state, "ready", False),
        "llm_loaded": _llm_loaded,
        "startup_error": getattr(app.state, "startup_error", None),
    }


@app.post("/qa")
def qa_endpoint(req: QARequest):
    qa = ensure_qa()
    q = req.question
    # Try a few call signatures to be robust
    out = None
    try:
        out = qa({"query": q})
    except Exception:
        try:
            out = qa({"input": q})
        except Exception:
            out = None

    if out is None:
        # fallback to .run if provided
        if hasattr(qa, "run"):
            try:
                answer = qa.run(q)
                return {"answer": answer, "sources": []}
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"LLM call failed: {e}")
        raise HTTPException(status_code=500, detail="QA call failed")

    # Normalize output
    if isinstance(out, dict):
        answer = out.get("result") or out.get("answer") or out.get("output") or out.get("text")
        source_docs = out.get("source_documents") or out.get("source_documents") or []
    else:
        answer = out
        source_docs = []

    # Coerce answer to a string when possible to make frontend rendering consistent
    if not isinstance(answer, str):
        # common patterns: transformers pipeline returns list of dicts with 'generated_text'
        try:
            if isinstance(answer, list) and len(answer) > 0 and isinstance(answer[0], dict):
                # try generated_text
                if "generated_text" in answer[0]:
                    answer = answer[0]["generated_text"]
                else:
                    # pick first value and stringify
                    answer = str(answer[0])
            elif isinstance(answer, dict):
                for k in ("generated_text", "text", "answer", "result", "output"):
                    if k in answer:
                        answer = answer[k]
                        break
                else:
                    answer = str(answer)
            else:
                answer = str(answer)
        except Exception:
            answer = str(answer)

    # If the model echoed the prompt (context + question + 'Answer:'), strip that prefix so
    # frontend only sees the generated answer text. Look for the last occurrence of 'Answer:'
    # and keep what follows. Also remove any leading context markers like 'Context:'
    try:
        if isinstance(answer, str):
            # normalize newlines
            a = answer
            # prefer splitting on a clear 'Answer:' token
            if "Answer:" in a:
                a = a.split("Answer:", 1)[1].strip()
            else:
                # fallback: if prompt header is present, remove everything up to the question text
                # if question text is present, split after it
                if isinstance(q, str) and q and q in a:
                    parts = a.split(q, 1)
                    if len(parts) > 1:
                        a = parts[1].strip()
            # also remove any leading 'Context:' label if still present
            if a.lower().startswith("context:"):
                # remove the 'Context:' header
                a = a[len("context:"):].strip()
            answer = a
    except Exception:
        pass

    # Convert source documents to simple serializable structures. Include a top-level
    # `source` field (file path or identifier) extracted from metadata when available.
    sources: List[Dict[str, str]] = []
    for d in source_docs or []:
        meta = getattr(d, "metadata", {}) or {}
        text = getattr(d, "page_content", str(d))
        src = None
        if isinstance(meta, dict):
            src = meta.get("source") or meta.get("src") or meta.get("file")
        # include page number if available
        page = None
        if isinstance(meta, dict):
            page = meta.get("page")
        sources.append({"text": text, "metadata": meta, "source": src, "page": page})

    return {"answer": answer, "sources": sources}


@app.post("/load_model")
def load_model_endpoint():
    """Explicitly load the LLM without issuing a query (convenience for frontend testing)."""
    ensure_qa()
    return {"status": "ok", "llm_loaded": _llm_loaded}


@app.get("/debug_retriever")
def debug_retriever(question: str):
    """Return the top-k retrieved chunks for a question without calling the LLM.

    Useful to verify that the vectorstore contains your documents and the retriever
    is returning relevant chunks.
    """
    if not getattr(app.state, "ready", False):
        raise HTTPException(status_code=500, detail=f"Server not ready: {getattr(app.state,'startup_error', 'unknown')}")
    if _retriever is None:
        raise HTTPException(status_code=500, detail="Retriever not available")

    # Many retrievers expose get_relevant_documents(query)
    try:
        docs = _retriever.get_relevant_documents(question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retriever call failed: {e}")

    out = []
    for d in docs:
        meta = getattr(d, "metadata", {}) or {}
        text = getattr(d, "page_content", None)
        if text is None:
            # Some stores return raw strings
            text = str(d)
        out.append({"text": text, "metadata": meta})

    return {"query": question, "count": len(out), "results": out}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
