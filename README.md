# Course RAG Assistant

Small local Retrieval-Augmented Generation (RAG) assistant for course materials.

Summary
- Purpose: load course PDFs, split them into chunks, build embeddings in a persistent Chroma vector store, and answer questions using a local open-source LLM.
- Key features: ingestion script, FastAPI backend, simple static frontend, and a CLI for quick testing.

Architecture
- `data/` — place course PDF files here. Each PDF is loaded page-by-page.
- `ingest.py` — loads PDFs, splits pages into chunks, computes embeddings and persists a Chroma vector DB under `chroma_db/`.
- `rag_app/` — core application code:
  - `data_loader.py` — PDF loading utilities (per-page Document objects).
  - `text_splitter.py` — splits page text into chunked Documents for embedding.
  - `embeddings_store.py` — creates and loads a persistent Chroma vectorstore; provides a retriever interface. Contains safe fallbacks if LangChain wrappers are missing.
  - `llm_loader.py` — lazily loads a Hugging Face causal LLM (quantized via bitsandbytes when available) and returns a transformers pipeline or LangChain wrapper.
  - `rag_chain.py` — builds a RetrievalQA chain (LangChain when available) or a fallback QA wrapper that composes context + prompt and calls the pipeline.
  - `config.py` — configuration values (model names, directories, retriever k, etc.).
- `api.py` — FastAPI application exposing endpoints used by the frontend and CLI. Responsibilities:
  - loads the vectorstore on startup and builds a retriever,
  - loads the LLM lazily on demand (on `/load_model` or first `/qa`),
  - normalizes model output and returns JSON with `answer` and `sources`.
  - endpoints:
    - `GET /health` — readiness and LLM state
    - `POST /load_model` — explicit LLM load
    - `POST /qa` — query endpoint, JSON body `{ "question": "..." }` → `{ "answer": ..., "sources": [...] }`
    - `GET /debug_retriever?question=...` — returns retrieved chunks (no LLM call)
- `frontend/` — a tiny static web UI that calls the API (`app.js`, `index.html`, `style.css`). Default API base in the frontend is `http://localhost:8000`.
- `rag_cli.py` — a simple interactive CLI that loads the vectorstore and LLM then accepts typed questions.

Data & request flow
1. Put PDF files into `data/`.
2. Run `python ingest.py`:
   - `data_loader` reads PDFs by page,
   - `text_splitter` chunks pages,
   - `embeddings_store` computes embeddings and persists them to `chroma_db/`.
3. Start the API (`api.py`); at startup it loads the vectorstore and prepares the retriever. The LLM is not loaded until requested.
4. The frontend or CLI sends a question to `POST /qa`.
5. The backend uses the retriever to fetch top-k chunks, composes a prompt, and calls the LLM (or the fallback pipeline) to generate an answer. The response includes `sources` metadata for traceability.

Requirements & notes
- Python 3.10+
- A GPU is recommended for large models (NVIDIA, ~12GB VRAM). CPU works for small models or fallbacks.
- Large models may require `bitsandbytes`, `accelerate`, and significant disk space for model weights.
- `chroma_db/` is the local persistent vector DB; do not delete unless you want to rebuild embeddings.

How to run (quick start)
1) Create a Python environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # PowerShell; use the appropriate activate for your shell
pip install --upgrade pip
pip install -r requirements.txt
```

2) Add your PDFs to the `data/` folder.

3) Build the vectorstore (this may take time depending on your embedding model and number of PDFs):

```powershell
python ingest.py
```

4) Start the API (FastAPI + Uvicorn). Option A runs the module runner; Option B runs uvicorn directly.

```powershell
python api.py
# or
uvicorn api:app --host 0.0.0.0 --port 8000
```

5) Serve the frontend static files (optional) and open the UI:

```powershell
python -m http.server 8001 --directory frontend
# then open http://localhost:8001 in your browser
```

6) Or use the CLI for quick testing:

```powershell
python rag_cli.py
```

Tips & troubleshooting
- If the API reports the vectorstore is missing, rerun `python ingest.py` and ensure `chroma_db/` exists.
- Use the frontend `Load Model` button or call `POST /load_model` to explicitly load the LLM before sending queries (helps see progress/errors).
- If you get out-of-memory errors while loading the model, try a smaller model or install/verify `bitsandbytes` and `accelerate`.
- For long LLM load times consider running `load_model` once and keeping the process alive (the server caches the loaded model in memory).
- If you only need quick tests without heavy ML dependencies, the code contains fallbacks: a TF-IDF embeddings fallback and a simple transformer pipeline path.

Project file map (quick)
- `api.py` — FastAPI server and endpoints.
- `app.py` — streamlit demo UI (alternative to static frontend).
- `ingest.py` — create embeddings and persist the vectorstore.
- `rag_cli.py` — interactive CLI client.
- `frontend/` — static frontend that calls the API (`app.js`, `index.html`).
- `rag_app/` — core modules: `config.py`, `data_loader.py`, `text_splitter.py`, `embeddings_store.py`, `llm_loader.py`, `rag_chain.py`.


