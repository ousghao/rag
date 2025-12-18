import streamlit as st
from rag_app.config import print_config, CHROMA_DIR
from rag_app.embeddings_store import load_vectorstore
from rag_app.llm_loader import load_llm
from rag_app.rag_chain import build_retriever, build_rag_chain

st.set_page_config(page_title="Course RAG Assistant")


@st.cache_resource
def load_resources():
    print_config()
    vect = load_vectorstore()
    retriever = build_retriever(vect)
    llm = load_llm()
    qa = build_rag_chain(llm, retriever)
    return qa


def main():
    st.title("Course RAG Assistant")
    st.write("Ask questions about your course materials (English/French). Answers are based only on the uploaded PDFs.")

    qa = load_resources()

    question = st.text_area("Your question", height=100)
    show_sources = st.checkbox("Show retrieved chunks (sources)")

    answer = None
    source_docs = None

    if st.button("Ask") and question.strip():
        with st.spinner("Generating answer..."):
            # Try calling the chain in several compatible ways
            out = None
            try:
                out = qa({"query": question})
            except Exception:
                try:
                    out = qa({"input": question})
                except Exception:
                    out = None

            if out is None:
                # Fallback to .run if available (returns string)
                if hasattr(qa, "run"):
                    try:
                        answer = qa.run(question)
                    except Exception:
                        answer = "(LLM call failed)"
                else:
                    answer = "(LLM call failed)"
            else:
                # out may be a dict or a string
                if isinstance(out, dict):
                    answer = out.get("result") or out.get("answer") or out.get("output") or out.get("text")
                    source_docs = out.get("source_documents") or out.get("source_documents")
                    if answer is None:
                        # try other keys
                        for k in ("answer", "result", "output", "text"):
                            if k in out:
                                answer = out[k]
                                break
                else:
                    answer = str(out)

    if answer:
        st.subheader("Answer")
        st.write(answer)
        if show_sources and source_docs:
            st.subheader("Sources")
            for i, doc in enumerate(source_docs):
                meta = getattr(doc, "metadata", {})
                src = None
                if isinstance(meta, dict):
                    src = meta.get("source")
                st.write(f"Source {i+1}: {src}")
                st.write(getattr(doc, "page_content", str(doc)))
    else:
        st.info("Enter a question and press Ask to get an answer.")


if __name__ == "__main__":
    main()