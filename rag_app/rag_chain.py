from typing import Any

from .config import RETRIEVER_K

try:
    from langchain.chains import RetrievalQA  # type: ignore
    from langchain.prompts import PromptTemplate  # type: ignore
    _HAS_LANGCHAIN_RETRIEVAL = True
except Exception:
    _HAS_LANGCHAIN_RETRIEVAL = False


def build_retriever(vectorstore: Any):
    """Create a retriever from a Chroma vectorstore."""
    return vectorstore.as_retriever(search_kwargs={"k": RETRIEVER_K})


if _HAS_LANGCHAIN_RETRIEVAL:
    DEFAULT_PROMPT = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are a helpful teaching assistant. Use ONLY the provided context to answer the user's question.\n"
            "If the answer cannot be found in the context, say you don't know and suggest which chapter or section might contain the answer.\n"
            "Respond in the same language as the question when possible.\n\n"
            "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        ),
    )


    def build_rag_chain(llm: Any, retriever) -> RetrievalQA:
        """Build and return a RetrievalQA chain using the provided LLM and retriever.

        The chain returns the answer and can be configured to return source documents.
        """
        qa = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": DEFAULT_PROMPT},
        )
        return qa

else:
    # Fallback simple QA implementation that doesn't rely on LangChain chains
    DEFAULT_PROMPT_TEMPLATE = (
        "You are a helpful teaching assistant. Use ONLY the provided context to answer the user's question.\n"
        "If the answer cannot be found in the context, say you don't know and suggest which chapter or section might contain the answer.\n"
        "Respond in the same language as the question when possible.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


    class FallbackQA:
        def __init__(self, llm, retriever, k=RETRIEVER_K):
            self.llm = llm
            self.retriever = retriever
            self.k = k

        def _get_context(self, question: str) -> str:
            docs = self.retriever.get_relevant_documents(question)
            # join top-k docs
            parts = []
            for d in docs[: self.k]:
                parts.append(getattr(d, "page_content", str(d)))
            return "\n\n".join(parts), docs

        def run(self, question: str) -> str:
            context, _docs = self._get_context(question)
            prompt = DEFAULT_PROMPT_TEMPLATE.format(context=context, question=question)

            # If llm is a LangChain wrapper, try its predict method
            try:
                if hasattr(self.llm, "predict"):
                    return self.llm.predict(prompt)
                if hasattr(self.llm, "__call__"):
                    # transformers pipeline
                    out = self.llm(prompt)
                    if isinstance(out, list) and out:
                        return out[0].get("generated_text", str(out[0]))
                    return str(out)
            except Exception:
                pass
            # Fallback
            return "(LLM call failed)"

        def __call__(self, inputs: dict) -> dict:
            q = inputs.get("query") or inputs.get("question") or inputs.get("input")
            if not q:
                raise ValueError("No question provided to QA call")
            answer = self.run(q)
            _, docs = self._get_context(q)
            return {"result": answer, "source_documents": docs}


    def build_rag_chain(llm: Any, retriever):
        return FallbackQA(llm, retriever)
