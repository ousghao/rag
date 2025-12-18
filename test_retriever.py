from rag_app.embeddings_store import load_vectorstore
from rag_app.rag_chain import build_retriever

print("Loading vectorstore...")
vect = load_vectorstore()
retr = build_retriever(vect)

test_queries = [
    "Oussama Ghaouti",
    "master BDSI",
    "Python dictionnaires"
]

for query in test_queries:
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print('='*60)
    docs = retr.get_relevant_documents(query)
    print(f"Found {len(docs)} documents")
    for i, d in enumerate(docs[:2]):
        print(f"\nDoc {i+1}:")
        print(f"Metadata: {d.metadata}")
        print(f"Content preview: {d.page_content[:300]}...")
