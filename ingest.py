from pathlib import Path
import logging

from rag_app.config import print_config, DATA_DIR, CHROMA_DIR
from rag_app.data_loader import load_pdf_documents
from rag_app.text_splitter import split_documents
from rag_app.embeddings_store import create_vectorstore


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ingest")


def main() -> None:
    print_config()

    data_path = Path(DATA_DIR)
    chroma_path = Path(CHROMA_DIR)

    logger.info("Loading PDF documents...")
    docs = load_pdf_documents(data_path)
    logger.info(f"Loaded {len(docs)} raw pages from PDFs")

    logger.info("Splitting documents into chunks...")
    chunks = split_documents(docs)
    logger.info(f"Created {len(chunks)} chunks")

    logger.info("Creating Chroma vectorstore and persisting embeddings. This may take some time...")
    vect = create_vectorstore(chunks)
    logger.info(f"Vectorstore created at: {chroma_path}")

    logger.info("Ingestion finished.")


if __name__ == "__main__":
    main()
