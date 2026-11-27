import argparse
from src.ingestion import load_chunks
from src.vector_database import upsert_documents


def main():
    parser = argparse.ArgumentParser(description="Ingest university documents into Qdrant.")
    parser.add_argument("--folder", default="data/documents", help="Path to source documents folder")
    parser.add_argument("--reset", action="store_true", help="Recreate the Qdrant collection before uploading")
    args = parser.parse_args()

    chunks = load_chunks(folder=args.folder)
    print(f"Prepared {len(chunks)} chunks from '{args.folder}'.")
    upsert_documents(chunks, recreate=args.reset)


if __name__ == "__main__":
    main()
