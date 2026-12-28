"""Ask Mistral a question about a PDF."""
import sys
from pathlib import Path

from ingest import ingest_pdf


def main():
    if len(sys.argv) < 3:
        print("Usage: run_rag.py <pdf_path> <question>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    question = sys.argv[2]

    if not pdf_path.exists():
        print("PDF file not found:", pdf_path)
        sys.exit(1)

    # Ingest
    print("Ingesting PDF...")
    chunks = ingest_pdf(source=str(pdf_path), chunk_size=1000, overlap=200)
    print(f"Generated {len(chunks)} chunks")

    from graph_rag import RAGGraph
    for chunk in chunks:
        chunk["meta"]["filename"] = pdf_path.name
    result = RAGGraph(chunks, k=4).run(question)
    print(result["generation"])
    for doc in result["documents"]:
        print(f"Page {doc.metadata['page'] + 1}", doc.page_content[:500])


if __name__ == "__main__":
    main()
