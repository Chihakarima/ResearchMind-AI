from pathlib import Path

from src.preprocessing.pdf_extractor import extract_text_from_pdf
from src.preprocessing.chunking import create_chunks
from src.semantic_search.embedding import generate_embeddings
from src.semantic_search.vector_store import store_chunks, collection


PDF_DIR = Path("data/raw")

pdf_files = sorted(PDF_DIR.glob("*.pdf"))

if not pdf_files:
    raise FileNotFoundError(f"Aucun PDF trouvé dans {PDF_DIR}")

print(f"PDF trouvés : {len(pdf_files)}")

for pdf_path in pdf_files:
    print(f"\nIndexation de : {pdf_path.name}")

    pages = extract_text_from_pdf(str(pdf_path))
    chunks = create_chunks(pages, source=pdf_path.name)
    chunks_with_embeddings = generate_embeddings(chunks)

    store_chunks(chunks_with_embeddings)

print(f"\nIndexation terminée. Passages dans l'index : {collection.count()}")