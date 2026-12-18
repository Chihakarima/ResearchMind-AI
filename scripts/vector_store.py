
from src.preprocessing.pdf_extractor import extract_text_from_pdf
from src.preprocessing.chunking import create_chunks
from src.semantic_search.embedding import generate_embeddings
from src.semantic_search.vector_store import store_chunks, collection

pdf_path = "data/raw/2020.jeptalnrecital-taln.26.pdf"

# Étape 1 : extraction du texte
pages = extract_text_from_pdf(pdf_path)

# Étape 2 : création des chunks
chunks = create_chunks(
    pages,
    source="2020.jeptalnrecital-taln.26.pdf"
)

# Étape 3 : génération des embeddings
chunks_with_embeddings = generate_embeddings(chunks)

# Étape 4 : stockage dans ChromaDB
store_chunks(chunks_with_embeddings)

# Étape 5 : vérification
print("Total dans ChromaDB :", collection.count())
