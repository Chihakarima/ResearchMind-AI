
from src.preprocessing.pdf_extractor import extract_text_from_pdf
from src.preprocessing.chunking import create_chunks
from src.semantic_search.embedding import generate_embeddings

# 1. Charger le PDF
pdf_path = "data/raw/2020.jeptalnrecital-taln.26.pdf"

pages = extract_text_from_pdf(pdf_path)

# 2. Créer les chunks
chunks = create_chunks(
    pages=pages,
    source="2020.jeptalnrecital-taln.26.pdf",
    chunk_size=500,
    overlap=100
)

print("Nombre de chunks :", len(chunks))

# 3. Générer les embeddings
chunks_with_embeddings = generate_embeddings(chunks)

# 4. Afficher les résultats
print("\n========== RESULTAT ==========")

print("Nombre de chunks :", len(chunks_with_embeddings))

first_embedding = chunks_with_embeddings[0]["embedding"]

print("Dimension du premier embedding :", first_embedding.shape)

print("Premières valeurs du vecteur :")
print(first_embedding[:10])
