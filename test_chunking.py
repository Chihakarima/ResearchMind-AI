
from src.preprocessing.pdf_extractor import extract_text_from_pdf
from src.preprocessing.chunking import create_chunks

# Chemin du PDF
pdf_path = "data/raw/2020.jeptalnrecital-taln.26.pdf"

# Extraction des pages
pages = extract_text_from_pdf(pdf_path)

# Création des chunks
chunks = create_chunks(
    pages=pages,
    source="2020.jeptalnrecital-taln.26.pdf",
    chunk_size=500,
    overlap=100
)

# Afficher les résultats
print("Nombre total de pages :", len(pages))
print("Nombre total de chunks :", len(chunks))

print("\n========== PREMIER CHUNK ==========")
print("Chunk ID :", chunks[0]["chunk_id"])
print("Source :", chunks[0]["source"])
print("Page :", chunks[0]["page"])
print("Texte :")
print(chunks[0]["text"])

print("\n========== STATISTIQUES ==========")
for chunk in chunks[:10]:
    print(
        f"Chunk {chunk['chunk_id']} | "
        f"Page {chunk['page']} | "
        f"{len(chunk['text'])} caractères"
    )
