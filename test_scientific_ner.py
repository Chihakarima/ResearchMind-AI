
from src.preprocessing.pdf_extractor import extract_text_from_pdf
from src.preprocessing.chunking import create_chunks
from src.ner.scientific_ner import extract_scientific_entities

# 1. Extraire le texte du PDF
pdf_path = "data/raw/2020.jeptalnrecital-taln.26.pdf"

pages = extract_text_from_pdf(pdf_path)

print("Nombre de pages :", len(pages))

# 2. Découper les pages en petits morceaux
chunks = create_chunks(
    pages,
    source=pdf_path,
    chunk_size=500,
    overlap=100
)

print("Nombre de chunks :", len(chunks))

# 3. Analyser chaque chunk avec GLiNER
for chunk in chunks:

    entities = extract_scientific_entities(chunk["text"])

    if entities:
        print(f"\n===== PAGE {chunk['page']} | CHUNK {chunk['chunk_id']} =====")

        for entity in entities:
            print(
                entity["text"],
                "->",
                entity["label"],
                "| Score :",
                round(entity["score"], 3)
            )
