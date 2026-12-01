from src.preprocessing.pdf_extractor import extract_text_from_pdf
from src.preprocessing.chunking import create_chunks
from src.relation_extraction.relation_extractor import extract_relations

pdf_path = "data/raw/2020.jeptalnrecital-taln.26.pdf"

pages = extract_text_from_pdf(pdf_path)
chunks = create_chunks(
    pages,
    source=pdf_path,
    chunk_size=500,
    overlap=100,
)

print("Nombre de passages :", len(chunks))

for chunk in [c for c in chunks if c["page"] >= 2][:5]:
    print(f"\nPage {chunk['page']} | Chunk {chunk['chunk_id']}")
    print("Texte :", chunk["text"][:500])

    relations = extract_relations(chunk["text"], language="fr")

    if relations:
        for relation in relations:
            print(
                "Relation :",
                relation["head"],
                "--",
                relation["relation"],
                "-->",
                relation["tail"],
            )
    else:
        print("Aucune relation détectée.")