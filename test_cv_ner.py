
from src.preprocessing.pdf_extractor import extract_text_from_pdf
from src.ner.scientific_ner import extract_scientific_entities, display_entities

# 1. Extraire le texte du CV
pdf_path = "data/raw/exemple_cv.pdf"  # chemin vers le CV à analyser

pages = extract_text_from_pdf(pdf_path)

text = "\n".join(
    page["text"]
    for page in pages
    if page["text"].strip()
)

# 2. Découper le texte en blocs
# GLiNER limite le nombre de tokens traités.
chunks = [
    text[i:i + 700]
    for i in range(0, len(text), 700)
]

# 3. Extraire les entités de chaque bloc
all_entities = []

for chunk in chunks:
    entities = extract_scientific_entities(
        chunk,
        threshold=0.2
    )
    all_entities.extend(entities)

# 4. Éviter les doublons
unique_entities = {}

for entity in all_entities:
    key = (entity["text"].lower(), entity["label"])

    if key not in unique_entities:
        unique_entities[key] = entity

# 5. Afficher les résultats
display_entities(list(unique_entities.values()))
