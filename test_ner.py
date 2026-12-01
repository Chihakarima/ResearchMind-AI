
from src.ner.scientific_ner import extract_scientific_entities

text = """
BERT est un modèle de langage.
Il est évalué sur le benchmark GLUE.
WordNet est une ressource lexicale.
ResNet50 est une architecture de Deep Learning.
PyTorch est une bibliothèque utilisée en intelligence artificielle.
"""

entities = extract_scientific_entities(text, threshold=0.3)

print("\n===== ENTITÉS DÉTECTÉES =====")

for entity in entities:
    print(
        f"{entity['text']} | "
        f"{entity['label']} | "
        f"Score : {entity['score']}"
    )
