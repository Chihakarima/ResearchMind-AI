
from gliner import GLiNER

# ==========================================
# 1. CONFIGURATION DU MODELE
# ==========================================

MODEL_NAME = "urchade/gliner_multi-v2.1"
THRESHOLD = 0.4

# Charger le modèle une seule fois
model = GLiNER.from_pretrained(MODEL_NAME)


# ==========================================
# 2. CATEGORIES SCIENTIFIQUES
# ==========================================


LABELS_DISPLAY = {
    "nom d'une architecture de réseau neuronal, comme U-Net, ResNet ou EfficientNet": "Architecture neuronale",
    "nom d'un modèle de langage ou modèle NLP, comme BERT, GPT ou DistilBERT": "Modèle de langage",
    "nom d'un dataset ou jeu de données": "Dataset",
    "nom d'un benchmark scientifique, comme GLUE ou SQuAD": "Benchmark",
    "nom d'une méthode ou technique informatique, comme Transfer Learning, Fine-Tuning ou Ensemble Learning": "Méthode",
    "nom d'une métrique d'évaluation, comme Accuracy, Precision, Recall, F1-Score ou AUC": "Métrique",
    "nom d'un hyperparamètre, comme Learning Rate, Batch Size ou Epochs": "Hyperparamètre",
    "nom d'une bibliothèque ou framework IA, comme PyTorch, TensorFlow ou Scikit-Learn": "Bibliothèque IA",
    "nom d'un outil de développement ou MLOps, comme Docker, MLflow, Git ou GitHub": "Outil MLOps",
    "nom d'un framework de développement web, comme Streamlit, Flask ou Angular": "Framework web",
    "nom d'un domaine scientifique, comme NLP, Machine Learning ou Computer Vision": "Domaine scientifique",
    "nom d'une organisation, université ou entreprise": "Organisation",
    "nom d'une ressource lexicale, comme WordNet": "Ressource lexicale",
    "nom d'une conférence scientifique": "Conférence",
}

LABELS = list(LABELS_DISPLAY)

# Corrections pour les termes que GLiNER classe souvent de travers
KNOWN_CATEGORIES = {
    "u-net": "Architecture neuronale",
    "resnet": "Architecture neuronale",
    "resnet50": "Architecture neuronale",
    "efficientnet": "Architecture neuronale",
    "efficientnetb0": "Architecture neuronale",
    "distilbert": "Modèle de langage",
    "bert": "Modèle de langage",
    "fine-tuning": "Méthode",
    "transfer learning": "Méthode",
    "ensemble learning": "Méthode",
    "streamlit": "Framework web",
    "flask": "Framework web",
    "angular": "Framework web",
    "mlflow": "Outil MLOps",
    "docker": "Outil MLOps",
    "agentops": "Outil MLOps",
    "tool calling": "Méthode",
}
# ==========================================
# 3. EXTRACTION DES ENTITES
# ==========================================

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def extract_scientific_entities(text: str, threshold: float = THRESHOLD):

    if not isinstance(text, str) or not text.strip():
        return []

    if not 0 <= threshold <= 1:
        raise ValueError("Le seuil doit être compris entre 0 et 1.")

    best = {}
    step = CHUNK_SIZE - CHUNK_OVERLAP

    for offset in range(0, len(text), step):

        chunk = text[offset:offset + CHUNK_SIZE]

        if not chunk.strip():
            continue

        entities = model.predict_entities(
            chunk,
            LABELS,
            threshold=threshold
        )

        for entity in entities:

            name = entity["text"].strip()
            key = name.lower()
            score = round(float(entity["score"]), 4)

            # Catégorie courte, corrigée si le terme est connu
            category = KNOWN_CATEGORIES.get(
                key,
                LABELS_DISPLAY[entity["label"]]
            )

            # Une seule ligne par entité : le meilleur score
            if key not in best or score > best[key]["score"]:
                best[key] = {
                    "text": name,
                    "label": category,
                    "score": score,
                    "start": entity["start"] + offset,
                    "end": entity["end"] + offset
                }

    return list(best.values())


# ==========================================
# 4. AFFICHAGE DES ENTITES
# ==========================================

def display_entities(entities):

    if not entities:
        print("Aucune entité scientifique détectée.")
        return

    print("\n========== ENTITES SCIENTIFIQUES ==========\n")

    for i, entity in enumerate(entities, start=1):

        print(f"Entité {i}")
        print(f"Texte      : {entity['text']}")
        print(f"Catégorie  : {entity['label']}")
        print(f"Score      : {entity['score']}")
        print(f"Début      : {entity['start']}")
        print(f"Fin        : {entity['end']}")
        print("-------------------------------------------")


# ==========================================
# 5. TEST SIMPLE
# ==========================================

if __name__ == "__main__":

    example_text = """
    BERT est un modèle de langage développé par Google.
    Il a été évalué sur le benchmark GLUE.
    WordNet est une ressource lexicale utilisée en NLP.
    """

    entities = extract_scientific_entities(example_text)

    display_entities(entities)
