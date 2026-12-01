from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# Trouver le modèle enregistré dans le dossier du projet.
PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models" / "scibert_arxiv10"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()


def classify_abstract(text: str) -> dict:
    """Prédit la catégorie d'un résumé scientifique en anglais."""

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_id = int(torch.argmax(probabilities).item())

    return {
        "category": model.config.id2label[predicted_id],
        "confidence": float(probabilities[predicted_id].item()),
    }


if __name__ == "__main__":
    abstract = input("Colle un résumé scientifique en anglais : ")
    result = classify_abstract(abstract)

    print("\nCatégorie prédite :", result["category"])
    print("Confiance :", round(result["confidence"], 3))