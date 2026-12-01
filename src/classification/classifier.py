from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.translation.translator import translate_fr_to_en


LABELS_FR = {
    "astro-ph": "Astrophysique",
    "cond-mat": "Physique de la matière condensée",
    "cs": "Informatique",
    "eess": "Génie électrique et systèmes",
    "hep-ph": "Physique des particules",
    "hep-th": "Physique théorique des particules",
    "math": "Mathématiques",
    "physics": "Physique",
    "quant-ph": "Physique quantique",
    "stat": "Statistiques",
}

project_dir = Path(__file__).resolve().parents[2]
model_dir = project_dir / "models" / "scibert_arxiv10"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_dir)

# low_cpu_mem_usage=False et device_map=None : les poids sont chargés
# complètement en mémoire (évite l'erreur "meta tensor").
model = AutoModelForSequenceClassification.from_pretrained(
    model_dir,
    low_cpu_mem_usage=False,
    device_map=None,
)
model.to(device)
model.eval()


def classify_abstract(text: str, language: str) -> dict:
    """Classe un résumé anglais ou un résumé français traduit en anglais."""

    language = language.lower().strip()

    if language == "fr":
        english_text = translate_fr_to_en(text)
    elif language == "en":
        english_text = text
    else:
        raise ValueError("La langue doit être 'fr' ou 'en'.")

    inputs = tokenizer(
        english_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits
        probabilities = torch.softmax(logits, dim=1)[0]

    predicted_id = int(torch.argmax(probabilities).item())
    category = model.config.id2label[predicted_id]

    return {
        "category": category,
        "category_fr": LABELS_FR.get(category, category),
        "confidence": float(probabilities[predicted_id].item()),
        "translated_text": english_text,
    }


if __name__ == "__main__":
    language = input("Langue du résumé (fr/en) : ").strip().lower()
    abstract = input("Colle le résumé scientifique : ")

    result = classify_abstract(abstract, language)

    if language == "fr":
        print("\nTraduction en anglais :", result["translated_text"])

    print("Catégorie prédite :", result["category_fr"])
    print("Confiance :", round(result["confidence"], 3))