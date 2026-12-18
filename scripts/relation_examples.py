import csv
import random
from pathlib import Path

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)


MODEL_DIR = Path("models/scibert_relations_scier_v3")
TEST_FILE = Path("data/relation_extraction/processed/test.csv")
N_EXAMPLES = 100

random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Charger les exemples du jeu de test.
with TEST_FILE.open("r", encoding="utf-8-sig", newline="") as file:
    rows = list(csv.DictReader(file))

# Choisir des exemples au hasard.
examples = random.sample(rows, min(N_EXAMPLES, len(rows)))

# Charger le modèle v3.
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()

correct = 0

print(f"Test de {len(examples)} exemples\n")

for index, row in enumerate(examples, start=1):
    inputs = tokenizer(
        row["text"],
        return_tensors="pt",
        truncation=True,
        max_length=192,
    )
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probabilities = torch.softmax(logits, dim=0)

    predicted_id = int(torch.argmax(probabilities).item())
    predicted_label = model.config.id2label[predicted_id]
    confidence = probabilities[predicted_id].item()
    expected_label = row["label"]

    is_correct = predicted_label == expected_label
    if is_correct:
        correct += 1

    status = "OK" if is_correct else "ERREUR"

    print(f"{index}. {status}")
    print(f"   Attendu    : {expected_label}")
    print(f"   Prédit     : {predicted_label} ({confidence:.3f})")
    print(f"   Exemple    : {row['text'][:220]}")
    print()

accuracy = correct / len(examples) if examples else 0

print(f"Résultat : {correct}/{len(examples)} corrects")
print(f"Accuracy sur ces exemples : {accuracy:.1%}")