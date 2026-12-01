import csv
import random
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)


MODEL_DIR = Path("models/scibert_relations_scier_v3")
TEST_FILE = Path("data/relation_extraction/processed/test.csv")
BATCH_SIZE = 8
MAX_LENGTH = 192
EXEMPLES_PAR_CATEGORIE = 50

random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Lire le jeu de test.
with TEST_FILE.open("r", encoding="utf-8-sig", newline="") as file:
    all_rows = list(csv.DictReader(file))

# Sélectionner jusqu'à 50 exemples dans chaque catégorie.
groups = {}
for row in all_rows:
    groups.setdefault(row["label"], []).append(row)

rows = []
for group in groups.values():
    rows.extend(
        random.sample(group, min(len(group), EXEMPLES_PAR_CATEGORIE))
    )

random.shuffle(rows)
print("Exemples évalués :", len(rows))

# Charger SciBERT déjà entraîné.
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()

# Préparer les textes pour SciBERT.
encodings = tokenizer(
    [row["text"] for row in rows],
    truncation=True,
    max_length=MAX_LENGTH,
)

dataset = [
    {key: encodings[key][index] for key in encodings}
    for index in range(len(rows))
]

batches = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    collate_fn=DataCollatorWithPadding(tokenizer=tokenizer),
)

# Prédire les catégories.
predicted_ids = []

with torch.no_grad():
    for batch in batches:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }
        logits = model(**batch).logits
        predicted_ids.extend(
            torch.argmax(logits, dim=1).cpu().tolist()
        )

# Préparer les vraies réponses et les noms des catégories.
label_to_id = model.config.label2id
true_ids = [label_to_id[row["label"]] for row in rows]

labels = sorted(label_to_id.values())
target_names = [
    label
    for label, label_id in sorted(
        label_to_id.items(),
        key=lambda item: item[1],
    )
]

# Afficher précision, rappel et F1 par catégorie.
print("\nRésultats par catégorie :")
print(
    classification_report(
        true_ids,
        predicted_ids,
        labels=labels,
        target_names=target_names,
        zero_division=0,
        digits=3,
    )
)