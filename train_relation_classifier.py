import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


BASE_MODEL = "allenai/scibert_scivocab_uncased"
DATA_DIR = Path("data/relation_extraction/processed")
OUTPUT_DIR = Path("models/scibert_relations_scier_v3")

random.seed(42)


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def take_sample(rows, limit):
    if len(rows) <= limit:
        return rows
    return random.sample(rows, limit)


def take_balanced_sample(rows, samples_per_label=200):
    groups = {}

    for row in rows:
        groups.setdefault(row["label"], []).append(row)

    sample = []

    for label, group in groups.items():
        limit = 400 if label == "NO_RELATION" else samples_per_label
        sample.extend(random.sample(group, min(len(group), limit)))

    random.shuffle(sample)
    return sample


class RelationDataset(Dataset):
    def __init__(self, rows, tokenizer, label_to_id):
        self.encodings = tokenizer(
            [row["text"] for row in rows],
            truncation=True,
            max_length=192,
        )
        self.labels = [label_to_id[row["label"]] for row in rows]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: torch.tensor(values[index])
            for key, values in self.encodings.items()
        }
        item["labels"] = torch.tensor(self.labels[index])
        return item


# Charger les données.
train_rows = read_csv(DATA_DIR / "train.csv")
dev_rows = take_sample(read_csv(DATA_DIR / "dev.csv"), 500)
test_rows = take_sample(read_csv(DATA_DIR / "test.csv"), 500)

# Préparer un entraînement équilibré.
train_rows = take_balanced_sample(train_rows, samples_per_label=200)

print("Exemples d'entraînement :", len(train_rows))
print("Exemples par catégorie :")

for label in sorted({row["label"] for row in train_rows}):
    count = sum(row["label"] == label for row in train_rows)
    print(f"  {label} : {count}")

# Créer les correspondances entre catégories et nombres.
all_train_rows = read_csv(DATA_DIR / "train.csv")
labels = sorted({row["label"] for row in all_train_rows})

label_to_id = {label: index for index, label in enumerate(labels)}
id_to_label = {index: label for label, index in label_to_id.items()}

# Charger SciBERT.
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=len(labels),
    label2id=label_to_id,
    id2label=id_to_label,
)

# Transformer les données pour SciBERT.
train_dataset = RelationDataset(train_rows, tokenizer, label_to_id)
dev_dataset = RelationDataset(dev_rows, tokenizer, label_to_id)
test_dataset = RelationDataset(test_rows, tokenizer, label_to_id)


def calculate_metrics(prediction):
    predicted_ids = np.argmax(prediction.predictions, axis=-1)

    return {
        "accuracy": accuracy_score(
            prediction.label_ids,
            predicted_ids,
        ),
        "macro_f1": f1_score(
            prediction.label_ids,
            predicted_ids,
            average="macro",
            zero_division=0,
        ),
    }


# Paramètres d'entraînement sur le CPU.
training_args = TrainingArguments(
    output_dir=str(OUTPUT_DIR),
    num_train_epochs=2,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",
    save_strategy="no",
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_steps=25,
    report_to="none",
    dataloader_pin_memory=False,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=calculate_metrics,
)

print("\nEntraînement équilibré sur le CPU, pendant 2 époques...")
trainer.train()

print("\nRésultats provisoires sur 500 exemples de test :")
test_results = trainer.evaluate(test_dataset)
print(test_results)

# Enregistrer ce nouveau modèle.
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
trainer.save_model(str(OUTPUT_DIR))
tokenizer.save_pretrained(str(OUTPUT_DIR))

with (OUTPUT_DIR / "labels.json").open("w", encoding="utf-8") as file:
    json.dump(label_to_id, file, indent=2, ensure_ascii=False)

print(f"\nNouveau modèle enregistré dans : {OUTPUT_DIR}")