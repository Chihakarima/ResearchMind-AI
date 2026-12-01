from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification


MODEL_NAME = "allenai/scibert_scivocab_uncased"
DATA_PATH = "data/classification/arxiv10_small.csv"
OUTPUT_DIR = "models/scibert_arxiv10"
MAX_LENGTH = 128
BATCH_SIZE = 4
EPOCHS = 1


# Lire les résumés et leurs catégories.
data = pd.read_csv(DATA_PATH)
texts = data["abstract"].fillna("").tolist()

# Transformer les catégories texte en nombres.
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(data["label"])

# Garder des exemples de chaque catégorie dans les deux groupes.
train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)

print("Exemples pour l'entraînement :", len(train_texts))
print("Exemples pour la vérification :", len(test_texts))

# Charger le tokenizer et SciBERT avec une couche de classification.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

id2label = {
    index: label
    for index, label in enumerate(label_encoder.classes_)
}
label2id = {
    label: index
    for index, label in id2label.items()
}

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(label_encoder.classes_),
    id2label=id2label,
    label2id=label2id,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("Entraînement sur :", device)


class AbstractDataset(Dataset):
    def __init__(self, texts, labels):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }
        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long,
        )
        return item


train_dataset = AbstractDataset(train_texts, train_labels)
test_dataset = AbstractDataset(test_texts, test_labels)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

# Entraîner SciBERT.
model.train()

for epoch in range(EPOCHS):
    total_loss = 0

    for batch_number, batch in enumerate(train_loader, start=1):
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()
        output = model(**batch)
        output.loss.backward()
        optimizer.step()

        total_loss += output.loss.item()

        if batch_number % 10 == 0:
            print(f"Époque {epoch + 1} : lot {batch_number}/{len(train_loader)}")

    average_loss = total_loss / len(train_loader)
    print(f"Perte moyenne : {average_loss:.4f}")


# Vérifier les prédictions sur les exemples réservés.
model.eval()
all_predictions = []

with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        predictions = torch.argmax(output.logits, dim=1)
        all_predictions.extend(predictions.cpu().tolist())


print("\nRésultats par catégorie :")
print(
    classification_report(
        test_labels,
        all_predictions,
        labels=list(range(len(label_encoder.classes_))),
        target_names=label_encoder.classes_,
        zero_division=0,
    )
)

# Enregistrer le modèle entraîné et son tokenizer.
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Modèle enregistré dans :", OUTPUT_DIR)