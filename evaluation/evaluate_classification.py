"""Évalue le classifieur SciBERT sur le même découpage que l'entraînement."""

import argparse
import csv
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModelForSequenceClassification, AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_DIR / "data" / "classification" / "arxiv10_small.csv"
MODEL_DIR = PROJECT_DIR / "models" / "scibert_arxiv10"
MAX_LENGTH = 128
BATCH_SIZE = 8


def evaluate(dataset_path: Path, output_path: Path | None = None) -> dict:
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(
            f"Modèle absent : {MODEL_DIR}. Entraîne-le d'abord avec "
            "python src/classification/train_scibert.py"
        )

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"abstract", "label"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Le CSV doit contenir les colonnes abstract et label. "
                f"Colonnes manquantes : {', '.join(sorted(missing))}"
            )
        examples = [
            row for row in reader
            if row.get("abstract", "").strip() and row.get("label", "").strip()
        ]

    if len(examples) < 2:
        raise ValueError("Le jeu de données doit contenir au moins deux exemples.")

    texts = [row["abstract"].strip() for row in examples]
    labels = [row["label"].strip() for row in examples]
    indices = list(range(len(examples)))
    _, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    test_texts = [texts[index] for index in test_indices]
    y_true = [labels[index] for index in test_indices]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()

    id2label = model.config.id2label
    label_names = [
        id2label.get(index, id2label.get(str(index), str(index)))
        for index in range(model.config.num_labels)
    ]
    y_pred = []
    confidences = []

    with torch.inference_mode():
        for start in range(0, len(test_texts), BATCH_SIZE):
            batch_texts = test_texts[start:start + BATCH_SIZE]
            batch = tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=MAX_LENGTH,
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            probabilities = torch.softmax(model(**batch).logits, dim=1)
            scores, predicted_ids = probabilities.max(dim=1)
            y_pred.extend(label_names[index] for index in predicted_ids.cpu().tolist())
            confidences.extend(scores.cpu().tolist())

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    print(f"Échantillons de test : {len(y_true)}")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Macro F1 : {macro_f1:.4f}")
    print(f"Weighted F1 : {weighted_f1:.4f}")
    print("\nRapport par catégorie :")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=label_names,
            target_names=label_names,
            zero_division=0,
        )
    )

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["abstract", "true_label", "predicted_label", "confidence", "correct"],
            )
            writer.writeheader()
            for text, truth, prediction, confidence in zip(
                test_texts, y_true, y_pred, confidences
            ):
                writer.writerow({
                    "abstract": text,
                    "true_label": truth,
                    "predicted_label": prediction,
                    "confidence": f"{confidence:.4f}",
                    "correct": truth == prediction,
                })
        print(f"Prédictions détaillées : {output_path}")

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "test_size": len(y_true),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évalue le modèle SciBERT local.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.dataset, args.output)
