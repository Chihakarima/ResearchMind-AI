"""Évalue l'extraction d'entités GLiNER sur des annotations de référence."""

import argparse
import csv
import json
from pathlib import Path
import sys


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DEFAULT_DATASET = PROJECT_DIR / "data" / "ner" / "evaluation.csv"


def _load_examples(dataset_path: Path) -> list[dict]:
    with dataset_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"text", "expected_entities"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Le CSV doit contenir les colonnes text et expected_entities. "
                f"Colonnes manquantes : {', '.join(sorted(missing))}"
            )

        examples = []
        for index, row in enumerate(reader, start=1):
            text = (row.get("text") or "").strip()
            raw_entities = (row.get("expected_entities") or "").strip()
            if not text or not raw_entities:
                raise ValueError(
                    f"L'exemple {index} doit contenir un texte et une liste JSON d'entités."
                )
            try:
                entities = json.loads(raw_entities)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"La liste d'entités de l'exemple {index} n'est pas un JSON valide."
                ) from error
            if not isinstance(entities, list):
                raise ValueError(
                    f"Les entités de l'exemple {index} doivent former une liste JSON."
                )
            for entity in entities:
                if not isinstance(entity, dict) or not all(
                    key in entity for key in ("start", "end", "label")
                ):
                    raise ValueError(
                        f"Chaque entité de l'exemple {index} doit avoir start, end et label."
                    )
                try:
                    start, end = int(entity["start"]), int(entity["end"])
                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Les offsets de l'exemple {index} doivent être des entiers."
                    ) from error
                if not 0 <= start < end <= len(text):
                    raise ValueError(
                        f"Les offsets d'une entité de l'exemple {index} sont invalides."
                    )
                if entity.get("text") and text[start:end] != entity["text"]:
                    raise ValueError(
                        f"Le texte d'une entité de l'exemple {index} ne correspond pas à ses offsets."
                    )
                entity["start"], entity["end"] = start, end
            examples.append({"text": text, "entities": entities})

    if not examples:
        raise ValueError(f"Aucun exemple trouvé dans {dataset_path}")
    return examples


def evaluate(
    dataset_path: Path,
    output_path: Path | None = None,
    threshold: float = 0.4,
) -> dict[str, float]:
    if not 0 <= threshold <= 1:
        raise ValueError("threshold doit être compris entre 0 et 1.")

    examples = _load_examples(dataset_path)
    # Importer après validation, car cet import charge les poids GLiNER.
    from src.ner.scientific_ner import extract_scientific_entities

    true_positive = 0
    predicted_total = 0
    gold_total = 0
    output_rows = []

    for index, example in enumerate(examples, start=1):
        predictions = extract_scientific_entities(
            example["text"],
            threshold=threshold,
        )
        gold = example["entities"]

        predicted_keys = {
            (int(entity["start"]), int(entity["end"]), str(entity["label"]))
            for entity in predictions
        }
        gold_keys = {
            (int(entity["start"]), int(entity["end"]), str(entity["label"]))
            for entity in gold
        }
        true_positive += len(predicted_keys & gold_keys)
        predicted_total += len(predicted_keys)
        gold_total += len(gold_keys)
        output_rows.append({
            "text": example["text"],
            "expected_entities": json.dumps(gold, ensure_ascii=False),
            "predicted_entities": json.dumps(predictions, ensure_ascii=False),
        })
        print(
            f"Exemple {index}/{len(examples)} : "
            f"{len(predicted_keys & gold_keys)} entité(s) exacte(s)"
        )

    precision = true_positive / predicted_total if predicted_total else 0.0
    recall = true_positive / gold_total if gold_total else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    print("\n=== Évaluation NER (correspondance exacte span + label) ===")
    print(f"Entités prédites : {predicted_total}")
    print(f"Entités de référence : {gold_total}")
    print(f"Précision : {precision:.4f}")
    print(f"Rappel : {recall:.4f}")
    print(f"F1 micro : {f1:.4f}")

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["text", "expected_entities", "predicted_entities"],
            )
            writer.writeheader()
            writer.writerows(output_rows)
        print(f"Prédictions détaillées : {output_path}")

    return {
        "precision": precision,
        "recall": recall,
        "f1_micro": f1,
        "predicted": predicted_total,
        "gold": gold_total,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évalue le NER scientifique GLiNER.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()
    evaluate(args.dataset, args.output, args.threshold)
