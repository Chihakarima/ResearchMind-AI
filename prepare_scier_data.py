import csv
import json
import random
from pathlib import Path


source_dir = Path("data/relation_extraction/SciER/SciER/LLM")
output_dir = Path("data/relation_extraction/processed")
output_dir.mkdir(parents=True, exist_ok=True)

random_generator = random.Random(42)


def convert_split(split_name: str) -> None:
    source_file = source_dir / f"{split_name}.jsonl"

    if not source_file.exists():
        print(f"Fichier ignoré : {source_file}")
        return

    output_file = output_dir / f"{split_name}.csv"
    rows = []

    with source_file.open("r", encoding="utf-8") as file:
        for line in file:
            example = json.loads(line)
            sentence = example["sentence"]
            entities = list(dict.fromkeys(
                entity[0] for entity in example.get("ner", [])
            ))
            relations = example.get("rel", [])

            known_pairs = set()

            for subject, relation, object_ in relations:
                known_pairs.add((subject, object_))
                rows.append({
                    "text": (
                        f"{sentence} "
                        f"[SUBJECT] {subject} [OBJECT] {object_}"
                    ),
                    "label": relation,
                })

            # Ajouter quelques paires sans relation comme exemples négatifs.
            negative_pairs = [
                (subject, object_)
                for subject in entities
                for object_ in entities
                if subject != object_
                and (subject, object_) not in known_pairs
            ]

            number_of_negatives = min(len(negative_pairs), len(relations) * 2)
            if number_of_negatives:
                selected_pairs = random_generator.sample(
                    negative_pairs,
                    number_of_negatives,
                )

                for subject, object_ in selected_pairs:
                    rows.append({
                        "text": (
                            f"{sentence} "
                            f"[SUBJECT] {subject} [OBJECT] {object_}"
                        ),
                        "label": "NO_RELATION",
                    })

    with output_file.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["text", "label"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"{split_name} : {len(rows)} exemples créés dans {output_file}")


for split in ("train", "dev", "test"):
    convert_split(split)