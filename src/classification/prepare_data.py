from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_dataset


dataset = load_dataset("effectiveML/ArXiv-10", split="train")
dataset = dataset.shuffle(seed=42)

target_per_category = 100
counts = Counter()
examples = []

for article in dataset:
    category = article["label"]

    if counts[category] < target_per_category:
        examples.append({
            "abstract": article["abstract"],
            "label": category,
        })
        counts[category] += 1

    if len(counts) == 10 and all(
        count == target_per_category for count in counts.values()
    ):
        break

output_path = Path("data/classification/arxiv10_small.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

pd.DataFrame(examples).to_csv(output_path, index=False, encoding="utf-8")

print("Exemples préparés :", len(examples))
print("Nombre par catégorie :", dict(sorted(counts.items())))
print("Fichier créé :", output_path)