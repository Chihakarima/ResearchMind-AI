import csv
from pathlib import Path

source = Path("data/relation_extraction/exemples_verifies.csv")
destination = Path("data/relation_extraction/exemples_verifies_propres.csv")

examples = []
seen = set()
ignored = 0

with source.open("r", encoding="utf-8-sig", newline="") as file:
    reader = csv.reader(file)
    next(reader, None)  # Ignore l'en-tête

    for row in reader:
        if len(row) < 4:
            ignored += 1
            continue

        phrase, sujet, objet, relation = [
            value.strip() for value in row[:4]
        ]

        if relation == "Compare-":
            relation = "Compare-With"

        if not all((phrase, sujet, objet, relation)):
            ignored += 1
            continue

        example = (phrase, sujet, objet, relation)
        if example in seen:
            continue

        seen.add(example)
        examples.append(example)

with destination.open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["phrase", "sujet", "objet", "relation"])
    writer.writerows(examples)

print(f"Exemples propres : {len(examples)}")
print(f"Lignes ignorées : {ignored}")
print(f"Copie créée : {destination}")
