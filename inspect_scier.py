import json
from collections import Counter

file_path = "data/relation_extraction/SciER/SciER/LLM/train.jsonl"

nombre_phrases = 0
relations = Counter()

with open(file_path, "r", encoding="utf-8") as file:
    for line in file:
        example = json.loads(line)
        nombre_phrases += 1

        for relation in example.get("rel", []):
            relations[relation[1]] += 1

print("Nombre de phrases :", nombre_phrases)
print("\nRelations présentes :")

for nom, nombre in relations.most_common():
    print(f"{nom} : {nombre}")