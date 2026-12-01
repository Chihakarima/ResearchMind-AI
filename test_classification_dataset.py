from datasets import load_dataset

dataset = load_dataset("effectiveML/ArXiv-10", split="train")

categories = sorted(set(dataset["label"]))

print("Nombre d'articles :", len(dataset))
print("Catégories disponibles :")

for category in categories:
    print("-", category)