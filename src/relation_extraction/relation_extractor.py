import re
from transformers import pipeline


MODEL_NAME = "Babelscape/mrebel-base"

# Charger mREBEL sur le CPU.
# low_cpu_mem_usage=False : évite l'erreur "meta tensor".
extractor = pipeline(
    "translation_xx_to_yy",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=-1,
    model_kwargs={"low_cpu_mem_usage": False},
)


def parse_triplets(generated_text: str) -> list[dict]:
    """Lire sujet, objet et relation dans la sortie du modèle."""

    text = (
        generated_text
        .replace("<s>", "")
        .replace("<pad>", "")
        .replace("</s>", "")
    )

    # Dans la sortie testée, les marqueurs __...__ séparent
    # le sujet, l'objet et la relation.
    elements = [
        element.strip()
        for element in re.split(r"__[a-z]{2,3}__", text)
        if element.strip()
    ]

    triplets = []

    for index in range(0, len(elements) - 2, 3):
        subject, object_text, relation = elements[index:index + 3]

        triplets.append({
            "head": subject,
            "head_type": "",
            "relation": relation,
            "tail": object_text,
            "tail_type": "",
        })

    return triplets


def extract_relations(text: str, language: str = "fr") -> list[dict]:
    """Extraire des relations, phrase par phrase."""

    if not isinstance(text, str) or not text.strip():
        return []

    language = language.strip().lower()
    if language not in ("fr", "en"):
        raise ValueError("La langue doit être 'fr' ou 'en'.")

    sentences = [
        sentence
        for sentence in re.split(r"(?<=[.!?])\s+", text.strip())
        if sentence.strip()
    ]

    triplets = []
    seen = set()

    for sentence in sentences:

        result = extractor(
            sentence,
            src_lang=language,
            tgt_lang=language,
            return_tensors=True,
            return_text=False,
        )[0]

        generated_text = extractor.tokenizer.batch_decode(
            [result["translation_token_ids"]],
            skip_special_tokens=False,
        )[0]

        for triplet in parse_triplets(generated_text):

            key = (
                triplet["head"].lower(),
                triplet["relation"].lower(),
                triplet["tail"].lower(),
            )

            if key not in seen:
                seen.add(key)
                triplets.append(triplet)

    return triplets

if __name__ == "__main__":
    language = input("Langue du texte (fr/en) : ").strip().lower()
    text = input("Colle une phrase scientifique : ")

    relations = extract_relations(text, language)

    if not relations:
        print("Aucune relation détectée.")
    else:
        print("\nRelations détectées :")
        for relation in relations:
            print(
                relation["head"],
                "--",
                relation["relation"],
                "-->",
                relation["tail"],
            )