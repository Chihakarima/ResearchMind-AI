import re
from transformers import pipeline


MODEL_NAME = "Babelscape/mrebel-base"

# Charger mREBEL sur le processeur.
extractor = pipeline(
    "translation_xx_to_yy",
    model=MODEL_NAME,
    tokenizer=MODEL_NAME,
    device=-1,
)


def parse_triplets(text: str) -> list[dict]:
    """Lire sujet, objet et relation dans la sortie observée."""
    text = (
        text.replace("<s>", "")
        .replace("<pad>", "")
        .replace("</s>", "")
    )

    elements = [
        element.strip()
        for element in re.split(r"__[a-z]{2,3}__", text)
        if element.strip()
    ]

    relations = []

    for index in range(0, len(elements) - 2, 3):
        sujet, objet, relation = elements[index:index + 3]
        relations.append({
            "sujet": sujet,
            "objet": objet,
            "relation": relation,
        })

    return relations


if __name__ == "__main__":
    phrase = "BERT is based on the Transformer architecture."

    result = extractor(
        phrase,
        src_lang="en",
        tgt_lang="en",
        return_tensors=True,
        return_text=False,
    )[0]

    texte_brut = extractor.tokenizer.batch_decode(
        [result["translation_token_ids"]],
        skip_special_tokens=False,
    )[0]

    print("Sortie brute :", texte_brut)

    relations = parse_triplets(texte_brut)
    print("\nRelations détectées :")

    if not relations:
        print("Aucune relation détectée.")
    else:
        for relation in relations:
            print(
                relation["sujet"],
                "--",
                relation["relation"],
                "-->",
                relation["objet"],
            )