import re
from functools import lru_cache

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


# Si ton ancien translator.py utilisait un autre modèle,
# remets ici son nom.
MODEL_NAME = "Helsinki-NLP/opus-mt-fr-en"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def _load_translator():
    """Charge le modèle une seule fois, au premier appel."""

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    # low_cpu_mem_usage=False et device_map=None :
    # évite l'erreur "meta tensor".
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_NAME,
        low_cpu_mem_usage=False,
        device_map=None,
    )
    model.to(device)
    model.eval()

    return tokenizer, model


def _split_sentences(text: str) -> list[str]:
    """Découpe un texte en phrases pour ne pas dépasser la limite du modèle."""

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence for sentence in sentences if sentence.strip()]


def translate_fr_to_en(text: str) -> str:
    """Traduit un texte français en anglais, phrase par phrase."""

    if not isinstance(text, str) or not text.strip():
        return ""
        # Le modèle ne connaît pas certains acronymes français
    text = text.replace("PFE", "projet de fin d'études")

    tokenizer, model = _load_translator()
    sentences = _split_sentences(text)

    translations = []
    batch_size = 8

    for start in range(0, len(sentences), batch_size):
        batch = sentences[start:start + batch_size]

        inputs = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                num_beams=4,
                max_new_tokens=256,
            )

        translations.extend(
            tokenizer.batch_decode(outputs, skip_special_tokens=True)
        )

    return " ".join(translations)


if __name__ == "__main__":
    exemple = (
        "BERT est un modèle de langage. "
        "Il est évalué sur plusieurs tâches de classification."
    )
    print(translate_fr_to_en(exemple))