"""Résumé scientifique de documents PDF avec Mistral et Ollama."""

import argparse
import re
from functools import lru_cache
from pathlib import Path

import ollama
from transformers import AutoTokenizer


MODEL_NAME = "mistral:latest"
TOKENIZER_NAME = "mistralai/Mistral-7B-Instruct-v0.2"

# Configuration du modèle
NUM_CTX = 4096
MAX_INPUT_TOKENS = 2000
OVERLAP_TOKENS = 150
MAX_SUMMARY_TOKENS = 1200

# Marge réservée aux instructions et à la génération
CONTEXT_MARGIN = 600


@lru_cache(maxsize=1)
def get_tokenizer():
    """Charge le tokenizer une seule fois."""
    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


def clean_text(text: str) -> str:
    """Nettoie le texte extrait du PDF."""

    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def count_tokens(text: str) -> int:
    """Compte les tokens avec le tokenizer de Mistral."""

    return len(
        get_tokenizer().encode(text, add_special_tokens=False)
    )


def split_text(text: str) -> list[str]:
    """Découpe le texte en blocs selon le nombre de tokens."""

    tokenizer = get_tokenizer()
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    step = MAX_INPUT_TOKENS - OVERLAP_TOKENS
    chunks = []

    for start in range(0, len(token_ids), step):
        chunk_ids = token_ids[start:start + MAX_INPUT_TOKENS]
        chunks.append(tokenizer.decode(chunk_ids))

        if start + MAX_INPUT_TOKENS >= len(token_ids):
            break

    return chunks


def summarize_chunk(text: str) -> str:
    """Génère un résumé scientifique avec Mistral."""

    prompt = f"""
Tu es un assistant spécialisé dans l'analyse
et le résumé d'articles scientifiques.

Produis un résumé fidèle au document.

Structure attendue :

1. Sujet et objectif
Présente le problème étudié et l'objectif.

2. Méthodologie
Présente les méthodes, techniques, modèles,
données et paramètres importants.

3. Résultats
Conserve les chiffres, mesures, pourcentages
et résultats significatifs.

4. Discussion et limites
Présente les observations et les limites
explicitement mentionnées.

5. Conclusion
Présente la conclusion principale.

Règles importantes :
- Respecte strictement le contenu original.
- Ne crée aucune information.
- Ne transforme jamais une simulation
  en expérience réelle.
- Conserve les valeurs numériques exactes.
- Évite les répétitions.
- Si une information est absente, ne l'invente pas.
- Rédige en français.
- Ne rédige pas de titre.
- N'ajoute aucun objectif, conclusion ou jugement qui n'est pas écrit dans le texte.
- Si une section de la structure n'a pas d'information dans le texte, écris « Non mentionné ».
- Commence directement par « 1. Sujet et objectif », sans phrase d'introduction.
- Ne mentionne aucun résultat, performance ou évaluation qui n'est pas écrit dans le texte.
- Ne confonds pas l'auteur du texte et son destinataire : « votre » désigne le destinataire, « je » désigne l'auteur.

Texte :
{text}

Résumé scientifique :
"""

    prompt_tokens = count_tokens(prompt)

    available_tokens = (
        NUM_CTX - prompt_tokens - MAX_SUMMARY_TOKENS
    )

    if available_tokens < 0:
        raise ValueError(
            "Le prompt dépasse la fenêtre de contexte."
        )

    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.1,
            "num_ctx": NUM_CTX,
            "num_predict": MAX_SUMMARY_TOKENS
        }
    )

    content = response["message"]["content"].strip()

    # Supprimer tout titre ou introduction avant la section 1
    match = re.search(r"^1\.", content, re.MULTILINE)
    if match:
        content = content[match.start():]

    return content


def summarize_text(text: str) -> str:
    """Produit un résumé scientifique global."""

    if not isinstance(text, str):
        raise TypeError(
            "Le texte doit être une chaîne de caractères."
        )

    text = clean_text(text)

    if not text:
        return ""

    chunks = split_text(text)

    print(f"\nNombre de blocs : {len(chunks)}")

    summaries = []

    # Étape 1 : résumé de chaque bloc
    for index, chunk in enumerate(chunks, start=1):

        print(
            f"\n===== BLOC {index}/{len(chunks)} ====="
        )

        summary = summarize_chunk(chunk)

        print(summary)

        if summary:
            summaries.append(summary)

    if not summaries:
        return ""

    # Étape 2 : synthèse hiérarchique
    level = 1

    while len(summaries) > 1:

        print(
            f"\n===== SYNTHÈSE NIVEAU {level} ====="
        )

        combined_text = "\n\n".join(summaries)

        # Si les résumés tiennent dans un seul bloc,
        # on réalise la synthèse finale.
        if count_tokens(combined_text) <= MAX_INPUT_TOKENS:

            final_summary = summarize_chunk(
                combined_text
            )

            return final_summary

        # Sinon, on découpe à nouveau les résumés.
        new_chunks = split_text(combined_text)

        new_summaries = []

        for index, chunk in enumerate(
            new_chunks,
            start=1
        ):

            print(
                f"Condensation {index}/{len(new_chunks)}"
            )

            summary = summarize_chunk(chunk)

            if summary:
                new_summaries.append(summary)

        if not new_summaries:
            raise RuntimeError(
                "Impossible de produire la synthèse."
            )

        # Protection contre une absence de réduction.
        if (
            len(new_summaries) >= len(summaries)
            and len(new_chunks) >= len(summaries)
        ):
            raise RuntimeError(
                "La synthèse ne réduit pas suffisamment "
                "le nombre de blocs."
            )

        summaries = new_summaries
        level += 1

    return summaries[0]


def summarize_pdf(pdf_path: str | Path) -> str:
    """Extrait et résume un document PDF."""

    from src.preprocessing.pdf_extractor import (
        extract_text_from_pdf
    )

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF introuvable : {pdf_path}"
        )

    pages = extract_text_from_pdf(str(pdf_path))

    text = "\n\n".join(
        page["text"]
        for page in pages
        if page["text"].strip()
    )

    if not text.strip():
        raise ValueError(
            "Aucun texte n'a été extrait du PDF."
        )

    print("\n===== TEXTE EXTRAIT =====")
    print(text[:2000])

    print("\n===== TRAITEMENT =====")

    summary = summarize_text(text)

    print("\n===== RÉSUMÉ FINAL =====")

    return summary


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Résumé scientifique de PDF avec Mistral."
        )
    )

    parser.add_argument(
        "pdf",
        type=Path,
        help="Chemin du document PDF"
    )

    args = parser.parse_args()

    try:

        result = summarize_pdf(args.pdf)

        print(result)

    except Exception as error:

        print(f"Erreur : {error}")
        raise