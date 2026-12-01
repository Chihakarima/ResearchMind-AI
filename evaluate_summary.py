"""Évalue les résumés générés par Mistral avec ROUGE."""

import argparse
import csv
import re
import sys
from pathlib import Path

from rouge_score import rouge_scorer


# =====================================================
# 1. CONFIGURATION DU PROJET
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.summarization.summarizer import summarize_text


REQUIRED_COLUMNS = {"text", "reference_summary"}
METRICS = ("rouge1", "rouge2", "rougeL")


class FrenchTokenizer:
    """Garde les mots accentués entiers."""

    def tokenize(self, text):
        return re.findall(r"\w+", text.lower())


# =====================================================
# 2. FONCTION D'ÉVALUATION
# =====================================================

def evaluate(
    dataset_path: Path,
    output_path: Path | None = None
) -> dict[str, float]:

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {dataset_path}"
        )

    # Lecture du dataset
    with dataset_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        fieldnames = set(reader.fieldnames or [])

        missing = REQUIRED_COLUMNS - fieldnames

        if missing:
            raise ValueError(
                "Colonnes manquantes : "
                + ", ".join(sorted(missing))
            )

        examples = list(reader)

    if not examples:
        raise ValueError("Le dataset est vide.")

    print("\n====================================")
    print(" ÉVALUATION DES RÉSUMÉS AVEC MISTRAL")
    print("====================================")

    print(f"Nombre de documents : {len(examples)}")

    # Initialisation de ROUGE
    scorer = rouge_scorer.RougeScorer(
        METRICS,
        tokenizer=FrenchTokenizer()
    )

    totals = {
        metric: 0.0
        for metric in METRICS
    }

    rows = []

    # =================================================
    # 3. GÉNÉRATION DES RÉSUMÉS
    # =================================================

    for index, example in enumerate(examples, start=1):

        source_text = (
            example.get("text") or ""
        ).strip()

        reference = (
            example.get("reference_summary") or ""
        ).strip()

        if not source_text or not reference:
            raise ValueError(
                f"Document {index} : texte ou référence vide."
            )

        print(
            f"\n===== DOCUMENT {index}/{len(examples)} ====="
        )

        # Génération du résumé avec Mistral
        prediction = summarize_text(source_text)

        if not prediction:
            raise ValueError(
                f"Résumé vide pour le document {index}."
            )

        print("\nRésumé généré :")
        print(prediction)

        # Comparaison avec le résumé humain
        scores = scorer.score(
            reference,
            prediction
        )

        row = {
            **example,
            "generated_summary": prediction
        }

        # Calcul des scores F1
        print("\nScores ROUGE :")

        for metric in METRICS:

            score = float(
                scores[metric].fmeasure
            )

            totals[metric] += score

            row[f"{metric}_f1"] = f"{score:.4f}"

            print(
                f"{metric.upper()} F1 : {score:.4f}"
            )

        rows.append(row)

    # =================================================
    # 4. CALCUL DES SCORES MOYENS
    # =================================================

    averages = {
        metric: total / len(examples)
        for metric, total in totals.items()
    }

    print("\n====================================")
    print(" SCORES ROUGE MOYENS")
    print("====================================")

    for metric, score in averages.items():

        print(
            f"{metric.upper()} : {score:.4f}"
        )

    # =================================================
    # 5. SAUVEGARDE CSV
    # =================================================

    if output_path:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        columns = list(examples[0].keys()) + [
            "generated_summary",
            *(f"{metric}_f1" for metric in METRICS)
        ]

        with output_path.open(
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=columns
            )

            writer.writeheader()
            writer.writerows(rows)

        print("\nFichier sauvegardé :")
        print(output_path)

    return averages


# =====================================================
# 6. PROGRAMME PRINCIPAL
# =====================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Évaluation des résumés Mistral "
            "avec ROUGE-1, ROUGE-2 et ROUGE-L."
        )
    )

    parser.add_argument(
        "dataset",
        type=Path,
        help="CSV contenant text et reference_summary"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Chemin du CSV de résultats"
    )

    args = parser.parse_args()

    try:

        results = evaluate(
            args.dataset,
            args.output
        )

    except Exception as error:

        print(f"\nERREUR : {error}")

        raise