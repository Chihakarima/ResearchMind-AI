"""Mesure le classement des passages avant la génération par le LLM."""

import argparse
import csv
from pathlib import Path
import sys


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DEFAULT_DATASET = PROJECT_DIR / "data" / "rag" / "evaluation.csv"


def evaluate(
    dataset_path: Path,
    k: int = 5,
    output_path: Path | None = None,
) -> dict[str, float | int]:
    """Calcule Recall@k et MRR sur la source et la page attendues."""
    if k < 1:
        raise ValueError("k doit être supérieur ou égal à 1.")

    with dataset_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"question", "expected_source", "expected_page", "answerable"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Le CSV doit contenir les colonnes question, expected_source, "
                "expected_page et answerable. Colonnes manquantes : "
                f"{', '.join(sorted(missing))}"
            )
        examples = [
            row
            for row in reader
            if row["answerable"].strip().lower() == "oui"
        ]

    if not examples:
        raise ValueError("Aucune question répondable dans le jeu d'évaluation.")

    from src.semantic_search.hybrid_search import search_hybrid

    hits = 0
    reciprocal_rank_total = 0.0
    rows = []

    for index, example in enumerate(examples, start=1):
        expected = (
            example["expected_source"].strip(),
            str(example["expected_page"]).strip(),
        )
        results = search_hybrid(example["question"], n_results=k)
        retrieved = [
            (
                result["metadata"].get("source", ""),
                str(result["metadata"].get("page", "")),
            )
            for result in results
        ]
        rank = next(
            (
                result_rank
                for result_rank, source_page in enumerate(retrieved, start=1)
                if source_page == expected
            ),
            None,
        )
        hits += int(rank is not None)
        reciprocal_rank_total += 1 / rank if rank else 0.0
        rows.append({
            "question": example["question"],
            "expected_source": expected[0],
            "expected_page": expected[1],
            "retrieved_source_pages": " | ".join(
                f"{source} (p. {page})" for source, page in retrieved
            ),
            "rank": rank or "",
            "hit_at_k": rank is not None,
        })
        print(
            f"Question {index}/{len(examples)} : "
            f"{'trouvée au rang ' + str(rank) if rank else 'non trouvée'}"
        )

    recall_at_k = hits / len(examples)
    mrr = reciprocal_rank_total / len(examples)
    print("\n=== Évaluation de récupération ===")
    print(f"Questions : {len(examples)}")
    print(f"Recall@{k} : {recall_at_k:.4f}")
    print(f"MRR@{k} : {mrr:.4f}")

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Résultats détaillés : {output_path}")

    return {
        "questions": len(examples),
        f"recall_at_{k}": recall_at_k,
        f"mrr_at_{k}": mrr,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Évalue le classement des passages RAG avant la génération."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.dataset, args.k, args.output)
