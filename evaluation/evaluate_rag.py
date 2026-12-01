"""Évalue les réponses du pipeline RAG : réponse, source et refus."""

import argparse
import csv
import re
import sys
import unicodedata
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

DEFAULT_DATASET = PROJECT_DIR / "data" / "rag" / "evaluation.csv"
REQUIRED_COLUMNS = {
    "question", "answerable", "expected_answer",
    "expected_source", "expected_page",
}
REFUSAL = "n'est pas disponible dans le document"


def normalize(text: str) -> str:
    """Uniformise la casse, les accents, les nombres et les unités."""
    text = unicodedata.normalize("NFKD", str(text).lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.replace("’", "'")
    # Séparateurs de milliers : "10 000" et "10,000" deviennent "10000".
    text = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", text)
    text = re.sub(r"\b([1-9]\d{0,2}),(?=\d{3}(?!\d))", r"\1", text)
    # Virgule décimale : "0,95" devient "0.95".
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    # Unités : "16GB", "16 Go" et "16Go" deviennent "16 go".
    text = re.sub(r"(\d)\s*(?:gb|go)\b", r"\1 go", text)
    return re.sub(r"\s+", " ", text).strip()


def contains(answer: str, variant: str) -> bool:
    """Cherche une valeur entière (12 ne correspond ni à 120 ni à 12.5)."""
    pattern = rf"(?<![\w.]){re.escape(variant)}(?!\w|\.\d)"
    return re.search(pattern, answer) is not None


def answer_is_correct(answer: str, expected: str) -> bool:
    """';' sépare les éléments obligatoires, '|' les variantes acceptées."""
    answer = normalize(answer)
    parts = [part for part in expected.split(";") if part.strip()]
    return bool(parts) and all(
        any(
            contains(answer, normalize(variant))
            for variant in part.split("|")
            if variant.strip()
        )
        for part in parts
    )


def ratio(count: int, total: int) -> str:
    return f"{count}/{total} ({count / total:.1%})" if total else "aucune question"


def evaluate(
    dataset_path: Path,
    n_results: int = 5,
    output_path: Path | None = None,
) -> dict:
    with dataset_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Colonnes manquantes : " + ", ".join(sorted(missing)))
        examples = list(reader)

    if not examples:
        raise ValueError("Le jeu d'évaluation est vide.")

    for index, example in enumerate(examples, start=1):
        if (example["answerable"].strip().lower() == "oui"
                and not example["expected_answer"].strip()):
            raise ValueError(f"Question {index} : réponse attendue vide.")

    from src.rag.rag_pipeline import answer_question

    answerable_total = correct_answers = correct_sources = 0
    refusal_total = correct_refusals = 0
    rows = []

    for index, example in enumerate(examples, start=1):
        question = example["question"].strip()
        answerable = example["answerable"].strip().lower() == "oui"
        result = answer_question(question, n_results=n_results)
        answer = result["answer"]
        sources = result["sources"]
        answer_ok = source_ok = refusal_ok = ""

        if answerable:
            answerable_total += 1
            answer_ok = answer_is_correct(answer, example["expected_answer"])
            expected = (
                example["expected_source"].strip(),
                example["expected_page"].strip(),
            )
            source_ok = any(
                (str(s["source"]), str(s["page"])) == expected for s in sources
            )
            correct_answers += answer_ok
            correct_sources += source_ok
            status = f"réponse={answer_ok}, source={source_ok}"
        else:
            refusal_total += 1
            refusal_ok = REFUSAL in answer.lower().replace("’", "'") and not sources
            correct_refusals += refusal_ok
            status = f"refus correct={refusal_ok}"

        print(f"\nQuestion {index}/{len(examples)} : {question}")
        print(f"Réponse : {answer}")
        print(status)

        rows.append({
            "question": question,
            "answer": answer,
            "sources": " | ".join(f"{s['source']} (p. {s['page']})" for s in sources),
            "answer_correct": answer_ok,
            "source_correct": source_ok,
            "refusal_correct": refusal_ok,
        })

    print("\n=== Évaluation RAG ===")
    print(f"Réponses correctes : {ratio(correct_answers, answerable_total)}")
    print(f"Source et page correctes : {ratio(correct_sources, answerable_total)}")
    print(f"Refus corrects : {ratio(correct_refusals, refusal_total)}")

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Résultats détaillés : {output_path}")

    return {
        "answerable": answerable_total,
        "correct_answers": correct_answers,
        "correct_sources": correct_sources,
        "unanswerable": refusal_total,
        "correct_refusals": correct_refusals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évalue les réponses du RAG.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--n-results", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evaluate(args.dataset, args.n_results, args.output)