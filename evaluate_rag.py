import csv
import re
import unicodedata
from pathlib import Path

from src.rag.rag_pipeline import answer_question


EVAL_FILE = Path("data/rag/evaluation.csv")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    # Unifier les séparateurs des milliers et les variantes françaises GB/Go.
    text = re.sub(r"(?<=\d)[ ,.](?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d)\s*(?:gb|go)\b", "go", text)
    return " ".join(text.split())


with EVAL_FILE.open("r", encoding="utf-8-sig", newline="") as file:
    examples = list(csv.DictReader(file))

if not examples:
    raise ValueError(f"Aucune question trouvée dans {EVAL_FILE}")

answers_correct = 0
citations_correct = 0
answerable_count = 0
refusals_correct = 0
unanswerable_count = 0

for index, example in enumerate(examples, start=1):
    result = answer_question(example["question"], n_results=5)
    answer = result["answer"]
    sources = result["sources"]

    print(f"\n--- Question {index} ---")
    print("Question :", example["question"])
    print("Réponse :", answer)
    print("Sources :", sources)

    if example["answerable"].strip().lower() == "oui":
        answerable_count += 1

        expected_parts = [
            part.strip()
            for part in example["expected_answer"].split(";")
            if part.strip()
        ]
        normalized_answer = normalize(answer)
        answer_ok = all(
            any(
                normalize(variant) in normalized_answer
                for variant in part.split("|")
            )
            for part in expected_parts
        )
        answers_correct += int(answer_ok)

        expected_source = example["expected_source"].strip()
        expected_page = example["expected_page"].strip()
        citation_ok = any(
            item["source"] == expected_source
            and str(item["page"]) == expected_page
            for item in sources
        )
        citations_correct += int(citation_ok)

        print("Réponse correcte :", answer_ok)
        print("Source et page correctes :", citation_ok)
    else:
        unanswerable_count += 1
        normalized_answer = normalize(answer)
        refusal_ok = (
            "n'est pas disponible dans le document" in normalized_answer
            and not sources
        )
        refusals_correct += int(refusal_ok)
        print("Refus correct sans source :", refusal_ok)

print("\n=== Bilan du petit jeu d’essai ===")
print(f"Réponses correctes : {answers_correct}/{answerable_count}")
print(f"Citations correctes : {citations_correct}/{answerable_count}")
print(f"Refus corrects : {refusals_correct}/{unanswerable_count}")
