from src.preprocessing.pdf_extractor import extract_text_from_pdf
from src.classification.classifier import classify_abstract


pdf_path = "data/raw/2020.jeptalnrecital-taln.26.pdf"

pages = extract_text_from_pdf(pdf_path)

if not pages:
    raise ValueError("Aucun texte n'a été extrait du PDF.")

page_text = pages[0]["text"]

french_start = page_text.find("RÉSUMÉ")
english_start = page_text.find("ABSTRACT", french_start)
keywords_start = page_text.find("MOTS-CLÉS", english_start)

if french_start == -1 or english_start == -1 or keywords_start == -1:
    raise ValueError("Les limites des résumés n'ont pas été trouvées.")

french_abstract = page_text[
    french_start + len("RÉSUMÉ"):english_start
]
french_abstract = " ".join(french_abstract.split())

english_abstract = page_text[
    english_start + len("ABSTRACT"):keywords_start
]
english_abstract = " ".join(english_abstract.split())

french_result = classify_abstract(french_abstract, language="fr")
english_result = classify_abstract(english_abstract, language="en")

print("=== Résumé français ===")
print("Catégorie :", french_result["category_fr"])
print("Confiance :", round(french_result["confidence"], 3))
print("Traduction utilisée :", french_result["translated_text"])

print("\n=== Résumé anglais ===")
print("Catégorie :", english_result["category_fr"])
print("Confiance :", round(english_result["confidence"], 3))