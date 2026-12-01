
from src.preprocessing.pdf_extractor import extract_text_from_pdf

pdf_path = "data/raw/2020.jeptalnrecital-taln.26.pdf"

pages = extract_text_from_pdf(pdf_path)

print("Nombre de pages :", len(pages))

print("\nTexte de la première page :")
print(pages[0]["text"][:1000])

print("\nVérification de toutes les pages :")

for page in pages:
    print(f"Page {page['page']} : {len(page['text'])} caractères")
from src.preprocessing.text_cleaner import clean_text

# Récupérer le texte de la première page
raw_text = pages[0]["text"]

# Nettoyer le texte
cleaned_text = clean_text(raw_text)

print("\n========== TEXTE NETTOYÉ ==========")
print(cleaned_text[:1000])

print("\nNombre de caractères avant :", len(raw_text))
print("Nombre de caractères après :", len(cleaned_text))