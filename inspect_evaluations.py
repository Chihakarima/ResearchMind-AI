from src.preprocessing.pdf_extractor import extract_text_from_pdf

pages = extract_text_from_pdf("data/raw/CamemBERT-bio_TALN_2023.pdf")

for i, page in enumerate(pages):
    text = page["text"]
    if "évaluation" in text.lower() or "f-mesure" in text.lower():
        print(f"\n--- Page {i + 1} ---")
        print(text[:1800])
