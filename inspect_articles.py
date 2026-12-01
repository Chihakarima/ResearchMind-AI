from pathlib import Path
from src.preprocessing.pdf_extractor import extract_text_from_pdf

for pdf_path in sorted(Path("data/raw").glob("*.pdf")):
    pages = extract_text_from_pdf(str(pdf_path))
    print(f"\n===== {pdf_path.name} | {len(pages)} pages =====")
    if pages:
        print(pages[0]["text"][:3500])
