import re

def clean_text(text: str) -> str:
    """
    Nettoie le texte extrait d'un PDF.
    """
    text = re.sub(r"\s+", " ", text)
    text = text.strip()
    return text
