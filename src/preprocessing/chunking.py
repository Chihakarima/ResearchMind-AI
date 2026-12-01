from src.preprocessing.text_cleaner import clean_text


def split_text_into_chunks(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("chunk_size doit être positif")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap doit être inférieur à chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def create_chunks(
    pages: list[dict],
    source: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> list[dict]:

    all_chunks = []
    chunk_id = 1

    for page in pages:
        cleaned_text = clean_text(page["text"])

        page_chunks = split_text_into_chunks(
            cleaned_text,
            chunk_size,
            overlap
        )

        for chunk_text in page_chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "source": source,
                "page": page["page"],
                "text": chunk_text
            })

            chunk_id += 1

    return all_chunks
