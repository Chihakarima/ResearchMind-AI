from src.semantic_search.hybrid_search import search_hybrid
from src.rag.generator import generate_answer


def answer_question(question: str, n_results: int = 3) -> dict:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("La question ne doit pas être vide.")

    if n_results < 1:
        raise ValueError("n_results doit être supérieur ou égal à 1.")

    # Chercher un ensemble de passages plus large.
    candidates = search_hybrid(question, n_results=max(n_results * 5, 15))

    if not candidates:
        return {
            "question": question,
            "answer": "Je ne trouve pas de passage pertinent dans les documents.",
            "sources": [],
            "retrieved_chunk_ids": [],
        }

    # Garder les passages du PDF qui arrive en tête.
    main_source = candidates[0]["metadata"].get("source")
    results = [
        result
        for result in candidates
        if result["metadata"].get("source") == main_source
    ][:n_results]

    context_parts = []
    sources = []
    seen_sources = set()

    for result in results:
        metadata = result["metadata"]
        source = metadata.get("source", "Source inconnue")
        page = metadata.get("page", "?")

        context_parts.append(
            f"Source : {source}, page : {page}\n{result['text']}"
        )

        source_key = (source, page)
        if source_key not in seen_sources:
            sources.append({"source": source, "page": page})
            seen_sources.add(source_key)

    context = "\n\n".join(context_parts)
    answer = generate_answer(question, context)

    # En cas de refus, ne pas afficher des pages qui ne répondent pas à la question.
    normalized_answer = answer.lower().replace("’", "'")

    if "n'est pas disponible dans le document" in normalized_answer:
        return {
            "question": question,
            "answer": answer,
            "sources": [],
            "retrieved_chunk_ids": [],
        }

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_chunk_ids": [
            result["chunk_id"] for result in results
        ],
    }