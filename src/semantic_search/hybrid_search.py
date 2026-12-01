from functools import lru_cache

from sentence_transformers import CrossEncoder

from src.semantic_search.bm25_search import search_bm25
from src.semantic_search.embedding import generate_query_embedding
from src.semantic_search.vector_store import search_chunks


# Modèle multilingue entraîné au réordonnancement de paires question-passage.
RERANKER_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


@lru_cache(maxsize=1)
def _get_reranker() -> CrossEncoder:
    """Charge le Transformer une seule fois, au premier appel de recherche."""
    return CrossEncoder(RERANKER_MODEL_NAME)


def search_hybrid(query: str, n_results: int = 3) -> list:
    """Combine BM25, recherche vectorielle et réordonnancement Transformer."""

    # BM25 cherche les passages qui partagent les mots de la question.
    bm25_results = search_bm25(query, n_results=n_results)

    # ChromaDB cherche les passages proches par le sens.
    query_embedding = generate_query_embedding(query)
    vector_results = search_chunks(query_embedding, n_results=n_results)

    # Rassembler les deux listes en évitant les doublons.
    combined = {}

    for rank, result in enumerate(bm25_results, start=1):
        chunk_id = str(result["chunk_id"])
        combined[chunk_id] = {
            "chunk_id": chunk_id,
            "text": result["text"],
            "metadata": result["metadata"],
            "bm25_score": result["score"],
            "bm25_rank": rank,
            "vector_rank": None,
        }

    for rank, (chunk_id, text, metadata) in enumerate(
        zip(
            vector_results["ids"][0],
            vector_results["documents"][0],
            vector_results["metadatas"][0],
        ),
        start=1,
    ):
        chunk_id = str(chunk_id)

        if chunk_id not in combined:
            combined[chunk_id] = {
                "chunk_id": chunk_id,
                "text": text,
                "metadata": metadata,
                "bm25_score": None,
                "bm25_rank": None,
                "vector_rank": rank,
            }
        else:
            combined[chunk_id]["vector_rank"] = rank

    # Fusionner les rangs : un bon rang dans une méthode
    # ou dans les deux donne un meilleur classement.
    def rank_score(result):
        score = 0

        if result["bm25_rank"] is not None:
            score += 1 / (60 + result["bm25_rank"])

        if result["vector_rank"] is not None:
            score += 1 / (60 + result["vector_rank"])

        return score

    results = sorted(combined.values(), key=rank_score, reverse=True)

    if not results:
        return []

    # On garde l'article choisi par la fusion BM25 + vecteurs, puis on
    # réordonne ses passages. Cela évite qu'un score CrossEncoder mal calibré
    # entre articles fasse basculer une question vers un PDF concurrent.
    main_source = results[0]["metadata"].get("source")
    source_results = [
        result
        for result in results
        if result["metadata"].get("source") == main_source
    ]

    # Le CrossEncoder compare directement la question à chaque passage.
    reranker = _get_reranker()
    pairs = [(query, result["text"]) for result in source_results]
    scores = reranker.predict(pairs, show_progress_bar=False)
    for result, score in zip(source_results, scores):
        result["reranker_score"] = float(score)

    source_results.sort(
        key=lambda result: result["reranker_score"],
        reverse=True,
    )

    return source_results[:n_results]
