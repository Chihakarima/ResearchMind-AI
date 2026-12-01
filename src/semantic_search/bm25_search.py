
import re
from rank_bm25 import BM25Okapi
from src.semantic_search.vector_store import collection


def tokenize(text: str) -> list:
    """Découper un texte en mots."""
    return re.findall(r"\w+", text.lower())


def search_bm25(query: str, n_results: int = 3) -> list:
    """Rechercher les chunks pertinents avec BM25."""

    # 1. Récupérer les chunks depuis ChromaDB
    data = collection.get(
        include=["documents", "metadatas"]
    )

    documents = data["documents"]
    ids = data["ids"]
    metadatas = data["metadatas"]

    if not documents:
        return []

    # 2. Transformer les documents en listes de mots
    tokenized_documents = [
        tokenize(document) for document in documents
    ]

    # 3. Construire le moteur BM25
    bm25 = BM25Okapi(tokenized_documents)

    # 4. Transformer la question en mots
    tokenized_query = tokenize(query)

    # 5. Calculer les scores de pertinence
    scores = bm25.get_scores(tokenized_query)

    # 6. Trier les résultats par score décroissant
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    # 7. Retourner les meilleurs chunks
    results = []

    for index in ranked_indices[:n_results]:
        results.append({
            "chunk_id": ids[index],
            "text": documents[index],
            "metadata": metadatas[index],
            "score": float(scores[index])
        })

    return results
