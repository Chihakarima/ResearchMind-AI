from src.semantic_search.bm25_search import search_bm25
from src.semantic_search.embedding import generate_query_embedding
from src.semantic_search.vector_store import search_chunks, collection
from src.semantic_search.hybrid_search import search_hybrid


question = "accuracy F1-score précision rappel"
n_results = 3


print("\n=== BM25 ===")
for result in search_bm25(question, n_results):
    print("\nChunk ID :", result["chunk_id"])
    print("Texte :", result["text"][:300])


print("\n=== EMBEDDINGS ===")
query_embedding = generate_query_embedding(question)
vector_results = search_chunks(query_embedding, n_results)

for chunk_id, text in zip(
    vector_results["ids"][0],
    vector_results["documents"][0],
):
    print("\nChunk ID :", chunk_id)
    print("Texte :", text[:300])


print("\n=== RECHERCHE HYBRIDE ===")
for result in search_hybrid(question, n_results):
    print("\nChunk ID :", result["chunk_id"])
    print("Texte :", result["text"][:300])


data = collection.get(
    ids=["45"],
    include=["documents", "metadatas"],
)

print("\n=== TEXTE COMPLET DU CHUNK 45 ===")
print(data["documents"][0])
print("\nMétadonnées :", data["metadatas"][0])