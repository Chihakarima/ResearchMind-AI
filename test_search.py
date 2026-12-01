from src.semantic_search.embedding import generate_query_embedding
from src.semantic_search.vector_store import search_chunks

query = "Quels modèles sont utilisés dans cet article ?"

query_embedding = generate_query_embedding(query)

results = search_chunks(query_embedding, n_results=3)

print("\nQuestion :", query)
print("\nRésultats de la recherche :")

for i in range(len(results["documents"][0])):
    print("\n-----------------------------")
    print("Résultat :", i + 1)
    print("Texte :", results["documents"][0][i])
    print("Métadonnées :", results["metadatas"][0][i])
    print("Distance :", results["distances"][0][i])