from src.semantic_search.bm25_search import search_bm25

question = "Quel dataset est utilisé pour l'analyse syntaxique ?"

results = search_bm25(question, n_results=3)

for result in results:
    print("\nChunk ID :", result["chunk_id"])
    print("Score :", result["score"])
    print("Texte :", result["text"])