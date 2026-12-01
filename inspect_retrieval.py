from src.semantic_search.hybrid_search import search_hybrid

question = "Quelles tâches en français ont servi à évaluer FlauBERT ?"
results = search_hybrid(question, n_results=5)

for result in results:
    print(f"\n--- Page {result['metadata'].get('page')} ---")
    print(result["text"][:1000])
