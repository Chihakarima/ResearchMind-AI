
from src.rag.rag_pipeline import answer_question

# Jeu de questions de test
test_data = [
    {
        "question": "Qu'est-ce que BERT ?",
        "reference_answer": (
            "BERT est un modèle de langage pré-entraîné "
            "basé sur l'architecture Transformer."
        )
    },
    {
        "question": "Quelle architecture utilise le modèle étudié ?",
        "reference_answer": (
            "Le modèle utilise l'architecture BERT avec un bloc "
            "de classification composé de couches Dropout, Linear et Tanh."
        )
    },
    {
        "question": "Quels modèles sont utilisés dans cet article ?",
        "reference_answer": (
            "L'article présente FlauBERT, un modèle de langue "
            "française basé sur l'architecture BERT."
        )
    },
    {
        "question": "Quel est le coût de fabrication de ce modèle ?",
        "reference_answer": (
            "Cette information n'est pas disponible dans le document."
        )
    },
    {
        "question": "Quel dataset est utilisé dans cet article ?",
        "reference_answer": "À compléter après vérification du PDF."
    },
    {
        "question": "Quelles métriques sont utilisées pour évaluer le modèle ?",
        "reference_answer": "À compléter après vérification du PDF."
    }
]

# Exécution des tests
for i, item in enumerate(test_data, start=1):

    question = item["question"]

    result = answer_question(question, n_results=3)

    print("\n" + "=" * 60)
    print(f"TEST {i}")
    print("=" * 60)

    print("\nQUESTION :")
    print(question)

    print("\nRÉPONSE DE RÉFÉRENCE :")
    print(item["reference_answer"])

    print("\nRÉPONSE GÉNÉRÉE PAR LE RAG :")
    print(result["answer"])
    print("\nCHUNKS RETROUVÉS :")
    print(result["retrieved_chunk_ids"])

    print("\nSOURCES RETROUVÉES :")
    for source in result["sources"]:
        print(
            f"PDF : {source['source']} "
            f"| Page : {source['page']}"
        )
