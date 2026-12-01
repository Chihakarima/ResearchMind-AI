from src.rag.generator import generate_answer

question = "Qu'est-ce que le TALN ?"

context = """
Le traitement automatique du langage naturel (TALN)
est un domaine de l'intelligence artificielle qui permet
aux machines de comprendre et de traiter le langage humain.
"""

answer = generate_answer(question, context)

print("\nQuestion :", question)
print("\nRéponse de Qwen :")
print(answer)