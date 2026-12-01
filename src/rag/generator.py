
import os

import requests


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")


def generate_answer(question: str, context: str) -> str:

    prompt = f"""
Tu es un assistant spécialisé dans l'analyse des articles scientifiques.

Ta mission est de répondre à la question en utilisant uniquement
les informations présentes dans le contexte fourni.

Respecte les règles suivantes :

1. Réponds directement et précisément à la question.
2. N'utilise aucune connaissance extérieure au contexte.
3. Ne confonds pas un modèle simplement mentionné
   avec le modèle réellement étudié dans l'article.
4. Ne crée pas de noms, de dates ou de références bibliographiques.
5. Si le contexte ne contient pas suffisamment
   d'informations, réponds :
   "L'information n'est pas disponible dans le document."
6. Évite les informations inutiles et les répétitions.
7. Réponds en français.
8. Utilise un français naturel et remplace les mots anglais comme "paper" par leur équivalent français, par exemple "article".
9. Pour une question numérique, recopie exactement la valeur et l'unité données dans le contexte.
10. Si le contexte mentionne plusieurs modèles, corpus ou phases d'entraînement, associe chaque valeur à l'élément décrit dans la même phrase et ne les confonds pas.
11. Si plusieurs valeurs restent possibles ou si le passage ne permet pas de trancher, indique que l'information n'est pas disponible dans le document.

CONTEXTE :
{context}

QUESTION :
{question}

RÉPONSE :
"""

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.1
                }
            },
            timeout=180
        )
    except requests.exceptions.ConnectionError as error:
        raise RuntimeError(
            f"Ollama ne répond pas sur {OLLAMA_BASE_URL}. "
            "Démarre le service Ollama puis relance la commande."
        ) from error
    except requests.exceptions.Timeout as error:
        raise RuntimeError(
            "Ollama n'a pas généré de réponse dans le délai de 180 secondes."
        ) from error

    try:
        response.raise_for_status()
    except requests.exceptions.HTTPError as error:
        raise RuntimeError(
            f"Ollama a répondu HTTP {response.status_code} pour le modèle "
            f"'{OLLAMA_MODEL}'. Vérifie que ce modèle est installé avec "
            f"`ollama pull {OLLAMA_MODEL}`."
        ) from error

    return response.json()["response"].strip()
