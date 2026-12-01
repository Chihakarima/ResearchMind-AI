"""API REST de ResearchMind AI (FastAPI).

Expose les modules NLP du projet : RAG, résumé de PDF, classification,
extraction d'entités et extraction de relations.

Lancement depuis la racine du projet :
    uvicorn backend.api:app --host 127.0.0.1 --port 8000
Documentation interactive : http://127.0.0.1:8000/docs
"""

import os
import tempfile
import time
from pathlib import Path
from typing import Literal

import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(
    title="ResearchMind AI API",
    description=(
        "Analyse d'articles scientifiques : recherche augmentée (RAG), "
        "résumé de PDF, classification, entités et relations."
    ),
    version="1.0.0",
)


# ============================================================
# SCHÉMAS
# ============================================================

class RagRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["Quel est l'objectif principal de CamemBERT ?"])
    n_results: int = Field(3, ge=1, le=8)


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)
    language: Literal["fr", "en"] = "fr"


class EntitiesRequest(BaseModel):
    text: str = Field(..., min_length=1)
    threshold: float = Field(0.4, ge=0, le=1)


# ============================================================
# OUTILS
# ============================================================

def timed(fn, *args, **kwargs):
    """Exécute une fonction NLP et renvoie (résultat, durée en secondes)."""
    start = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:  # erreur d'un modèle ou d'Ollama
        raise HTTPException(status_code=500, detail=f"{type(error).__name__}: {error}") from error
    return result, round(time.perf_counter() - start, 2)


def ollama_available() -> bool:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        return requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.5).ok
    except requests.RequestException:
        return False


# ============================================================
# ROUTES
# ============================================================

@app.get("/health", tags=["Système"])
def health():
    """État de l'API et de ses dépendances."""
    return {
        "status": "ok",
        "ollama": ollama_available(),
        "index_chromadb": (PROJECT_ROOT / "data" / "embeddings" / "chroma_db" / "chroma.sqlite3").is_file(),
        "classifier_scibert": (PROJECT_ROOT / "models" / "scibert_arxiv10").is_dir(),
    }


@app.post("/rag/query", tags=["RAG"])
def rag_query(request: RagRequest):
    """Répond à une question à partir des articles indexés, avec les sources."""
    from src.rag.rag_pipeline import answer_question

    result, elapsed = timed(answer_question, request.question, n_results=request.n_results)
    return {**result, "elapsed_seconds": elapsed}


@app.post("/summarize/pdf", tags=["Résumé"])
async def summarize_pdf_route(file: UploadFile = File(...)):
    """Résume un article scientifique envoyé au format PDF."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Le fichier doit être un PDF.")

    from src.summarization.summarizer import summarize_pdf

    content = await file.read()
    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_path = Path(tmp_dir) / "document.pdf"
        pdf_path.write_bytes(content)
        summary, elapsed = timed(summarize_pdf, pdf_path)

    return {"filename": file.filename, "summary": summary, "elapsed_seconds": elapsed}


@app.post("/classification", tags=["Classification"])
def classification(request: TextRequest):
    """Classe un résumé d'article parmi 10 catégories ArXiv (SciBERT fine-tuné)."""
    from src.classification.classifier import classify_abstract

    result, elapsed = timed(classify_abstract, request.text, request.language)
    return {**result, "elapsed_seconds": elapsed}


@app.post("/entities", tags=["Entités"])
def entities(request: EntitiesRequest):
    """Extrait les entités scientifiques d'un texte (GLiNER)."""
    from src.ner.scientific_ner import extract_scientific_entities

    result, elapsed = timed(extract_scientific_entities, request.text, threshold=request.threshold)
    return {"entities": result, "count": len(result), "elapsed_seconds": elapsed}


@app.post("/relations", tags=["Relations"])
def relations(request: TextRequest):
    """Extrait les relations (sujet, relation, objet) d'un texte (mREBEL)."""
    from src.relation_extraction.relation_extractor import extract_relations

    result, elapsed = timed(extract_relations, request.text, request.language)
    return {"relations": result, "count": len(result), "elapsed_seconds": elapsed}
