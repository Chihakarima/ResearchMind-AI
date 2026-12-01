# ResearchMind AI

Prototype de recherche et d’analyse NLP pour des articles scientifiques en PDF. Le dépôt regroupe un pipeline RAG et des modules d’extraction d’information, de classification, de reconnaissance d’entités et de traduction.

## Fonctionnalités présentes dans le code

- Extraction de texte et de pages PDF avec PyMuPDF.
- Découpage des documents en passages avec chevauchement.
- Recherche hybride BM25 et recherche vectorielle ChromaDB, avec embeddings `paraphrase-multilingual-MiniLM-L12-v2`.
- Réordonnancement des passages par un Cross-Encoder multilingue (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`). Le modèle est chargé à la première recherche et comparera directement chaque question aux passages candidats.
- Génération de réponses en français par Ollama (`qwen2.5:3b`), avec les sources et pages retournées par le RAG.
- Résumé structuré en français (sujet, méthodologie, résultats, limites, conclusion) généré par Mistral 7B via Ollama, avec découpage hiérarchique pour traiter les PDF longs.
- Modules NLP complémentaires présents dans `src/` : classification basée sur un modèle Transformers local, extraction d’entités avec GLiNER et spaCy, extraction de relations avec mREBEL, et traduction français-anglais.
- Interface Streamlit locale pour interroger le corpus indexé, résumer un PDF, extraire des entités, classer un résumé et extraire des relations.

## Architecture

```mermaid
flowchart LR
    PDF[Articles PDF] --> EXTRACT[PyMuPDF et découpage]
    EXTRACT --> INDEX[Embeddings multilingues<br/>ChromaDB]
    QUESTION[Question] --> RETRIEVE[BM25 + recherche vectorielle]
    INDEX --> RETRIEVE
    RETRIEVE --> RERANK[Cross-Encoder Transformer]
    RERANK --> LLM[Ollama : génération RAG]
    LLM --> ANSWER[Réponse avec sources et pages]
    PDF --> NLP[Mistral · SciBERT · GLiNER · mREBEL]
    NLP --> UI[Streamlit et FastAPI]
    ANSWER --> UI
```

## Installation

Le projet utilise Python 3.11. Dans PowerShell, depuis la racine du dépôt :

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download fr_core_news_sm
```

Installe Ollama séparément, puis récupère le modèle de génération :

```powershell
ollama pull qwen2.5:3b
```

Ollama doit fonctionner localement sur `http://localhost:11434`. Cette URL et le modèle sont configurables :

```powershell
$env:OLLAMA_BASE_URL = "http://localhost:11434"
$env:OLLAMA_MODEL = "qwen2.5:3b"
```

Au premier usage, les modèles Hugging Face du réordonnanceur, du résumé, de GLiNER, de mREBEL et de la traduction téléchargent leurs poids s'ils ne sont pas déjà en cache. La classification SciBERT utilise le modèle local présent dans `models/scibert_arxiv10`.


### Modèles et données non inclus dans le dépôt

Pour garder le dépôt léger, certains fichiers ne sont pas versionnés :

- **Modèles SciBERT fine-tunés** (`models/`, environ 420 Mo chacun) : les régénérer avec `python -m src.classification.train_scibert` (classification ArXiv) et `python train_relation_classifier.py` (relations).
- **Jeu de données SciER** : `git clone https://github.com/edzq/SciER.git data/relation_extraction/SciER`
- **Index ChromaDB** (`data/embeddings/`) : le reconstruire avec `python index_all_pdfs.py`.

## Indexer les PDF

Place les PDF à indexer dans `data/raw/`, puis lance :

```powershell
python index_all_pdfs.py
```

Les passages et embeddings sont enregistrés dans ChromaDB sous `data/embeddings/chroma_db`.

## Lancer l'interface

Depuis la racine du projet :

```powershell
streamlit run frontend/app.py
```

## Lancer l'API

Depuis la racine du projet :

```powershell
uvicorn backend.api:app --host 127.0.0.1 --port 8000 --reload
```

La documentation interactive est disponible sur `http://127.0.0.1:8000/docs`. L'API expose `GET /health`, `POST /rag/query`, `POST /summarize/pdf`, `POST /classification`, `POST /entities` et `POST /relations`. Les modèles lourds ne sont chargés que lorsqu'une route NLP correspondante est utilisée.

## Résumer un article

Le module envoie le texte du PDF à **Mistral 7B** (`mistral:latest`) via Ollama et produit un résumé structuré en cinq parties : sujet et objectif, méthodologie, résultats, discussion et limites, conclusion. Les documents trop longs sont découpés en blocs (comptage de tokens avec le tokenizer Mistral), résumés séparément, puis les résumés intermédiaires sont condensés. Il faut donc récupérer le modèle au préalable : `ollama pull mistral`.

```powershell
python -m src.summarization.summarizer "data/raw/Jargon_TALN_2024.pdf"
```

Pour mesurer les résumés, copie `data/summarization/evaluation_template.csv` vers `data/summarization/evaluation.csv` et ajoute des exemples dans les deux colonnes : `text` (texte de l'article) et `reference_summary` (résumé humain de référence). Puis lance l'évaluation ROUGE :

```powershell
python evaluation\evaluate_summarization.py data\summarization\evaluation.csv --output outputs\summarization\results.csv
```

Le script rapporte ROUGE-1, ROUGE-2 et ROUGE-L en F1 et sauvegarde les résumés générés avec leurs scores. Utilise des références rédigées pour tes articles scientifiques ; le score d'un corpus d'actualité ne prouverait pas la qualité sur le domaine scientifique.

## Évaluer le RAG

Avec Ollama lancé et le corpus indexé :

```powershell
python evaluate_rag.py
```

Le jeu d’évaluation est `data/rag/evaluation.csv`. Il mesure la correspondance des réponses attendues, la présence de la source et de la page attendues, ainsi que le refus des questions non couvertes.

Pour isoler la qualité de la recherche avant que le LLM rédige une réponse, mesure aussi le rang du bon passage. L'évaluateur calcule Recall@k et MRR@k sur le couple source/page attendu :

```powershell
python evaluation\evaluate_retrieval.py --k 5 --output outputs\retrieval\results.csv
```

`Recall@5` indique la part des questions dont la page attendue est parmi les cinq premiers passages. `MRR@5` tient aussi compte de sa position dans le classement.

## Évaluer la classification

Le modèle SciBERT est évalué sur le découpage stratifié de 20 % utilisé par l'entraînement (`random_state=42`). L'évaluateur affiche l'accuracy, le macro-F1 et le weighted-F1, puis peut enregistrer les prédictions :

```powershell
python evaluation\evaluate_classification.py --output outputs\classification\predictions.csv
```

## Évaluer le NER scientifique

Copie `data/ner/evaluation_template.csv` vers `data/ner/evaluation.csv`. Pour chaque texte, annote les entités de référence en JSON avec leur `text`, leur `label` GLiNER et leurs offsets caractère `start`/`end`. L'évaluateur vérifie les offsets et calcule les scores micro avec correspondance exacte du span et du label :

```powershell
python evaluation\evaluate_ner.py --output outputs\ner\predictions.csv
```

## Formulation CV

**ResearchMind AI — NLP scientifique et RAG** — Développement d’un outil Python avec interfaces Streamlit et FastAPI pour interroger et analyser des articles scientifiques. Pipeline RAG combinant recherche BM25, embeddings multilingues, ChromaDB et réordonnancement Cross-Encoder Transformer ; génération locale avec Ollama et références aux pages sources. Module de résumé structuré (Mistral via Ollama) avec évaluateur ROUGE, classification SciBERT, extraction d’entités GLiNER et de relations mREBEL.

Les interfaces fonctionnent localement ; le déploiement reste à construire. Évalue les performances des modules NLP avant de revendiquer une qualité mesurée.
