"""ResearchMind AI — Scientific Research Assistant."""

from pathlib import Path
import tempfile
import time

import pandas as pd
import pymupdf
import streamlit as st


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="ResearchMind AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. STYLE CSS
# ============================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {
        --primary: #4F46E5;
        --primary-dark: #3730A3;
        --primary-soft: #EEF2FF;
        --navy: #0F172A;
        --navy-2: #1E293B;
        --text: #0F172A;
        --muted: #64748B;
        --border: #E2E8F0;
        --bg: #F8FAFC;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    .stApp {
        background-color: var(--bg);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        border-right: 1px solid #1E293B;
    }

    [data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: 10px 14px;
        border-radius: 10px;
        margin-bottom: 2px;
        transition: background 0.15s ease;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255, 255, 255, 0.08);
    }

    .brand {
        font-size: 24px;
        font-weight: 800;
        color: #FFFFFF !important;
        letter-spacing: -0.5px;
    }

    .brand span {
        color: #A5B4FC !important;
    }

    .sidebar-description {
        color: #94A3B8 !important;
        font-size: 12px;
        line-height: 1.6;
    }

    .sidebar-label {
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.2px;
        color: #64748B !important;
        margin: 4px 0 6px 2px;
    }

    /* ---------- Titres de page ---------- */
    .page-header {
        margin-bottom: 22px;
    }

    .page-title {
        color: var(--text);
        font-size: 26px;
        font-weight: 800;
        letter-spacing: -0.5px;
        display: inline-block;
        margin-right: 10px;
    }

    .page-tag {
        display: inline-block;
        background: var(--primary-soft);
        color: var(--primary-dark);
        border-radius: 999px;
        padding: 3px 11px;
        font-size: 12px;
        font-weight: 600;
        vertical-align: middle;
    }

    .page-desc {
        color: var(--muted);
        font-size: 14px;
        margin-top: 6px;
    }

    .block-title {
        color: var(--text);
        font-size: 17px;
        font-weight: 700;
        margin: 22px 0 10px 0;
    }

    /* ---------- Résultats ---------- */
    .timing {
        display: inline-block;
        background: var(--primary-soft);
        color: var(--primary-dark);
        border-radius: 8px;
        padding: 6px 12px;
        font-size: 13px;
        font-weight: 600;
        margin: 4px 0 6px 0;
    }

    .stButton > button {
        background: linear-gradient(90deg, #4F46E5, #6366F1);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 10px 20px;
        font-weight: 600;
        min-height: 44px;
        transition: filter 0.15s ease;
    }

    .stButton > button:hover {
        filter: brightness(0.92);
        color: white;
        border: none;
    }

    .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 600;
    }

    [data-testid="stMetric"] {
        background: white;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 14px 16px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }

    hr {
        border-color: var(--border);
    }

    .footer {
        text-align: center;
        color: #94A3B8;
        font-size: 12px;
        padding: 30px 0 6px 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. NAVIGATION
# ============================================================

PAGES = [
    "Recherche intelligente",
    "Résumé automatique",
    "Extraction des entités",
    "Classification scientifique",
    "Extraction des relations",
]

with st.sidebar:

    st.markdown(
        '<div class="brand">📚 Research<span>Mind</span> AI</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<p class="sidebar-description">'
        'Scientific Literature Intelligence Platform'
        '</p>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown('<div class="sidebar-label">NAVIGATION</div>',
                unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        PAGES,
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown('<div class="sidebar-label">À PROPOS</div>',
                unsafe_allow_html=True)

    st.markdown(
        """
        <p class="sidebar-description">
        Plateforme d'exploration et d'analyse de la littérature
        scientifique par le traitement automatique du langage (NLP).
        Les modèles s'exécutent en local.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.caption("ResearchMind AI • 2026")


# ============================================================
# 4. FONCTIONS UTILITAIRES
# ============================================================

def page_header(title, description, tag=None):
    tag_html = f'<span class="page-tag">{tag}</span>' if tag else ""
    st.markdown(
        f"""
        <div class="page-header">
            <span class="page-title">{title}</span>{tag_html}
            <div class="page-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def block_title(text):
    st.markdown(f'<div class="block-title">{text}</div>',
                unsafe_allow_html=True)


def show_error(error, title="Une erreur est survenue"):
    st.error(f"{title} : {error}")


def format_duration(seconds):
    """Affiche une durée lisible : 850 ms, 12.4 s ou 2 min 05 s."""
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(seconds, 60)
    return f"{int(minutes)} min {int(rest):02d} s"


def show_timing(seconds):
    """Affiche le temps de réponse sous forme d'étiquette."""
    st.markdown(
        f'<div class="timing">⏱️ Temps de réponse : '
        f'{format_duration(seconds)}</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 5. PAGE : RECHERCHE INTELLIGENTE / RAG
# ============================================================

if page == "Recherche intelligente":

    page_header(
        "Recherche intelligente",
        "Interrogez votre corpus scientifique et obtenez des réponses "
        "contextualisées avec leurs sources.",
        tag="RAG",
    )

    st.info(
        "Cette fonctionnalité utilise les documents déjà indexés dans "
        "ChromaDB. Ollama doit être démarré localement."
    )

    with st.container(border=True):

        question = st.text_area(
            "Votre question scientifique",
            placeholder="Ex. : Quel optimiseur est utilisé dans l'article ?",
            height=110,
            key="rag_question",
        )

        result_count = st.slider(
            "Nombre de passages de contexte",
            min_value=1,
            max_value=8,
            value=5,
        )

        run_rag = st.button(
            "Lancer la recherche",
            type="primary",
            disabled=not question.strip(),
            use_container_width=True,
        )

    if run_rag:

        from src.rag.rag_pipeline import answer_question

        with st.spinner("Recherche des passages pertinents et génération..."):
            try:
                start_time = time.perf_counter()

                result = answer_question(question, n_results=result_count)

                st.session_state["rag_result"] = {
                    "question": question,
                    "answer": result["answer"],
                    "sources": result["sources"],
                    "elapsed": time.perf_counter() - start_time,
                }

            except Exception as error:
                st.session_state.pop("rag_result", None)
                show_error(error, "La recherche a échoué")

    rag_result = st.session_state.get("rag_result")

    if rag_result:

        show_timing(rag_result["elapsed"])

        block_title("Réponse")

        with st.container(border=True):
            st.caption(f"Question : {rag_result['question']}")
            st.write(rag_result["answer"])

        block_title("Sources utilisées")

        if rag_result["sources"]:
            st.dataframe(
                rag_result["sources"],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.warning("Aucune source n'a été retenue pour cette réponse.")


# ============================================================
# 6. PAGE : RÉSUMÉ AUTOMATIQUE
# ============================================================

elif page == "Résumé automatique":

    page_header(
        "Résumé automatique",
        "Importez un article scientifique au format PDF et obtenez un "
        "résumé structuré généré par Mistral.",
        tag="Mistral",
    )

    with st.container(border=True):

        summary_pdf = st.file_uploader(
            "Importer votre article scientifique",
            type=["pdf"],
            key="summary_pdf",
        )

        run_summary = st.button(
            "Générer le résumé",
            type="primary",
            disabled=summary_pdf is None,
            use_container_width=True,
        )

    if run_summary:

        from src.summarization.summarizer import summarize_pdf

        with st.spinner(
            "Extraction du texte et génération du résumé avec Mistral..."
        ):
            try:
                start_time = time.perf_counter()

                with tempfile.TemporaryDirectory() as temporary_directory:

                    pdf_path = Path(temporary_directory) / "article.pdf"
                    pdf_path.write_bytes(summary_pdf.getvalue())

                    summary = summarize_pdf(pdf_path)

                st.session_state["summary_result"] = {
                    "name": summary_pdf.name,
                    "summary": summary,
                    "elapsed": time.perf_counter() - start_time,
                }

            except Exception as error:
                st.session_state.pop("summary_result", None)
                show_error(error, "La génération du résumé a échoué")

    summary_result = st.session_state.get("summary_result")

    if summary_result:

        if summary_result["summary"]:

            show_timing(summary_result["elapsed"])

            block_title("Résumé de l'article")

            with st.container(border=True):
                st.caption(f"Document : {summary_result['name']}")
                st.write(summary_result["summary"])

            word_count = len(summary_result["summary"].split())
            st.caption(f"{word_count} mots")

            st.download_button(
                "Télécharger le résumé (.txt)",
                data=summary_result["summary"],
                file_name="resume.txt",
                mime="text/plain",
            )

        else:
            st.warning("Aucun texte n'a pu être extrait de ce document.")


# ============================================================
# 7. PAGE : EXTRACTION DES ENTITÉS
# ============================================================

elif page == "Extraction des entités":

    page_header(
        "Extraction des entités",
        "Identifiez automatiquement les informations importantes "
        "présentes dans vos articles scientifiques.",
        tag="GLiNER",
    )

    with st.container(border=True):

        entity_pdf = st.file_uploader(
            "Importer un article PDF",
            type=["pdf"],
            key="entities_pdf",
        )

        threshold = st.slider(
            "Seuil de confiance",
            min_value=0.1,
            max_value=0.9,
            value=0.3,
            step=0.05,
            help="Plus le seuil est bas, plus il y a d'entités, "
                 "mais avec davantage d'erreurs.",
        )

        run_entities = st.button(
            "Extraire les entités",
            type="primary",
            disabled=entity_pdf is None,
            use_container_width=True,
        )

    if run_entities:

        from src.ner.scientific_ner import extract_scientific_entities

        with st.spinner("Analyse des pages du document..."):
            try:
                start_time = time.perf_counter()

                extracted = []
                total_pages = 0

                with pymupdf.open(
                    stream=entity_pdf.getvalue(),
                    filetype="pdf",
                ) as document:

                    total_pages = document.page_count

                    for page_number, pdf_page in enumerate(document, start=1):

                        entities = extract_scientific_entities(
                            pdf_page.get_text("text"),
                            threshold=threshold,
                        )

                        for entity in entities:
                            extracted.append({
                                "Entité": entity["text"],
                                "Catégorie": entity["label"],
                                "Confiance": entity["score"],
                                "Page": page_number,
                            })

                st.session_state["entities_result"] = {
                    "name": entity_pdf.name,
                    "rows": extracted,
                    "total_pages": total_pages,
                    "elapsed": time.perf_counter() - start_time,
                }

            except Exception as error:
                st.session_state.pop("entities_result", None)
                show_error(error, "L'extraction a échoué")

    entities_result = st.session_state.get("entities_result")

    if entities_result:

        show_timing(entities_result["elapsed"])

        if not entities_result["rows"]:

            st.info(
                "Aucune entité détectée dans ce document. Essayez de "
                "baisser le seuil de confiance."
            )

        else:

            df = pd.DataFrame(entities_result["rows"])

            c1, c2, c3 = st.columns(3)
            c1.metric("Entités détectées", len(df))
            c2.metric("Catégories", df["Catégorie"].nunique())
            c3.metric("Pages analysées", entities_result["total_pages"])

            block_title("Résultats")

            selected = st.multiselect(
                "Filtrer par catégorie",
                options=sorted(df["Catégorie"].unique()),
                default=sorted(df["Catégorie"].unique()),
            )

            filtered = (
                df[df["Catégorie"].isin(selected)]
                .sort_values("Confiance", ascending=False)
                .reset_index(drop=True)
            )

            tab_table, tab_chart = st.tabs(["Tableau", "Répartition"])

            with tab_table:
                st.dataframe(
                    filtered,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Confiance": st.column_config.ProgressColumn(
                            "Confiance",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                    },
                )

            with tab_chart:
                st.bar_chart(filtered["Catégorie"].value_counts())

            st.download_button(
                "Télécharger les entités (.csv)",
                data=filtered.to_csv(index=False).encode("utf-8-sig"),
                file_name="entites.csv",
                mime="text/csv",
            )


# ============================================================
# 8. PAGE : CLASSIFICATION / SciBERT
# ============================================================

elif page == "Classification scientifique":

    page_header(
        "Classification scientifique",
        "Prédisez la discipline scientifique d'un résumé.",
        tag="SciBERT",
    )

    st.info(
        "Le modèle reconnaît 10 disciplines issues d'ArXiv : informatique, "
        "mathématiques, statistiques, physique, astrophysique, etc. "
        "Les textes français sont traduits en anglais avant la classification."
    )

    with st.container(border=True):

        language = st.selectbox(
            "Langue du résumé",
            options=[("Français", "fr"), ("English", "en")],
            format_func=lambda option: option[0],
            key="classification_language",
        )

        abstract = st.text_area(
            "Résumé scientifique",
            placeholder="Collez ici le résumé de votre article...",
            height=220,
            key="classification_abstract",
        )

        run_classification = st.button(
            "Prédire la discipline",
            type="primary",
            disabled=not abstract.strip(),
            use_container_width=True,
        )

    if run_classification:

        with st.spinner("Classification avec SciBERT..."):
            try:
                from src.classification.classifier import classify_abstract

                start_time = time.perf_counter()

                result = classify_abstract(abstract, language[1])

                result["elapsed"] = time.perf_counter() - start_time
                result["language"] = language[1]

                st.session_state["classification_result"] = result

            except Exception as error:
                st.session_state.pop("classification_result", None)
                show_error(error, "La classification a échoué")

    classification_result = st.session_state.get("classification_result")

    if classification_result:

        show_timing(classification_result["elapsed"])

        col1, col2 = st.columns(2)

        col1.metric("Discipline prédite", classification_result["category_fr"])
        col2.metric(
            "Confiance du modèle",
            f'{classification_result["confidence"]:.1%}',
        )

        st.progress(min(max(classification_result["confidence"], 0.0), 1.0))

        if classification_result["confidence"] < 0.4:
            st.warning(
                "Confiance faible : ce texte est peut-être en dehors des "
                "10 disciplines connues du modèle."
            )

        top_predictions = classification_result.get("top_predictions")

        if top_predictions:

            block_title("Les 3 catégories les plus probables")

            st.dataframe(
                pd.DataFrame([
                    {
                        "Discipline": item["category_fr"],
                        "Confiance (%)": item["confidence"] * 100,
                    }
                    for item in top_predictions
                ]),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Confiance (%)": st.column_config.ProgressColumn(
                        "Confiance",
                        min_value=0.0,
                        max_value=100.0,
                        format="%.1f%%",
                    ),
                },
            )

        if classification_result["language"] == "fr":

            with st.expander("Voir le texte traduit utilisé par SciBERT"):
                st.write(classification_result["translated_text"])


# ============================================================
# 9. PAGE : EXTRACTION DES RELATIONS / mREBEL
# ============================================================

elif page == "Extraction des relations":

    page_header(
        "Extraction des relations",
        "Identifiez les relations sémantiques entre les concepts à partir "
        "de phrases ou de passages scientifiques.",
        tag="mREBEL",
    )

    st.info(
        "mREBEL extrait des triplets sous la forme : Sujet – Relation – "
        "Objet. Les relations sont proposées automatiquement et doivent "
        "être vérifiées."
    )

    with st.container(border=True):

        relation_language = st.selectbox(
            "Langue du texte",
            options=[("Français", "fr"), ("English", "en")],
            format_func=lambda option: option[0],
            key="relation_language",
        )

        relation_text = st.text_area(
            "Phrase ou passage scientifique",
            placeholder="Ex. : FlauBERT est entraîné sur un corpus français.",
            height=160,
            key="relation_text",
        )

        run_relations = st.button(
            "Extraire les relations",
            type="primary",
            disabled=not relation_text.strip(),
            use_container_width=True,
        )

    if run_relations:

        with st.spinner("Extraction des relations avec mREBEL..."):
            try:
                from src.relation_extraction.relation_extractor import (
                    extract_relations,
                )

                start_time = time.perf_counter()

                relations = extract_relations(
                    relation_text,
                    relation_language[1],
                )

                st.session_state["relations_result"] = {
                    "rows": [
                        {
                            "Sujet": item["head"],
                            "Relation": item["relation"],
                            "Objet": item["tail"],
                        }
                        for item in relations
                    ],
                    "elapsed": time.perf_counter() - start_time,
                }

            except Exception as error:
                st.session_state.pop("relations_result", None)
                show_error(error, "L'extraction a échoué")

    relations_result = st.session_state.get("relations_result")

    if relations_result:

        show_timing(relations_result["elapsed"])

        if relations_result["rows"]:

            st.metric("Relations détectées", len(relations_result["rows"]))

            block_title("Triplets extraits")

            relations_df = pd.DataFrame(relations_result["rows"])

            st.dataframe(
                relations_df,
                hide_index=True,
                use_container_width=True,
            )

            st.download_button(
                "Télécharger les relations (.csv)",
                data=relations_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="relations.csv",
                mime="text/csv",
            )

        else:
            st.info("Aucune relation n'a été détectée dans ce passage.")


# ============================================================
# 10. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <hr>
        <b>ResearchMind AI</b> · Scientific Literature Intelligence<br>
        Propulsé par le NLP, les Transformers et l'intelligence artificielle
    </div>
    """,
    unsafe_allow_html=True,
)