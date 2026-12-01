import chromadb


client = chromadb.PersistentClient(path="data/embeddings/chroma_db")

# Nouvelle collection pour conserver l'ancien index intact.
collection = client.get_or_create_collection(name="research_papers_v2")


def store_chunks(chunks_with_embeddings: list[dict]) -> None:
    if not chunks_with_embeddings:
        return

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for chunk in chunks_with_embeddings:
        source = str(chunk["source"])
        page = int(chunk["page"])
        original_chunk_id = str(chunk["chunk_id"])

        # L'identifiant inclut le PDF, la page et le chunk.
        unique_id = f"{source}::page_{page}::chunk_{original_chunk_id}"

        ids.append(unique_id)
        documents.append(chunk["text"])
        embeddings.append(chunk["embedding"].tolist())
        metadatas.append({
            "source": source,
            "page": page,
            "chunk_id": original_chunk_id,
        })

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"{len(ids)} passages enregistrés. Total : {collection.count()}")


def search_chunks(query_embedding, n_results: int = 3) -> dict:
    return collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=n_results,
    )