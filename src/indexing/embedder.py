from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document


def generate_embeddings(chunks: list[Document], model_name: str = "all-MiniLM-L6-v2") -> dict:
    """
    Takes a list of chunks and computes vector embeddings.
    Returns a dictionary containing all necessary components for database insertion.
    """

    print(f"\nStarting embedding generation for {len(chunks)} chunk(s) using embedding model: {model_name}")

    chunk_contents = [doc.page_content for doc in chunks]
    metadatas = [doc.metadata for doc in chunks]
    uuids = [doc.metadata['uuid'] for doc in chunks]

    embedding_model = SentenceTransformer(model_name)
    raw_embeddings = embedding_model.encode(chunk_contents, show_progress_bar=True).tolist()

    vector_dim = len(raw_embeddings[0]) if raw_embeddings else 0

    print(f"Successfully generated {len(raw_embeddings)} embeddings (Vector Dimension: {vector_dim}).")

    return {
        "chunk_contents": chunk_contents,
        "embeddings": raw_embeddings,
        "metadatas": metadatas,
        "uuids": uuids
    }
