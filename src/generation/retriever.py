from sentence_transformers import SentenceTransformer
import chromadb

def get_query_embedding(query: str, model_name: str = "all-MiniLM-L6-v2") -> list[float]:
    """Encodes the user query into a vector."""

    print(f"\nEncoding user query: '{query}'")
    print(f"Using {model_name} embedding model ")
    embedding_model = SentenceTransformer(model_name)
    return embedding_model.encode(query).tolist()

def perform_similarity_search(query_vector: list[float], db_directory: str, top_k: int = 3) -> dict:
    """Searches the database and returns raw Chroma results."""

    print(f"\nSearching database for top {top_k} matches...")
    client = chromadb.PersistentClient(path=db_directory)
    
    # Ensure this collection name matches exactly what you used during indexing
    collection = client.get_collection(name="research_papers_collection")
    
    return collection.query(
        query_embeddings=[query_vector],
        n_results=top_k
    )