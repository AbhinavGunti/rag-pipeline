import chromadb


def store_embeddings_in_chromadb(vector_data: dict, db_directory: str, collection_name: str, description: str):
    """
    Connects to the local Chroma instance and inserts the pre-computed vectors.
    """
    chunk_count = len(vector_data.get("chunk_contents", []))
    print(f"\nPreparing to store {chunk_count} chunks in ChromaDB collection: {collection_name}")

    client = chromadb.PersistentClient(path=db_directory)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"description": description}
        )
    
    collection.add(
        documents=vector_data["chunk_contents"],
        embeddings=vector_data["embeddings"],
        metadatas=vector_data["metadatas"],
        ids=vector_data["uuids"]
    )

    print(f"Successfully saved {chunk_count} chunks to ChromaDB at {db_directory} [Collection: {collection_name}]")