import chromadb
from src.indexing.loader import load_all_pdfs
from src.indexing.chunker import get_fixed_chunks, get_semantic_chunks
from src.indexing.embedder import generate_embeddings
from src.indexing.vector_db import store_embeddings_in_chromadb
from src.generation.retriever import get_query_embedding, perform_similarity_search
from src.generation.augment import create_augmented_prompt
from src.generation.generator import generate_response_stream
from src.evaluation.evaluator import run_rag_triad_evaluation


# Configuration
DB_DIRECTORY = "data/chroma_db"
DOCS_DIRECTORY = "data/source_docs"
COLLECTION_NAME = "research_papers_collection"
COLLECTION_DESCRIPTION = "AI/ML Research Papers Dataset for RAG Pipeline"

def indexing_phase():
    """Phase 1: Ingestion Pipeline (Runs only if DB is empty)"""
    client = chromadb.PersistentClient(path=DB_DIRECTORY)
    
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        if collection.count() > 0:
            print(f"--- Pipeline Status: Database already initialized with {collection.count()} chunks. ---")
            return
    except:
        print("--- Pipeline Status: No existing database found. Starting Ingestion... ---")
    
    # The Ingestion Journey
    docs = load_all_pdfs(DOCS_DIRECTORY)
    chunks = get_semantic_chunks(docs)    #get_fixed_chunks, get_semantic_chunks
    vector_data = generate_embeddings(chunks)
    store_embeddings_in_chromadb(vector_data, DB_DIRECTORY, COLLECTION_NAME, COLLECTION_DESCRIPTION)

def run_rag_journey(query: str):
    """Phase 2: RAG Journey (Retrieval -> Augmentation -> Generation)"""
    print(f"\n---RAG Journey Started for query: '{query}' ---\n")
    
    # 1. Retrieve
    query_vec = get_query_embedding(query)
    results = perform_similarity_search(query_vec, DB_DIRECTORY)
    context_chunks = results['documents'][0] 
    print(f"Retrieved top {len(context_chunks)} chunks.")

    # 2. Augment
    prompt = create_augmented_prompt(query, context_chunks)

    # 3. Generate
    full_response = ""
    for chunk in generate_response_stream(prompt = prompt, model_name = "smollm2"):
        print(chunk, end="", flush=True)
        full_response += chunk  # Accumulate tokens for the evaluator

    # 3. Evaluation
    run_rag_triad_evaluation(query=query, context_chunks=context_chunks, response=full_response, model_name="llama3")
    

if __name__ == "__main__":
    print(f"-------Starting Phase 1 (Ingestion) -------\n")
    indexing_phase()
    print(f"-------Phase 1 (Ingestion) Completed-------\n")

    print(f"-------Starting Phase 2 (Generation) -------")
    # Run the user interaction
    user_query = input("\nPlease enter your query: ")
    run_rag_journey(user_query)
    print(f"\n-------Phase 2 (Generation) Completed-------\n")