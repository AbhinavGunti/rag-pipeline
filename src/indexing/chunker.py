from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
import uuid

def _attach_metadata(chunks: list) -> list:
    """
    Private helper to assign unique UUIDs and preserve source document tracking (and any other source metadata information).
    """
    # Assign a unique ID to each chunk and map it to the source document
    for chunk in chunks:
        chunk.metadata['uuid'] = str(uuid.uuid4())
        chunk.metadata['source_doc'] = chunk.metadata.get('source', 'unknown') #Duplicate since splitter already adds source field, but adding it here as to show as an example 
    return chunks

def get_fixed_chunks(documents, chunk_size=1000, chunk_overlap=200):
    """
    Chunking strategy used: Fixed-Sized (recursive split by character) Chunking with overlap

    Args:
        documents : The list of documents (pages of the pdf files)
        chunk_size (int, optional): The size of the chunk (defaults to 1000).
        chunk_overlap (int, optional): The length of chunk overlap (defaults to 200).

    Returns:
        chunks: A list of Document objects.
    """

    print(f"\nStarting Fixed-Size Recursive chunking on {len(documents)} document(s) [ChunkSize: {chunk_size}, Overlap: {chunk_overlap}]")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    metadata_chunks = _attach_metadata(chunks)

    print(f"Fixed-size chunking produced {len(metadata_chunks)} total chunks.")

    return metadata_chunks

def get_semantic_chunks(documents: list, embedding_model_name: str = "all-MiniLM-L6-v2",breakpoint_threshold_type: str = "percentile",breakpoint_threshold_amount: int = 70) -> list:
    """
    Chunking strategy used: Meaning-aware Semantic Chunking based on embedding similarity drop-offs.

    Args:
        documents (list): The list of documents (pages of the PDF files).
        embedding_model_name (str, optional): Model name for SentenceTransformers (defaults to "all-MiniLM-L6-v2").
        breakpoint_threshold_type (str, optional): Threshold type for semantic breaks ('percentile', 'standard_deviation', 'interquartile'). Defaults to "percentile".
        breakpoint_threshold_amount (int, optional): Threshold boundary value (defaults to 70).

    Returns:
        list: A list of Document objects with assigned metadata.
    """
    print(f"\nStarting Semantic chunking on {len(documents)} document(s) [Model: {embedding_model_name}, Threshold Type: {breakpoint_threshold_type}, Amount: {breakpoint_threshold_amount}]")
    
    # Built-in LangChain wrapper for SentenceTransformer
    print(f"Loading SentenceTransformer model {embedding_model_name}")
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
    
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type=breakpoint_threshold_type,
        breakpoint_threshold_amount=breakpoint_threshold_amount
    )
    
    chunks = splitter.split_documents(documents)
    # Metadata assignment
    metadata_chunks = _attach_metadata(chunks)
    print(f"Semantic chunking produced {len(metadata_chunks)} total chunks.")
    
    return metadata_chunks