# Local End-to-End RAG Pipeline from Scratch

A lightweight, modular, and **100% local Retrieval-Augmented Generation (RAG)** pipeline built in Python. This project demonstrates how to ground local LLMs with custom PDF documents using vector embeddings, persistent storage, and automated quality evaluation-with zero API costs and full data privacy.

---

## 📌 RAG Theory in a Nutshell

Large Language Models (LLMs) can hallucinate or lack domain-specific knowledge. **RAG (Retrieval-Augmented Generation)** fixes this by bridging parametric memory (what the LLM learned during training) with external knowledge.

1. **Indexing:** Documents are broken into small text chunks, converted into vector embeddings, and saved in a vector database.
2. **Retrieval:** When a user asks a question, the query is converted into a vector to search for the most semantically similar chunks.
3. **Augmentation & Generation:** The retrieved chunks are injected into the prompt as context, instructing the LLM to answer strictly using that context.
4. **Evaluation:** An "LLM-as-a-Judge" evaluates the quality of retrieval and generation using the **RAG Triad** framework (*Context Relevance*, *Faithfulness*, and *Answer Relevance*).

---

## 🛠️ Tech Stack

* **Language & Package Manager:** Python 3.10+ managed via `uv`
* **Local Inference Engine:** [Ollama](https://ollama.com/) (`smollm2` for generation, `llama3` as judge)
* **Vector Store:** ChromaDB (Persistent local storage)
* **Embedding Model:** `SentenceTransformers` (`all-MiniLM-L6-v2`)
* **Orchestration:** LangChain (Community & Experimental)

---

## 📂 Directory Structure

```text
retrieval-augmented-generation/
├── data/
│   ├── chroma_db/       # Persistent local vector database
│   └── source_docs/     # PDFs are stored here
├── src/
│   ├── indexing/        # Phase 1: Ingestion & Vector Storage
│   │   ├── loader.py    # PDF document loading
│   │   ├── chunker.py   # Fixed-size, Semantic chunking
│   │   ├── embedder.py  # Local SentenceTransformer embeddings
│   │   └── vector_db.py # Local ChromaDB storage engine
│   ├── generation/      # Phase 2: Retrieval & Response Streaming
│   │   ├── retriever.py # Query vector search
│   │   ├── augment.py   # Guardrailed prompt engineering
│   │   └── generator.py # Token streaming via Ollama
│   └── evaluation/      # Evaluation 
│       └── evaluator.py # RAG Triad scoring via LLM-as-a-Judge
├── rag.py               # Main orchestration script
├── requirements.txt     # Dependency list
└── README.md 
```

---

## 🚀 Commands to Run

### 1. Install & Pull Ollama Models
Download and install [Ollama](https://ollama.com/), then run the following in your terminal to pull the generation and judge models:

```bash
# Pull the generation LLM
ollama pull smollm2

# Pull the LLM-as-a-Judge evaluator model
ollama pull llama3

# Verify installed models
ollama list
```

### 2. Setup Project & Environment

```bash
# Initialize virtual environment  
uv init

# Set up virtual environment
uv venv

#Activate virtual environment
.venv\Scripts\activate

# install dependencies
uv add -r requirements.txt
```

### 3. Run the Pipeline
```bash
uv run python -m src.rag
```

