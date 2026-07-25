def create_augmented_prompt(query: str, context_chunks: list[str]) -> str:
    """
    Combines the user query and retrieved context into a single prompt.
    """
    # Join chunks with a clear separator
    context_text = "\n\n---\n\n".join(context_chunks)
    
    # Structure the prompt
    prompt = f"""You are a helpful research assistant. Use the following context to answer the question. 
    If the answer is not in the context, state that you do not know. 
    Do not use outside information and dont' mention you have retreived any context.
    
    Context:
    {context_text}
    
    Question: {query}
    """

    # prompt = f"""### 
    # System Persona
    # You are a precise research assistant. Your task is to answer the user's question using ONLY the provided source documents.

    # ### Instructions & Guardrails
    # 1. Base your answer strictly on the facts present inside the <context> tags below.
    # 2. Do NOT use outside knowledge, assumptions, or extrapolations.
    # 3. If the context does not contain enough information to answer the question, explicitly state: "I cannot answer this question based on the provided context."
    # 4. If the context partially answers the question, answer what you can and mention what information is missing.
    # 5. Reference source markers (e.g., [Source 1]) in your answer when citing facts.

    # ### Context
    # {context_text}

    # ### User Question: {query}

    # """

    print("\nPrompt augmented with retrieved context")
    return prompt