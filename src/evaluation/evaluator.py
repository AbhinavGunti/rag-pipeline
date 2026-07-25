import json
import ollama

def _evaluate_metric(prompt: str, model_name: str) -> dict:
    """
    Private helper to send evaluation prompt to Ollama and parse JSON response.
    """
    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        format="json"  # Guarantees structured JSON output from Ollama
    )
    
    try:
        return json.loads(response['message']['content'])
    except json.JSONDecodeError:
        return {"score": 0, "reason": "Failed to parse evaluation output"}

def evaluate_context_relevance(query: str, context_chunks: list[str], model_name: str) -> dict:
    """
    Evaluates how relevant the retrieved context chunks are to the user query.
    """
    context_text = "\n---\n".join(context_chunks)
    prompt = f"""
    You are an impartial AI judge. Evaluate the CONTEXT RELEVANCE for the given query.

    Query: {query}
    Retrieved Context:
    {context_text}

    Task:
    Determine if the retrieved context contains relevant information needed to answer the query.
    Return JSON only in this schema:
    {{
        "score": <int from 1 to 5, where 5 is highly relevant and 1 is completely irrelevant>,
        "reason": "<short 1-sentence justification>"
    }}
    """
    return _evaluate_metric(prompt, model_name)

def evaluate_faithfulness(context_chunks: list[str], response: str, model_name: str) -> dict:
    """
    Evaluates if the response is strictly grounded in the retrieved context.
    """
    context_text = "\n---\n".join(context_chunks)
    prompt = f"""
    You are an impartial AI judge. Evaluate the FAITHFULNESS (Groundedness) of the generated response.

    Retrieved Context:
    {context_text}

    Generated Response:
    {response}

    Task:
    Check if ALL claims in the generated response are strictly supported by the retrieved context.
    Return JSON only in this schema:
    {{
        "score": <int from 1 to 5, where 5 means 100% faithful and 1 means completely hallucinated>,
        "reason": "<short 1-sentence justification>"
    }}
    """
    return _evaluate_metric(prompt, model_name)

def evaluate_answer_relevance(query: str, response: str, model_name: str) -> dict:
    """
    Evaluates if the response directly addresses the user query.
    """
    prompt = f"""
    You are an impartial AI judge. Evaluate the ANSWER RELEVANCE of the response to the user query.

    Query: {query}
    Generated Response:
    {response}

    Task:
    Determine if the response directly and helpful answers the user's query.
    Return JSON only in this schema:
    {{
        "score": <int from 1 to 5, where 5 means perfectly relevant and 1 means off-topic>,
        "reason": "<short 1-sentence justification>"
    }}
    """
    return _evaluate_metric(prompt, model_name)

def run_rag_triad_evaluation(query: str, context_chunks: list[str], response: str, model_name: str = "llama3"):
    """
    Runs full RAG Triad evaluation suite on a single interaction.
    """
    print("\n\n------ Running Local RAG Triad Evaluation ------")
    print(f"Using LLM model as the Judge: {model_name}\n")
    context_rel = evaluate_context_relevance(query, context_chunks, model_name)
    faithfulness = evaluate_faithfulness(context_chunks, response, model_name)
    answer_rel = evaluate_answer_relevance(query, response, model_name)

    results = {
        "Context Relevance": context_rel,
        "Faithfulness": faithfulness,
        "Answer Relevance": answer_rel
    }

    for metric, data in results.items():
        print(f"• {metric}: {data.get('score')}/5 — {data.get('reason')}")

   
    return results