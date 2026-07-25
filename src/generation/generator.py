import ollama

def generate_response_stream(prompt: str, model_name: str = "llama3"):
    """
    Sends the augmented prompt to the LLM and yields chunks of the response.
    """
    print(f"Using LLM model: {model_name}")

    stream = ollama.chat(
        model=model_name, 
        messages=[{'role': 'user', 'content': prompt}],
        stream=True  # Enable streaming
    )

    print("------LLM's Response----- \n", end="", flush=True)
    for chunk in stream:
        yield chunk['message']['content']