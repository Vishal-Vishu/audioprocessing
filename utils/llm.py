import requests
from config import OLLAMA_BASE_URL, OLLAMA_MODEL_CHAT


def chat_with_ollama(prompt: str) -> str:
    """Generic chat call to Ollama (Qwen model)"""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model": OLLAMA_MODEL_CHAT,
            "prompt": prompt,
            "stream": False
        }
    )

    if response.status_code != 200:
        raise Exception(f"Ollama error: {response.text}")

    return response.json().get("response", "")


def summarize_text(text: str) -> str:
    """Generate structured insights from transcript"""
    prompt = f"""
    Analyze the following transcript and provide:

    1. Summary
    2. Key Points
    3. Action Items
    4. Overall Sentiment

    Transcript:
    {text}
    """

    return chat_with_ollama(prompt)


def answer_with_context(question: str, context_chunks: list) -> str:
    """RAG-based Q&A using retrieved chunks"""
    context = "\n\n".join(context_chunks)

    prompt = f"""
    Answer the question based ONLY on the provided context.

    Context:
    {context}

    Question:
    {question}
    """

    return chat_with_ollama(prompt)