import requests
import numpy as np

from config import OLLAMA_BASE_URL, OLLAMA_MODEL_EMBED


def get_embedding(text: str):
    """Get embedding for a single text"""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={
            "model": OLLAMA_MODEL_EMBED,
            "prompt": text
        }
    )

    if response.status_code != 200:
        raise Exception(f"Ollama embedding error: {response.text}")

    return response.json().get("embedding", [])


def get_embeddings(texts: list):
    """Batch embedding (loop over texts)"""
    embeddings = []

    for text in texts:
        emb = get_embedding(text)
        embeddings.append(emb)

    return np.array(embeddings).astype("float32")