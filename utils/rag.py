import faiss
import numpy as np
from utils.embeddings import get_embeddings

class AudioRAG:
    def __init__(self):
        self.texts = []
        self.index = None

    def build_index(self, chunks):
        self.texts = chunks
        embeddings = get_embeddings(chunks)
        dim = len(embeddings[0])

        self.index = faiss.IndexFlatL2(dim)
        self.index.add(np.array(embeddings))

    def query(self, question, k=3):
        query_vec = get_embeddings([question])
        distances, indices = self.index.search(query_vec, k)

        results = [self.texts[i] for i in indices[0]]
        return results