# retriever.py
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from utils import clean_text

class ParagraphRetriever:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        print(f"🔍 Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.paragraphs = []
        self.embeddings = []
        self.sources = []

    def index_documents(self, docs):
        """
        Index multiple documents: extract paragraphs, clean them, embed them, and store sources.
        docs: list of dicts with {"filename": str, "content": str}
        """
        self.paragraphs = []
        self.embeddings = []
        self.sources = []

        for doc in docs:
            filename = doc["filename"]
            text = clean_text(doc["content"])
            paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

            for p in paragraphs:
                self.paragraphs.append(p)
                self.sources.append(filename)

        if not self.paragraphs:
            print("⚠ No paragraphs extracted from the uploaded files.")
            return

        print(f"📄 Indexed {len(self.paragraphs)} paragraphs from {len(docs)} files.")

        # Create embeddings for all paragraphs
        self.embeddings = self.model.encode(self.paragraphs, convert_to_tensor=True, normalize_embeddings=True)

    def retrieve(self, query, top_k=3):
        """
        Retrieve top_k most relevant paragraphs for the query.
        """
        if not self.embeddings or not self.paragraphs:
            return []

        query_emb = self.model.encode([query], convert_to_tensor=True, normalize_embeddings=True)
        similarities = (query_emb @ self.embeddings.T).cpu().numpy()[0]  # cosine similarity

        ranked_indices = np.argsort(similarities)[::-1]  # sort descending
        results = []

        for idx in ranked_indices[:top_k]:
            score = float(similarities[idx])
            results.append({
                "content": self.paragraphs[idx],
                "filename": self.sources[idx],
                "score": round(score * 100, 2)  # percentage for display
            })

        return results
