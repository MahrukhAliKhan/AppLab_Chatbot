import json
import os
from pathlib import Path
from threading import Lock
from typing import List, Sequence, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import pipeline


class VectorStore:
    """
    Lightweight FAISS-backed vector store that persists embeddings and
    associated text snippets to disk.
    """

    def __init__(self, dim: int, index_path: Path, meta_path: Path) -> None:
        self.dim = dim
        self.index_path = index_path
        self.meta_path = meta_path
        self.lock = Lock()
        self.index = self._load_index()
        self.metadata = self._load_metadata()

    def _load_index(self) -> faiss.IndexFlatL2:
        if self.index_path.exists():
            return faiss.read_index(str(self.index_path))
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        return faiss.IndexFlatL2(self.dim)

    def _load_metadata(self) -> List[dict]:
        if self.meta_path.exists():
            with self.meta_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        self.meta_path.parent.mkdir(parents=True, exist_ok=True)
        return []

    def add_embeddings(self, embeddings: np.ndarray, chunks: Sequence[str], doc_id: str) -> int:
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Embeddings and chunks must align.")

        with self.lock:
            self.index.add(embeddings.astype(np.float32))
            self.metadata.extend(
                [{"doc_id": doc_id, "text": chunk} for chunk in chunks]
            )
            self._persist()
        return len(chunks)

    def search(self, embedding: np.ndarray, top_k: int = 3) -> List[dict]:
        if self.index.ntotal == 0:
            return []
        embedding = embedding.reshape(1, -1).astype(np.float32)
        distances, indices = self.index.search(embedding, top_k)
        results = []
        for idx in indices[0]:
            if idx == -1 or idx >= len(self.metadata):
                continue
            results.append(self.metadata[idx])
        return results

    def _persist(self) -> None:
        faiss.write_index(self.index, str(self.index_path))
        with self.meta_path.open("w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)


class RAGPipeline:
    """
    Simple RAG-style retrieval and generation pipeline.
    """

    def __init__(
        self,
        data_dir: Path,
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        gen_model: str = "google/flan-t5-small",
    ) -> None:
        self.data_dir = data_dir
        self.embedder = SentenceTransformer(embed_model)
        dim = self.embedder.get_sentence_embedding_dimension()
        self.vector_store = VectorStore(
            dim=dim,
            index_path=self.data_dir / "index.faiss",
            meta_path=self.data_dir / "chunks.json",
        )
        self.generator = pipeline(
            "text2text-generation",
            model=gen_model,
        )
        self.lock = Lock()

    def add_document(self, chunks: Sequence[str], doc_id: str) -> int:
        embeddings = self.embedder.encode(
            list(chunks), convert_to_numpy=True, normalize_embeddings=True
        )
        return self.vector_store.add_embeddings(embeddings, chunks, doc_id)

    def retrieve(self, question: str, top_k: int = 3) -> List[str]:
        query_embedding = self.embedder.encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        results = self.vector_store.search(query_embedding, top_k=top_k)
        return [item["text"] for item in results]

    def generate_answer(self, question: str, contexts: Sequence[str]) -> Tuple[str, List[str]]:
        if not contexts:
            return (
                "I could not find any documents yet. Please upload a PDF first.",
                [],
            )
        context_block = "\n\n".join(contexts)
        prompt = (
            "You are a helpful assistant. Use ONLY the provided context to answer.\n"
            f"Context:\n{context_block}\n\nQuestion: {question}\nAnswer:"
        )
        with self.lock:
            result = self.generator(prompt, max_new_tokens=128, num_return_sequences=1)
        answer = result[0]["generated_text"].strip()
        return answer, list(contexts)

    def query(self, question: str, top_k: int = 3) -> Tuple[str, List[str]]:
        contexts = self.retrieve(question, top_k=top_k)
        return self.generate_answer(question, contexts)
