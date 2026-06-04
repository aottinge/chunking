"""
Gestionnaire ChromaDB pour l'indexation et la recherche vectorielle.
Une collection distincte par stratégie de chunking.
"""

import time
import uuid

import chromadb
from chromadb.config import Settings

from chunkers.base import Chunk
from config import CHROMA_PERSIST_DIR, TOP_K


class ChromaManager:
    """Encapsule les opérations ChromaDB (création, indexation, recherche)."""

    def __init__(self, persist_directory: str | None = None) -> None:
        self.persist_directory = str(
            persist_directory or CHROMA_PERSIST_DIR
        )
        self._client = chromadb.PersistentClient(
            path=self.persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

    def get_or_create_collection(self, name: str) -> chromadb.Collection:
        """Récupère ou crée une collection (réinitialise si elle existe)."""
        try:
            self._client.delete_collection(name)
        except Exception:
            pass
        return self._client.create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(
        self,
        collection_name: str,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> float:
        """
        Indexe les chunks avec leurs embeddings.

        Returns:
            Temps d'indexation en secondes (écriture ChromaDB uniquement).
        """
        if not chunks:
            return 0.0

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Nombre de chunks ({len(chunks)}) != embeddings ({len(embeddings)})"
            )

        collection = self.get_or_create_collection(collection_name)

        ids = [str(uuid.uuid4()) for _ in chunks]
        documents = [c.content for c in chunks]
        metadatas = [c.metadata for c in chunks]

        start = time.perf_counter()
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )
        return time.perf_counter() - start

    def search(
        self,
        collection_name: str,
        query_embedding: list[float],
        top_k: int = TOP_K,
    ) -> dict:
        """
        Recherche Top-K par similarité cosinus.

        Returns:
            Dict avec distances, documents, metadatas et ids.
        """
        collection = self._client.get_collection(name=collection_name)
        return collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
