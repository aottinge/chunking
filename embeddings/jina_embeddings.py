"""
Provider d'embeddings Jina v4 en local (Sentence Transformers).
Support texte seul et chunks hybrides (texte + image fusionnés).
"""

import time
from math import ceil
from typing import Protocol

import numpy as np
from sentence_transformers import SentenceTransformer

from chunkers.base import Chunk
from config import JINA_MODEL


class EmbeddingProvider(Protocol):
    """Contrat pour tout fournisseur d'embeddings."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


class JinaEmbeddingProvider:
    """
    Client local Jina Embeddings v4.
    - retrieval pour documents et requêtes (texte)
    - hybride : fusion moyenne des embeddings texte + image par page
    """

    def __init__(
        self,
        model: str = JINA_MODEL,
        document_task: str = "retrieval",
        query_task: str = "retrieval",
        device: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model = model
        self.document_task = document_task
        self.query_task = query_task
        self.batch_size = batch_size
        self.device = device

        self._model = SentenceTransformer(
            self.model,
            trust_remote_code=True,
            device=self.device,
        )
        self._jina_core = self._resolve_jina_core()

    def _resolve_jina_core(self):
        """Accès au modèle Jina sous-jacent (encode_text / encode_image)."""
        try:
            module = self._model._first_module()
            auto_model = module.auto_model
            if hasattr(auto_model, "encode_text") and hasattr(auto_model, "encode_image"):
                return auto_model
        except Exception:
            pass
        return None

    def _embed_texts(self, texts: list[str], task: str) -> list[list[float]]:
        all_embeddings: list[list[float]] = []
        total_batches = ceil(len(texts) / self.batch_size)

        for batch_idx, start in enumerate(
            range(0, len(texts), self.batch_size), start=1
        ):
            batch = texts[start : start + self.batch_size]
            print(
                f"      Embeddings batch {batch_idx}/{total_batches} "
                f"({len(batch)} texte(s))..."
            )

            try:
                emb = self._model.encode(
                    batch,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    task=task,
                )
            except (TypeError, ValueError):
                emb = self._model.encode(
                    batch,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )

            all_embeddings.extend(np.asarray(emb).tolist())

        return all_embeddings

    def _embed_single_multimodal(self, chunk: Chunk) -> list[float]:
        """Fusionne embedding texte + image(s) de page pour un chunk."""
        if self._jina_core is None:
            raise RuntimeError(
                "Modèle Jina multimodal indisponible. Impossible d'encoder image+texte."
            )

        self._jina_core.task = self.document_task

        text = chunk.content
        if not text.strip():
            text = "[contenu visuel]"

        text_emb = self._jina_core.encode_text(
            text,
            task=self.document_task,
            prompt_name="passage",
            return_numpy=True,
            batch_size=1,
        )
        text_vec = np.atleast_1d(np.asarray(text_emb)).astype(float).reshape(-1)

        images = chunk.images if chunk.images else ([chunk.image] if chunk.image else [])
        if images:
            img_vectors = []
            for img in images:
                img_emb = self._jina_core.encode_image(
                    img,
                    task=self.document_task,
                    return_numpy=True,
                    batch_size=1,
                )
                img_vectors.append(
                    _normalize(
                        np.atleast_1d(np.asarray(img_emb)).astype(float).reshape(-1)
                    )
                )
            img_vec = np.mean(img_vectors, axis=0)
            img_vec = _normalize(img_vec)
            fused = _normalize(text_vec + img_vec)
            return fused.tolist()

        return _normalize(text_vec).tolist()

    def _embed_single_image_only(self, chunk: Chunk) -> list[float]:
        """Embedding basé uniquement sur les images de page (moyenne normalisée)."""
        if self._jina_core is None:
            raise RuntimeError(
                "Modèle Jina multimodal indisponible. Impossible d'encoder les images."
            )

        self._jina_core.task = self.document_task

        images = chunk.images if chunk.images else ([chunk.image] if chunk.image else [])
        if not images:
            text = chunk.content.strip() or "[contenu visuel]"
            text_emb = self._jina_core.encode_text(
                text,
                task=self.document_task,
                prompt_name="passage",
                return_numpy=True,
                batch_size=1,
            )
            return _normalize(
                np.atleast_1d(np.asarray(text_emb)).astype(float).reshape(-1)
            ).tolist()

        img_vectors = []
        for img in images:
            img_emb = self._jina_core.encode_image(
                img,
                task=self.document_task,
                return_numpy=True,
                batch_size=1,
            )
            img_vectors.append(
                _normalize(
                    np.atleast_1d(np.asarray(img_emb)).astype(float).reshape(-1)
                )
            )
        img_vec = np.mean(img_vectors, axis=0)
        return _normalize(img_vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_texts(texts, self.document_task)

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        """Embeddings multimodaux (texte + images de pages) pour tous les chunkers."""
        if not chunks:
            return []

        all_embeddings: list[list[float]] = []
        total = len(chunks)

        for i, chunk in enumerate(chunks, start=1):
            n_pages = len(chunk.images) if chunk.images else (1 if chunk.image else 0)
            print(
                f"      Embedding multimodal {i}/{total} "
                f"({n_pages} image(s) de page)..."
            )
            all_embeddings.append(self._embed_single_multimodal(chunk))

        return all_embeddings

    def embed_chunks_image_only(self, chunks: list[Chunk]) -> list[list[float]]:
        """Embeddings image seule pour tous les chunks."""
        if not chunks:
            return []

        all_embeddings: list[list[float]] = []
        total = len(chunks)

        for i, chunk in enumerate(chunks, start=1):
            n_pages = len(chunk.images) if chunk.images else (1 if chunk.image else 0)
            print(
                f"      Embedding image seule {i}/{total} "
                f"({n_pages} image(s) de page)..."
            )
            all_embeddings.append(self._embed_single_image_only(chunk))

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        return self._embed_texts([text], self.query_task)[0]

    def embed_documents_timed(
        self, texts: list[str]
    ) -> tuple[list[list[float]], float]:
        start = time.perf_counter()
        embeddings = self.embed_documents(texts)
        elapsed = time.perf_counter() - start
        return embeddings, elapsed

    def embed_chunks_timed(
        self, chunks: list[Chunk]
    ) -> tuple[list[list[float]], float]:
        start = time.perf_counter()
        embeddings = self.embed_chunks(chunks)
        elapsed = time.perf_counter() - start
        return embeddings, elapsed

    def embed_chunks_image_only_timed(
        self, chunks: list[Chunk]
    ) -> tuple[list[list[float]], float]:
        start = time.perf_counter()
        embeddings = self.embed_chunks_image_only(chunks)
        elapsed = time.perf_counter() - start
        return embeddings, elapsed
