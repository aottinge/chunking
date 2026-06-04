"""
Évaluation du retrieval : embeddings des questions, recherche Top-K, agrégation des métriques.
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from config import TOP_K
from embeddings.jina_embeddings import JinaEmbeddingProvider
from vectorstore.chroma_manager import ChromaManager


@dataclass
class QueryResult:
    """Résultat détaillé pour une question."""

    question: str
    search_time_seconds: float
    distances: list[float]
    documents: list[str]
    metadatas: list[dict]

    @property
    def similarity_scores(self) -> list[float]:
        """Convertit la distance cosinus Chroma en score de similarité (1 - distance)."""
        return [max(0.0, 1.0 - d) for d in self.distances]


@dataclass
class StrategyMetrics:
    """Métriques agrégées pour une stratégie de chunking."""

    strategy_name: str
    total_chunks: int
    average_chunk_size: float
    chunking_time_seconds: float
    embedding_time_seconds: float
    indexing_time_seconds: float
    total_questions: int
    average_search_time_seconds: float
    average_similarity_score: float
    max_similarity_score: float
    query_results: list[QueryResult] = field(default_factory=list)

    @property
    def total_indexation_time_seconds(self) -> float:
        """Temps total embedding + écriture ChromaDB."""
        return self.embedding_time_seconds + self.indexing_time_seconds


def load_questions(questions_path: Path) -> list[str]:
    """Charge les questions depuis un fichier JSON."""
    with open(questions_path, encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Le fichier questions.json doit être une liste.")

    questions = []
    for item in data:
        if isinstance(item, dict) and "question" in item:
            questions.append(item["question"])
        elif isinstance(item, str):
            questions.append(item)
        else:
            raise ValueError(f"Format de question invalide : {item}")

    return questions


class Evaluator:
    """Orchestre l'évaluation retrieval sur une collection ChromaDB."""

    def __init__(
        self,
        embedding_provider: JinaEmbeddingProvider,
        chroma_manager: ChromaManager,
        top_k: int = TOP_K,
    ) -> None:
        self.embeddings = embedding_provider
        self.chroma = chroma_manager
        self.top_k = top_k

    def run_queries(
        self,
        collection_name: str,
        questions: list[str],
    ) -> list[QueryResult]:
        """Exécute toutes les questions et collecte les résultats."""
        results: list[QueryResult] = []

        for question in questions:
            start = time.perf_counter()
            query_embedding = self.embeddings.embed_query(question)
            raw = self.chroma.search(
                collection_name=collection_name,
                query_embedding=query_embedding,
                top_k=self.top_k,
            )
            elapsed = time.perf_counter() - start

            distances = raw["distances"][0] if raw["distances"] else []
            documents = raw["documents"][0] if raw["documents"] else []
            metadatas = raw["metadatas"][0] if raw["metadatas"] else []

            results.append(
                QueryResult(
                    question=question,
                    search_time_seconds=elapsed,
                    distances=distances,
                    documents=documents,
                    metadatas=metadatas,
                )
            )

        return results

    @staticmethod
    def aggregate_query_metrics(
        query_results: list[QueryResult],
    ) -> tuple[float, float, float]:
        """
        Calcule temps moyen de recherche, score moyen et score max.

        Returns:
            (avg_search_time, avg_similarity, max_similarity)
        """
        if not query_results:
            return 0.0, 0.0, 0.0

        avg_search = sum(r.search_time_seconds for r in query_results) / len(
            query_results
        )

        all_scores: list[float] = []
        for r in query_results:
            all_scores.extend(r.similarity_scores)

        avg_sim = sum(all_scores) / len(all_scores) if all_scores else 0.0
        max_sim = max(all_scores) if all_scores else 0.0

        return avg_search, avg_sim, max_sim
