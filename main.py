#!/usr/bin/env python3
"""
Point d'entrée : comparaison de stratégies de chunking pour un pipeline RAG.

Chaque stratégie (récursif, section) produit des chunks texte
enrichis avec les images des pages PDF correspondantes.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chunkers.base import BaseChunker, ChunkResult
from chunkers.recursive_chunker import RecursiveChunker
from chunkers.section_chunker import SectionChunker
from config import (
    COLLECTION_RECURSIVE,
    COLLECTION_SECTION,
    PDF_DIR,
    QUESTIONS_FILE,
    REPORTS_DIR,
)
from embeddings.jina_embeddings import JinaEmbeddingProvider
from evaluation.evaluator import Evaluator, StrategyMetrics, load_questions
from reports.report_generator import (
    generate_charts,
    metrics_to_dataframe,
    print_comparison_table,
    print_detailed_retrieval,
    save_csv,
    save_excel,
)
from utils.pdf_document import load_documents_with_pages
from vectorstore.chroma_manager import ChromaManager


def process_strategy(
    chunker: BaseChunker,
    collection_name: str,
    documents: list,
    questions: list[str],
    embeddings: JinaEmbeddingProvider,
    chroma: ChromaManager,
    evaluator: Evaluator,
) -> StrategyMetrics:
    print(f"\n>>> Traitement : {chunker.name}")

    chunk_result: ChunkResult = chunker.chunk_documents(documents)
    with_images = sum(1 for c in chunk_result.chunks if c.images or c.image)
    print(
        f"    Chunks : {chunk_result.count} | "
        f"Avec images : {with_images} | "
        f"Taille moy. : {chunk_result.average_size:.0f} car. | "
        f"Temps : {chunk_result.chunking_time_seconds:.4f}s"
    )

    if not chunk_result.chunks:
        raise ValueError(
            f"Aucun chunk produit pour '{chunker.name}'. "
            "Vérifiez le contenu des PDF."
        )

    print(
        f"    Génération des embeddings texte+image "
        f"({chunk_result.count} chunks)..."
    )
    doc_embeddings, embedding_time = embeddings.embed_chunks_timed(
        chunk_result.chunks
    )

    print("    Indexation ChromaDB...")
    indexing_time = chroma.index_chunks(
        collection_name=collection_name,
        chunks=chunk_result.chunks,
        embeddings=doc_embeddings,
    )
    print(
        f"    Embedding : {embedding_time:.4f}s | "
        f"Indexation Chroma : {indexing_time:.4f}s"
    )

    print(f"    Évaluation sur {len(questions)} question(s)...")
    query_results = evaluator.run_queries(collection_name, questions)
    avg_search, avg_sim, max_sim = Evaluator.aggregate_query_metrics(query_results)

    return StrategyMetrics(
        strategy_name=chunker.name,
        total_chunks=chunk_result.count,
        average_chunk_size=chunk_result.average_size,
        chunking_time_seconds=chunk_result.chunking_time_seconds,
        embedding_time_seconds=embedding_time,
        indexing_time_seconds=indexing_time,
        total_questions=len(questions),
        average_search_time_seconds=avg_search,
        average_similarity_score=avg_sim,
        max_similarity_score=max_sim,
        query_results=query_results,
    )


def main() -> None:
    print("=" * 60)
    print("  Comparaison RAG : chunking récursif vs par section")
    print("  (texte + images de pages pour chaque chunk)")
    print("=" * 60)

    print("\n[1/4] Chargement des PDF (texte + images par page)...")
    documents = load_documents_with_pages(PDF_DIR)
    total_pages = sum(len(d.pages) for d in documents)
    print(
        f"      {len(documents)} document(s) | {total_pages} page(s) indexées."
    )

    print("\n[2/4] Chargement des questions de test...")
    questions = load_questions(QUESTIONS_FILE)
    print(f"      {len(questions)} question(s).")

    embeddings = JinaEmbeddingProvider()
    chroma = ChromaManager()
    evaluator = Evaluator(embeddings, chroma)

    strategies: list[tuple[BaseChunker, str]] = [
        (RecursiveChunker(), COLLECTION_RECURSIVE),
        (SectionChunker(), COLLECTION_SECTION),
    ]

    print("\n[3/4] Exécution des pipelines...")
    all_metrics: list[StrategyMetrics] = []

    for chunker, collection_name in strategies:
        metrics = process_strategy(
            chunker=chunker,
            collection_name=collection_name,
            documents=documents,
            questions=questions,
            embeddings=embeddings,
            chroma=chroma,
            evaluator=evaluator,
        )
        all_metrics.append(metrics)

    print("\n[4/4] Génération des rapports...")
    df = metrics_to_dataframe(all_metrics)
    print_comparison_table(df)

    csv_path = REPORTS_DIR / "results.csv"
    excel_path = REPORTS_DIR / "results.xlsx"
    chart_path = REPORTS_DIR / "comparison_chart.png"

    save_csv(df, csv_path)
    save_excel(df, excel_path)
    generate_charts(all_metrics, chart_path)

    print(f"Rapport CSV   : {csv_path}")
    print(f"Rapport Excel : {excel_path}")
    print(f"Graphique     : {chart_path}")

    print_detailed_retrieval(all_metrics)
    print("Terminé.")


if __name__ == "__main__":
    main()
