"""Stratégies de découpage de documents."""

from chunkers.base import BaseChunker, ChunkResult
from chunkers.recursive_chunker import RecursiveChunker
from chunkers.section_chunker import SectionChunker

__all__ = [
    "BaseChunker",
    "ChunkResult",
    "RecursiveChunker",
    "SectionChunker",
]
