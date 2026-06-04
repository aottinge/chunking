"""
Chunking récursif via RecursiveCharacterTextSplitter (LangChain).
Chaque chunk est enrichi avec les images des pages PDF correspondantes.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from chunkers.base import BaseChunker, Chunk
from config import CHUNK_OVERLAP_TOKENS, CHUNK_SIZE_TOKENS, JINA_MODEL
from utils.pdf_document import PdfDocument, attach_images_to_chunks


class RecursiveChunker(BaseChunker):
    """Découpage récursif par tokens avec chevauchement + images de pages."""

    name = "recursive"

    def __init__(
        self,
        chunk_size_tokens: int = CHUNK_SIZE_TOKENS,
        chunk_overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
        tokenizer_model: str = JINA_MODEL,
    ) -> None:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_model, trust_remote_code=True)
        self._splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer=tokenizer,
            chunk_size=chunk_size_tokens,
            chunk_overlap=chunk_overlap_tokens,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        self.chunk_size_tokens = chunk_size_tokens
        self.chunk_overlap_tokens = chunk_overlap_tokens

    def _split(self, documents: list) -> list[Chunk]:
        all_chunks: list[Chunk] = []

        for doc in documents:
            if isinstance(doc, PdfDocument):
                pdf_doc = doc
                source = pdf_doc.source
                content = pdf_doc.content
            else:
                source = doc["source"]
                content = doc["content"]
                pdf_doc = None

            texts = self._splitter.split_text(content)
            doc_chunks: list[Chunk] = []

            for i, text in enumerate(texts):
                doc_chunks.append(
                    Chunk(
                        content=text,
                        metadata={
                            "source": source,
                            "chunk_index": i,
                            "strategy": self.name,
                        },
                    )
                )

            if pdf_doc is not None:
                attach_images_to_chunks(doc_chunks, pdf_doc, content)

            all_chunks.extend(doc_chunks)

        return all_chunks
