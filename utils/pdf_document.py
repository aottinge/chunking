"""
Construction de documents PDF avec pages (texte + image) et mapping char → page.
"""

from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from config import PAGE_RENDER_DPI
from utils.pdf_pages import extract_page_text_hybrid, render_page_image_fitz


@dataclass
class PageRecord:
    page_index: int
    text: str
    text_source: str
    image: Image.Image


@dataclass
class PdfDocument:
    source: str
    content: str
    pages: list[PageRecord] = field(default_factory=list)
    # (char_start, char_end, page_index) dans content
    page_spans: list[tuple[int, int, int]] = field(default_factory=list)


def build_pdf_document(pdf_path: Path, dpi: int = 150) -> PdfDocument:
    """Assemble le texte complet et les métadonnées page par page."""
    import fitz

    pages: list[PageRecord] = []
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    offset = 0

    doc = fitz.open(str(pdf_path))
    for page_index in range(doc.page_count):
        page = doc[page_index]
        image = render_page_image_fitz(page, dpi=dpi)
        text, text_source = extract_page_text_hybrid(
            pdf_path, page_index, image
        )
        if not text:
            text = ""

        pages.append(
            PageRecord(
                page_index=page_index,
                text=text,
                text_source=text_source,
                image=image,
            )
        )

        block = text if text else f"[Page {page_index + 1}]"
        if parts:
            offset += 2  # "\n\n"
        start = offset
        end = start + len(block)
        spans.append((start, end, page_index))
        parts.append(block)
        offset = end

    doc.close()
    full_text = "\n\n".join(parts)

    return PdfDocument(
        source=pdf_path.name,
        content=full_text,
        pages=pages,
        page_spans=spans,
    )


def load_documents_with_pages(
    pdf_dir: Path, dpi: int = PAGE_RENDER_DPI
) -> list[PdfDocument]:
    """Charge tous les PDF avec pages texte+image."""
    pdf_dir = Path(pdf_dir)
    if not pdf_dir.exists():
        raise FileNotFoundError(f"Dossier PDF introuvable : {pdf_dir}")

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(
            f"Aucun fichier PDF dans {pdf_dir}. Placez vos documents dans data/pdfs/."
        )

    documents: list[PdfDocument] = []
    for pdf_path in pdf_files:
        doc = build_pdf_document(pdf_path, dpi=dpi)
        if doc.content.strip() or doc.pages:
            documents.append(doc)

    if not documents:
        raise FileNotFoundError(f"Aucun contenu exploitable dans {pdf_dir}.")

    return documents


def page_indices_for_span(
    start: int, end: int, page_spans: list[tuple[int, int, int]]
) -> list[int]:
    """Retourne les indices de pages chevauchant l'intervalle [start, end)."""
    indices: list[int] = []
    for span_start, span_end, page_idx in page_spans:
        if span_end <= start:
            continue
        if span_start >= end:
            break
        indices.append(page_idx)
    return indices or [0]


def attach_images_to_chunks(
    chunks: list,
    pdf_doc: PdfDocument,
    full_text: str | None = None,
) -> None:
    """
    Associe à chaque chunk les images des pages correspondantes.
    Modifie les chunks en place (attributs image, images, metadata).
    """
    text = full_text if full_text is not None else pdf_doc.content
    search_from = 0

    for chunk in chunks:
        needle = chunk.content
        idx = text.find(needle, search_from)
        if idx == -1:
            idx = text.find(needle)
        if idx == -1:
            # Fallback : première page
            page_idxs = [0]
        else:
            page_idxs = page_indices_for_span(
                idx, idx + len(needle), pdf_doc.page_spans
            )
            search_from = max(0, idx + 1)

        images = [pdf_doc.pages[i].image for i in page_idxs if i < len(pdf_doc.pages)]
        chunk.images = images
        chunk.image = images[0] if images else None
        chunk.metadata["pages"] = [i + 1 for i in page_idxs]
        chunk.metadata["text_sources"] = [
            pdf_doc.pages[i].text_source for i in page_idxs if i < len(pdf_doc.pages)
        ]
        chunk.metadata["modality"] = "text+image"
