"""
Extraction page par page : texte (natif ou OCR) + image (rendu PDF).
"""

import io
import shutil
from pathlib import Path

from PIL import Image
from pypdf import PdfReader


def ocr_available() -> bool:
    return shutil.which("tesseract") is not None


def render_page_image_fitz(page, dpi: int = 150) -> Image.Image:
    """Rend une page PyMuPDF en image PIL."""
    pix = page.get_pixmap(dpi=dpi)
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


def extract_page_text_native(pdf_path: Path, page_index: int) -> str:
    """Texte natif d'une page via PyPDF."""
    reader = PdfReader(str(pdf_path))
    if page_index >= len(reader.pages):
        return ""
    text = reader.pages[page_index].extract_text()
    return (text or "").strip()


def extract_page_text_ocr(page_image: Image.Image) -> str:
    """OCR sur l'image de page."""
    import pytesseract

    return pytesseract.image_to_string(page_image, lang="fra+eng").strip()


def extract_page_text_hybrid(
    pdf_path: Path,
    page_index: int,
    page_image: Image.Image,
    use_ocr_fallback: bool = True,
) -> tuple[str, str]:
    """
    Texte d'une page : extraction native, puis OCR si vide.

    Returns:
        (texte, source) avec source in ('native', 'ocr', 'empty')
    """
    text = extract_page_text_native(pdf_path, page_index)
    if text:
        return text, "native"

    if use_ocr_fallback and ocr_available():
        text = extract_page_text_ocr(page_image)
        if text:
            return text, "ocr"

    return "", "empty"


def iter_pdf_pages(pdf_dir: Path, dpi: int = 150):
    """
    Itère sur chaque page de chaque PDF du dossier.

    Yields:
        dict avec source, page_index (0-based), text, text_source, image (PIL)
    """
    import fitz

    pdf_dir = Path(pdf_dir)
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        doc = fitz.open(str(pdf_path))
        reader = PdfReader(str(pdf_path))
        num_pages = len(reader.pages)

        for page_index in range(num_pages):
            page = doc[page_index]
            image = render_page_image_fitz(page, dpi=dpi)
            text, text_source = extract_page_text_hybrid(
                pdf_path, page_index, image
            )
            yield {
                "source": pdf_path.name,
                "page_index": page_index,
                "text": text,
                "text_source": text_source,
                "image": image,
            }
        doc.close()
