"""
Configuration centralisée du projet de comparaison de chunking RAG.
Modifier ces constantes pour adapter les expériences sans toucher au code métier.
"""

from pathlib import Path

# Chemins du projet (relatifs à ce fichier)
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
QUESTIONS_FILE = DATA_DIR / "questions.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
CHROMA_PERSIST_DIR = PROJECT_ROOT / "chroma_db"

# Paramètres de chunking (en tokens)
CHUNK_SIZE_TOKENS = 256
CHUNK_OVERLAP_TOKENS = 32

# Seuil au-delà duquel une section est sous-découpée récursivement (en tokens)
SECTION_MAX_TOKENS = 512

# Retrieval
TOP_K = 5

# Modèle d'embedding Jina local (Hugging Face)
JINA_MODEL = "jinaai/jina-embeddings-v4"

# Noms des collections ChromaDB (une par stratégie)
COLLECTION_RECURSIVE = "rag_recursive"
COLLECTION_SECTION = "rag_section"

# Rendu des pages PDF (texte + image pour chaque stratégie de chunking)
PAGE_RENDER_DPI = 150
