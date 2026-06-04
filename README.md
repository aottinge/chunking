# Comparaison de stratégies de chunking RAG

Script Python pour comparer le **chunking récursif** et le **chunking par section** dans un pipeline RAG, avec embeddings **Jina v4 multimodaux** (texte + images de pages) et stockage **ChromaDB**.

## Prérequis

- Python 3.12
- Assez de RAM/VRAM pour charger le modèle local
- (Optionnel) token Hugging Face si votre environnement le demande (`HF_TOKEN`)
- Pour les **PDF scannés** (sans texte sélectionnable) : Tesseract OCR  
  `brew install tesseract` (macOS)

## Installation

```bash
cd project
python3 -m venv .venv
source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Optionnel : renseigner HF_TOKEN dans .env
```

## Utilisation

1. Placer vos fichiers PDF dans `data/pdfs/`.  
   Les PDF scannés sont traités automatiquement par OCR (plus lent, ~quelques secondes par page).

### Texte + image sur chaque chunk (toutes stratégies)

Pour chaque PDF, le pipeline charge d’abord **chaque page** avec :

- **Texte** : extraction native, sinon OCR (Tesseract)
- **Image** : rendu de la page (PyMuPDF)

Puis **récursif** ou **section** découpe le texte comme avant, et **chaque chunk** reçoit les **images des pages** qu’il couvre. L’embedding Jina v4 fusionne texte + images de page.
2. Adapter les questions dans `data/questions.json` :

```json
[
  { "question": "Votre question 1" },
  { "question": "Votre question 2" }
]
```

3. Lancer l’évaluation :

```bash
python main.py
```

## Résultats

- Tableau comparatif affiché dans le terminal
- `reports/results.csv`
- `reports/results.xlsx`
- `reports/comparison_chart.png`

## Notes sur l'exécution locale Jina v4

- Le provider utilise `sentence-transformers` avec `trust_remote_code=True`.
- Le premier lancement télécharge le modèle et peut être long.
- L'inférence se fait sur GPU si disponible, sinon CPU.
- Le modèle Jina v4 local nécessite `peft` (inclus dans `requirements.txt`).
- Versions importantes : `transformers>=4.52.0,<5` (évite les incompatibilités RoPE observées avec v5).

## Architecture

```
project/
├── data/
│   ├── pdfs/           # Vos PDF
│   └── questions.json
├── chunkers/           # Stratégies de découpage
├── embeddings/         # Jina v4 (extensible)
├── vectorstore/        # ChromaDB
├── evaluation/         # Retrieval Top-K
├── reports/            # Sorties générées
├── config.py           # Paramètres globaux
└── main.py
```

## Ajouter une stratégie de chunking

1. Créer `chunkers/ma_strategie.py` en héritant de `BaseChunker`.
2. Implémenter `_split()`.
3. Enregistrer le chunker dans `main.py` dans la liste `strategies`.

## Ajouter un modèle d’embedding

1. Créer un module dans `embeddings/` implémentant `embed_documents` et `embed_query`.
2. Injecter le provider dans `main.py` à la place de `JinaEmbeddingProvider`.

## Configuration

Modifier `config.py` pour ajuster :

- `CHUNK_SIZE_TOKENS`, `CHUNK_OVERLAP_TOKENS`
- `TOP_K`
- `SECTION_MAX_TOKENS`
- Noms des collections ChromaDB
