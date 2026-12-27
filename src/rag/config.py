"""Réglages du RAG, réunis au même endroit."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent.parent
KB_DIR = ROOT / "knowledge_base"        # documents sources (.md, .txt, .pdf)
DB_DIR = ROOT / "chroma_db"             # base vectorielle Chroma (non versionnée, cf. .gitignore)
COLLECTION = "pathmnist_kb"

# Modèles Ollama (à télécharger une fois : ollama pull <nom>)
# - Embeddings : all-minilm = sentence-transformers/all-MiniLM-L6-v2, le modèle du TP5 (RAG),
#   vecteurs de 384 dimensions.
# - LLM : Qwen2.5, la famille utilisée en TP5 / TP6. Les TP ont montré que la version 0.5B
#   se trompe même avec le bon contexte et produit souvent des appels d'outils invalides :
#   on prend donc la version 7B, qui gère nativement les appels d'outils dans Ollama.
#   Sur une machine modeste, "qwen2.5:3b" fonctionne aussi (un peu moins fiable).
EMBED_MODEL = "all-minilm"
LLM_MODEL = os.getenv(
    "PATHMNIST_LLM_MODEL",
    "qwen2.5:7b"
)

# Découpage des documents
CHUNK_SIZE = 800        # nombre max de caractères par morceau (chunk)
CHUNK_OVERLAP = 100     # chevauchement entre deux morceaux, pour ne pas couper une idée en deux

# Recherche : nombre de morceaux donnés au LLM (cf. étude de k dans src/rag/evaluate.py)
TOP_K = 4
