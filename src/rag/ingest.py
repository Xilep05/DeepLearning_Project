"""Construction de la base vectorielle à partir de knowledge_base/.

Étapes : charger les documents -> les découper en morceaux -> calculer un embedding
par morceau (Ollama) -> stocker le tout dans Chroma (dossier chroma_db/).

Usage (depuis la racine du repo, avec `ollama serve` lancé) :
    python -m src.rag.ingest
À relancer à chaque fois qu'on ajoute ou modifie un document.
"""
import shutil

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.rag.config import (KB_DIR, DB_DIR, COLLECTION, EMBED_MODEL,
                            CHUNK_SIZE, CHUNK_OVERLAP)


def load_documents():
    """Lit tous les fichiers .md, .txt et .pdf de knowledge_base/ (sous-dossiers compris).
    Chaque document garde son chemin dans metadata["source"] pour pouvoir citer la source."""
    docs = []
    for path in sorted(KB_DIR.rglob("*")):
        source = path.relative_to(KB_DIR).as_posix()
        if path.suffix in (".md", ".txt"):
            docs.append(Document(page_content=path.read_text(encoding="utf-8"),
                                 metadata={"source": source}))
        elif path.suffix == ".pdf":
            from pypdf import PdfReader
            for i, page in enumerate(PdfReader(path).pages):
                text = page.extract_text() or ""
                if text.strip():
                    docs.append(Document(page_content=text,
                                         metadata={"source": f"{source} (page {i + 1})"}))
    return docs


def split_documents(docs):
    """Découpe les documents en morceaux d'environ CHUNK_SIZE caractères.
    Le découpage se fait de préférence aux paragraphes, puis aux lignes, puis aux phrases."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(docs)


def get_embeddings():
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=EMBED_MODEL)


def build_vectorstore(embeddings=None, persist_dir=DB_DIR):
    """(Re)construit la base Chroma à partir de zéro et la renvoie."""
    from langchain_chroma import Chroma

    embeddings = embeddings or get_embeddings()
    embeddings.embed_query("test")          # Ollama éteint : erreur ici, avant de créer une base vide
    if persist_dir.exists():
        shutil.rmtree(persist_dir)          # on repart de zéro pour éviter les doublons

    chunks = split_documents(load_documents())
    store = Chroma.from_documents(
        chunks, embeddings, collection_name=COLLECTION, persist_directory=str(persist_dir),
        collection_metadata={"hnsw:space": "cosine"},   # similarité cosinus, comme en TP5
    )
    print(f"{len(chunks)} morceaux indexés dans {persist_dir}")
    return store


if __name__ == "__main__":
    build_vectorstore()
