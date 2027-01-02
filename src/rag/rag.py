"""LLM + RAG : répond à une question en s'appuyant sur les documents de knowledge_base/.

Même démarche qu'en TP5, mais avec Ollama, LangChain et une base vectorielle Chroma :
    1. Retrieval : la question est transformée en embedding, puis on récupère dans Chroma
       les top_k morceaux de documents les plus proches (similarité cosinus).
    2. Generation : on donne ces morceaux au LLM avec la question, en lui demandant
       de répondre UNIQUEMENT à partir du contexte et de ne rien inventer.

Utilisation :
    from src.rag.rag import answer
    print(answer("What distinguishes stroma from smooth muscle?"))
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.rag.config import DB_DIR, COLLECTION, LLM_MODEL, TOP_K
from src.rag.ingest import build_vectorstore, get_embeddings

SYSTEM_PROMPT = (
    "You are a helpful assistant for a student project on the PathMNIST dataset "
    "(H&E histology of colorectal cancer, 9 tissue classes). Answer the question accurately "
    "and briefly, in the same language as the question. "
    "If the supplied context does not contain the answer, say that the information "
    "is not available in the context. Do not invent facts. "
    "When you use the context, cite the sources in square brackets, e.g. [classes/stroma.md]."
)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"),
])

BASELINE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant for a student project "
        "on the PathMNIST dataset. "
        "Answer accurately and briefly, "
        "in the same language as the question. "
        "If you do not know the answer, say so. "
        "Do not invent facts."
    ),
    ("human", "{question}")
])

_cache = {}   # base vectorielle et LLM, créés une seule fois


def get_vectorstore(embeddings=None):
    """Ouvre la base Chroma existante, ou la construit si elle n'existe pas encore."""
    if "store" not in _cache:
        if not DB_DIR.exists():
            _cache["store"] = build_vectorstore(embeddings)
        else:
            from langchain_chroma import Chroma
            _cache["store"] = Chroma(collection_name=COLLECTION, persist_directory=str(DB_DIR),
                                     embedding_function=embeddings or get_embeddings())
    return _cache["store"]


def get_llm():
    if "llm" not in _cache:
        from langchain_ollama import ChatOllama
        _cache["llm"] = ChatOllama(model=LLM_MODEL, temperature=0)   # temperature 0 = pas d'aléatoire
    return _cache["llm"]


def retrieve_documents(query, top_k=TOP_K):
    """Renvoie les top_k morceaux les plus proches de la question, avec leur score.
    Même format qu'en TP5 : [{"id": source, "text": ..., "score": similarité cosinus}, ...]"""
    results = get_vectorstore().similarity_search_with_score(query, k=top_k)
    # Chroma renvoie une distance cosinus (= 1 - similarité) : on la reconvertit en similarité
    return [{"id": doc.metadata["source"], "text": doc.page_content, "score": 1 - distance}
            for doc, distance in results]


def generate_answer(question, context=None):
    if context is None:
        chain = (
            BASELINE_PROMPT
            | get_llm()
            | StrOutputParser()
        )
        return chain.invoke({"question": question})
    context_text = "\n\n".join(
        f"[{item['id']}]\n{item['text']}"
        for item in context
    )
    chain = PROMPT | get_llm() | StrOutputParser()
    return chain.invoke({
        "context": context_text,
        "question": question
    })


def answer_with_sources(question, top_k=TOP_K):
    """RAG complet. Renvoie (réponse, liste des sources retrouvées)."""
    retrieved = retrieve_documents(question, top_k=top_k)
    reply = generate_answer(question, context=retrieved)
    sources = sorted({item["id"] for item in retrieved})
    return reply, sources


def answer(question):
    reply, sources = answer_with_sources(question)
    return (
        reply
        + "\n\n*Sources récupérées : "
        + ", ".join(sources)
        + "*"
    )
