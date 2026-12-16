"""Orchestration LangChain des 4 briques IA.

Trois chaînes, construites avec LCEL (l'opérateur | enchaîne des étapes) :

    classify_chain              image  -> prédictions baseline + CNN
    generate_and_classify_chain prompt -> classe demandée -> image générée -> prédictions
    qa_chain                    question -> réponse du LLM + RAG

Et un agent (même boucle qu'en TP6) : le LLM (Ollama) lit le message de l'utilisateur
et choisit lui-même quels outils appeler (classer, générer, ou chercher dans la base).
"""
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool

from src.app import components
from src.app.components import CLASS_NAMES
from src.rag.config import LLM_MODEL


# ---------------------------------------------------------------------------
# Étapes élémentaires (chacune prend et renvoie un dictionnaire)
# ---------------------------------------------------------------------------
def parse_prompt(prompt):
    """Texte libre -> {"prompt", "class_name"}."""
    class_name = components.find_class(prompt)
    if class_name is None:
        raise ValueError("Aucune classe reconnue dans le prompt. Classes possibles : "
                         + ", ".join(CLASS_NAMES))
    return {"prompt": prompt, "class_name": class_name}


def generate_step(state):
    """Ajoute l'image générée pour la classe demandée."""
    state["image"] = components.generate_image(state["class_name"])
    return state


def classify_step(state):
    """Ajoute les prédictions des deux classifieurs sur l'image."""
    state["predictions"] = components.classify_both(state["image"])
    return state


# ---------------------------------------------------------------------------
# Chaînes LangChain
# ---------------------------------------------------------------------------
classify_chain = RunnableLambda(components.classify_both)

generate_and_classify_chain = (
    RunnableLambda(parse_prompt)
    | RunnableLambda(generate_step)
    | RunnableLambda(classify_step)
)

qa_chain = RunnableLambda(components.answer_question)


# ---------------------------------------------------------------------------
# Mise en forme des résultats (texte lisible par un humain ou par le LLM)
# ---------------------------------------------------------------------------
def format_predictions(predictions):
    """{"baseline": {...}, "cnn": {...}} -> texte court."""
    lines = []
    for name, title in [("baseline", "Baseline (SVM)"), ("cnn", "Deep learning (ResNet18)")]:
        r = predictions[name]
        if "error" in r:
            lines.append(f"{title} : indisponible — {r['error']}")
        else:
            lines.append(f"{title} : {r['label']} ({r['confidence']:.0%})")
    return "  \n".join(lines)   # "  \n" = retour à la ligne en Markdown


# ---------------------------------------------------------------------------
# Agent : le LLM choisit les outils (même boucle qu'en TP6)
# ---------------------------------------------------------------------------
# Image envoyée par l'utilisateur et dernière image générée, partagées avec les outils
_session = {"uploaded_image": None, "generated_image": None}


@tool
def classify_uploaded_image() -> str:
    """Classify the histology image uploaded by the user with the baseline and the CNN."""
    if _session["uploaded_image"] is None:
        return "No image was uploaded."
    return format_predictions(classify_chain.invoke(_session["uploaded_image"]))


@tool
def generate_tissue_image(tissue_class: str) -> str:
    """Generate a synthetic histology image of a tissue class, then classify it.
    tissue_class must be one of: adipose, background, debris, lymphocytes, mucus,
    smooth muscle, normal colon mucosa, cancer-associated stroma,
    colorectal adenocarcinoma epithelium."""
    state = generate_and_classify_chain.invoke(tissue_class)
    _session["generated_image"] = state["image"]
    return f"Generated an image of '{state['class_name']}'.\n" + format_predictions(state["predictions"])


@tool
def search_knowledge_base(question: str) -> str:
    """Search the knowledge base to answer a question about the PathMNIST dataset,
    its 9 tissue classes, H&E staining, colorectal cancer or the project results."""
    return qa_chain.invoke(question)


TOOLS = [classify_uploaded_image, generate_tissue_image, search_knowledge_base]
TOOLS_BY_NAME = {t.name: t for t in TOOLS}

SYSTEM_PROMPT = (
    "You are an AI agent for colorectal histology images (PathMNIST dataset). "
    "Your objective is to achieve the user's goal by using the available tools when needed: "
    "classify the user's image, generate an image of a tissue class, or search the knowledge base. "
    "After receiving a tool result, use it to formulate the final answer. "
    "Do not invent facts. Answer in the user's language, briefly."
)


def execute_tool(tool_name, arguments):
    """Exécute l'outil choisi par le LLM (comme execute_tool en TP6)."""
    if tool_name not in TOOLS_BY_NAME:
        raise ValueError("Tool not found.")
    return TOOLS_BY_NAME[tool_name].invoke(arguments)


def run_agent(user_goal, image=None, max_steps=5):
    """Boucle d'agent du TP6 : le LLM décide -> on exécute l'outil -> on lui renvoie le résultat
    -> il décide à nouveau, jusqu'à une réponse finale ou max_steps décisions.

    Différence avec le TP6 : au lieu de demander au LLM d'écrire un JSON qu'on doit extraire
    (source d'erreurs avec un petit modèle), on utilise les appels d'outils natifs d'Ollama
    via LangChain (bind_tools) : le LLM renvoie directement le nom de l'outil et ses arguments.

    Renvoie (réponse finale, image générée ou None, trace des actions)."""
    from langchain_ollama import ChatOllama

    _session["uploaded_image"] = image
    _session["generated_image"] = None
    if image is not None:
        user_goal += "\n(The user has uploaded an image.)"

    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    llm_with_tools = llm.bind_tools(TOOLS)

    messages = [SystemMessage(SYSTEM_PROMPT), HumanMessage(user_goal)]   # = l'historique
    trace = []

    for step in range(max_steps):
        decision = llm_with_tools.invoke(messages)          # 1) le LLM choisit l'action suivante
        messages.append(decision)

        if not decision.tool_calls:                         # réponse finale : on s'arrête
            trace.append(f"Step {step + 1}: final answer")
            return decision.content, _session["generated_image"], trace

        for call in decision.tool_calls:                    # 2) on exécute chaque outil demandé
            trace.append(f"Step {step + 1}: {call['name']}({call['args']})")
            try:
                result = execute_tool(call["name"], call["args"])
            except Exception as error:
                result = f"Tool execution failed: {error}"
            trace.append(f"    -> {str(result)[:200]}")
            # 3) le résultat est ajouté à l'historique pour la décision suivante
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    # max_steps atteint : on demande une réponse finale sans autoriser de nouvel outil
    trace.append(f"max_steps = {max_steps} reached")
    final = llm.invoke(messages)
    return final.content, _session["generated_image"], trace
