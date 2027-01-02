"""Interface Gradio de l'assistant multimodal.

Lancement (depuis la racine du repo) :
    python -m src.app.app
puis ouvrir http://127.0.0.1:7860

Onglets = scénarios de la démo demandés par le sujet :
    1. Classification          : baseline vs deep learning sur une image
    2. Génération + classement : prompt texte -> image générée -> classée
    3. Questions (RAG)         : questions sur le dataset, l'histologie ou sur une image
    4. Agent                   : chat libre, le LLM choisit lui-même les outils (boucle du TP6)
"""
import gradio as gr

from src.app.chains import (classify_chain, generate_and_classify_chain, qa_chain,
                            format_predictions, run_agent)
from src.app.components import CLASS_NAMES, ComponentNotReady, generator_name
from src.app.examples import get_example_images
from src.app.scores import get_scores_table


# ---------------------------------------------------------------------------
# Fonctions appelées par les boutons (elles ne plantent jamais : erreur -> message)
# ---------------------------------------------------------------------------
def to_label(result):
    """Résultat d'un classifieur -> format attendu par gr.Label ({classe: probabilité})."""
    if "error" in result:
        return {"indisponible": 0.0}
    return result["probabilities"]


def on_classify(image):
    if image is None:
        return None, None, "Ajoute une image d'abord."
    predictions = classify_chain.invoke(image)
    return to_label(predictions["baseline"]), to_label(predictions["cnn"]), format_predictions(predictions)


def on_generate(prompt):
    try:
        state = generate_and_classify_chain.invoke(prompt)
    except (ComponentNotReady, ValueError) as e:
        return None, f"⚠️ {e}"
    text = (f"**Classe demandée : {state['class_name']}** (générateur : {generator_name()})  \n"
            + format_predictions(state["predictions"]))
    return state["image"], text


def best_prediction(predictions):
    """Prédiction du CNN si disponible, sinon celle de la baseline, sinon None."""
    for name in ["cnn", "baseline"]:
        if "error" not in predictions[name]:
            return predictions[name]
    return None


def on_question(question, image):
    """Question au RAG. Si une image est donnée, on la classe d'abord avec le CNN
    (ou la baseline) et on ajoute la classe prédite à la question."""
    if not question.strip():
        return ""
    header = ""
    best = best_prediction(classify_chain.invoke(image)) if image is not None else None
    if best is not None:
        question = f"{question}\n(The image was classified as: {best['label']}.)"
        header = f"**Classe prédite pour l'image : {best['label']} ({best['confidence']:.0%})**\n\n"
    try:
        return header + qa_chain.invoke(question)
    except ComponentNotReady as e:
        return header + f"⚠️ {e}"


def on_agent(message, image):
    if not message.strip():
        return "", None, ""
    try:
        answer, generated, trace = run_agent(message, image)
    except Exception as e:   # Ollama éteint, modèle absent...
        return f"⚠️ Agent indisponible : {e}", None, ""
    return answer, generated, "\n".join(trace)


# ---------------------------------------------------------------------------
# Mise en page
# ---------------------------------------------------------------------------
def on_click(button, fn, inputs, outputs, waiting):
    """Branche un bouton en 3 étapes, pour que l'on voie que le clic a été pris en compte :
    1. bouton grisé avec le texte d'attente, anciens résultats effacés
    2. calcul
    3. bouton remis dans son état de départ (même si le calcul a échoué)"""
    label = button.value
    button.click(
        lambda: [gr.Button(waiting, interactive=False)] + [None] * len(outputs),
        None, [button] + outputs, show_progress="hidden",
    ).then(fn, inputs, outputs
    ).then(lambda: gr.Button(label, interactive=True), None, button, show_progress="hidden")


examples = get_example_images()   # une image du test set par classe (vide si pas de dataset)

with gr.Blocks(title="PathMNIST — Intelligent Multimodal Assistant") as demo:
    gr.Markdown("# PathMNIST — Intelligent Multimodal Assistant\n"
                "Histologie du cancer colorectal : 9 types de tissus. "
                "Baseline ML · CNN · IA générative · LLM + RAG, orchestrés avec LangChain.")

    with gr.Tab("1. Classification"):
        with gr.Row():
            img_in = gr.Image(type="numpy", label="Image de tissu", height=256)
            with gr.Column():
                baseline_out = gr.Label(num_top_classes=3, label="Baseline (SVM)")
                cnn_out = gr.Label(num_top_classes=3, label="Deep learning (ResNet18)")
        if examples:
            gr.Examples(examples, img_in, label="Images du test set (une par classe, dans l'ordre des labels)")
        classify_btn = gr.Button("Classer", variant="primary")
        classify_txt = gr.Markdown()
        on_click(classify_btn, on_classify, img_in, [baseline_out, cnn_out, classify_txt],
                 "Classification en cours...")
        with gr.Accordion("Performances des deux modèles", open=True):
            gr.Markdown(get_scores_table())

    with gr.Tab("2. Génération + classement"):
        prompt_in = gr.Textbox(label="Prompt", placeholder="ex : Génère une image de lymphocytes")
        gr.Examples(["Generate an image of adipose tissue", "Génère du stroma associé au cancer",
                     "Une image de tumeur (adénocarcinome)"], prompt_in)
        generate_btn = gr.Button("Générer puis classer", variant="primary")
        with gr.Row():
            gen_img_out = gr.Image(label="Image générée (64×64)", height=256)
            gen_txt_out = gr.Markdown(min_height=120)
        on_click(generate_btn, on_generate, prompt_in, [gen_img_out, gen_txt_out],
                 "Génération en cours...")

    with gr.Tab("3. Questions (RAG)"):
        with gr.Row():
            question_img_in = gr.Image(type="numpy", label="Image (optionnelle)", height=200)
            question_in = gr.Textbox(label="Question", lines=3,
                                     placeholder="ex : What distinguishes stroma from smooth muscle?")
        if examples:
            gr.Examples(examples, question_img_in, label="Images du test set")
        ask_btn = gr.Button("Demander", variant="primary")
        answer_out = gr.Markdown(min_height=120)   # hauteur mini : laisse la place au chargement
        on_click(ask_btn, on_question, [question_in, question_img_in], [answer_out],
                 "Recherche et rédaction en cours...")

    with gr.Tab("4. Agent"):
        gr.Markdown("Écris librement : le LLM choisit s'il doit classer ton image, "
                    "générer une image ou chercher dans la base de connaissances.")
        with gr.Row():
            chat_img_in = gr.Image(type="numpy", label="Image (optionnelle)", height=200)
            chat_msg_in = gr.Textbox(label="Message", lines=3,
                                     placeholder="ex : Quel tissu est sur mon image ?")
        if examples:
            gr.Examples(examples, chat_img_in, label="Images du test set")
        chat_btn = gr.Button("Envoyer", variant="primary")
        with gr.Row():
            chat_txt_out = gr.Markdown(min_height=120)
            chat_img_out = gr.Image(label="Image générée", height=200)
        trace_out = gr.Textbox(label="Trace de l'agent (outils appelés)", lines=6)
        on_click(chat_btn, on_agent, [chat_msg_in, chat_img_in], [chat_txt_out, chat_img_out, trace_out],
                 "L'agent réfléchit...")

    gr.Markdown("Classes : " + " · ".join(CLASS_NAMES))


if __name__ == "__main__":
    demo.launch()
