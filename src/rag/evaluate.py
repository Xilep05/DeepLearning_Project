"""Évaluation du RAG, sur le modèle des expériences du TP5.

1. Retrieval : pour chaque question de test, le document qui contient la réponse
   est-il parmi les k morceaux retrouvés ? On mesure ce taux (hit rate) pour k = 1, 2, 3, 5, 8.
2. Avec / sans RAG : on pose les mêmes questions au LLM sans contexte puis avec le contexte
   retrouvé, et on vérifie si la réponse contient les informations attendues.

Usage (depuis la racine du repo, avec `ollama serve` lancé) :
    python -m src.rag.evaluate              # retrieval seulement (rapide)
    python -m src.rag.evaluate --generate   # + comparaison avec / sans RAG (plus lent)
Les résultats sont enregistrés dans reports/.
"""
import argparse

import pandas as pd

from src.rag.config import ROOT, TOP_K

K_VALUES = [1, 2, 3, 4, 5, 6, 8]

# (question, document qui contient la réponse, mots-clés attendus dans la réponse)
TEST_QUESTIONS = [
    ("How many classes are there in PathMNIST and what are they?", "dataset_pathmnist.md", ["9", "adipose"]),
    ("Where do the test images come from?", "dataset_pathmnist.md", ["CRC-VAL-HE-7K"]),
    ("How many images are in the training set?", "dataset_pathmnist.md", ["89,996"]),
    ("What does hematoxylin stain?", "he_staining.md", ["nucle"]),
    ("Why do adipose cells look white?", "classes/adipose.md", ["lipid"]),
    ("What is in the background class?", "classes/background.md", ["artefact"]),
    ("What is debris in histology?", "classes/debris.md", ["necro"]),
    ("How do lymphocytes look in H&E images?", "classes/lymphocytes.md", ["round"]),
    ("Which cells produce mucus?", "classes/mucus.md", ["goblet"]),
    ("How can I distinguish smooth muscle from stroma?", "classes/smooth_muscle.md", ["bundle"]),
    ("What do normal colon crypts look like?", "classes/normal_mucosa.md", ["regular"]),
    ("What is desmoplasia?", "classes/stroma.md", ["fibroblast"]),
    ("What changes in tumour glands compared with normal glands?", "classes/tumour_epithelium.md", ["irregular"]),
    ("What is Macenko normalisation?", "he_staining.md", ["colour"]),
    ("Is the amount of stroma linked to prognosis?", "classes/stroma.md", ["prognosis"]),
    ("What was the test F1 score of the baseline?", "project_results.md", ["0.748"]),
    ("Which deep learning model was the best?", "project_results.md", ["ResNet18"]),
]


def retrieval_experiment():
    """Expérience 1 : hit rate en fonction de k."""
    from src.rag.rag import retrieve_documents

    rows = []
    for question, expected_doc, _ in TEST_QUESTIONS:
        ranked = [item["id"] for item in retrieve_documents(question, top_k=max(K_VALUES))]
        rank = ranked.index(expected_doc) + 1 if expected_doc in ranked else None
        row = {"question": question, "expected": expected_doc, "rank": rank}
        for k in K_VALUES:
            row[f"hit@{k}"] = rank is not None and rank <= k
        rows.append(row)
    df = pd.DataFrame(rows)

    print(df[["question", "expected", "rank"]].to_string(index=False))
    print("\nHit rate en fonction de k :")
    for k in K_VALUES:
        print(f"  k = {k} : {df[f'hit@{k}'].mean():.0%}")

    df["reciprocal_rank"] = (
        1 / pd.to_numeric(df["rank"], errors="coerce")
    ).fillna(0)

    print(f"Source-based MRR@8: {df['reciprocal_rank'].mean():.4f}")
    return df


def generation_experiment():
    """Expérience 2 : mêmes questions, sans puis avec RAG."""
    from src.rag.rag import generate_answer, retrieve_documents

    rows = []
    for question, _, keywords in TEST_QUESTIONS:
        without_rag = generate_answer(question)                       # pas de contexte
        with_rag = generate_answer(question, context=retrieve_documents(question, top_k=TOP_K))
        rows.append({
            "question": question,
            "correct_without_rag": all(k.lower() in without_rag.lower() for k in keywords),
            "correct_with_rag": all(k.lower() in with_rag.lower() for k in keywords),
            "answer_without_rag": without_rag,
            "answer_with_rag": with_rag,
        })
    df = pd.DataFrame(rows)
    print(
        f"\nKeyword match rate without RAG: "
        f"{df['correct_without_rag'].mean():.0%}"
    )
    print(
        f"Keyword match rate with RAG (k={TOP_K}): "
        f"{df['correct_with_rag'].mean():.0%}"
    )
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--generate", action="store_true", help="compare aussi les réponses sans / avec RAG")
    args = p.parse_args()

    reports = ROOT / "reports"
    retrieval_experiment().to_csv(reports / "rag_retrieval_k.csv", index=False)
    if args.generate:
        generation_experiment().to_csv(reports / "rag_with_vs_without.csv", index=False)
    print("\nRésultats enregistrés dans reports/")
