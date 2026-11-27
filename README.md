# Intelligent Multimodal Assistant — PathMNIST

Advanced Deep Learning module project (ISEP). The assistant combines traditional ML,
deep learning, generative AI and an LLM with RAG, orchestrated with LangChain and
exposed through a Gradio interface.

Full instructions: [docs/CONSIGNES.md](docs/CONSIGNES.md) — Final presentation: **04/01/2027**

## Dataset

**PathMNIST** (MedMNIST): colon pathology tissue images (H&E staining), 9 classes,
~107k RGB images, official train / val / test splits.

## Team and responsibilities

| Component | Owner | Branch |
|---|---|---|
| EDA + traditional ML baseline | Victor | `feature/eda-baseline` |
| Deep learning classifier | <name> | `feature/classifier` |
| Generative AI | <name> | `feature/generative` |
| LLM + RAG | <name> | `feature/rag` |
| Integration (LangChain + Gradio) | <name> | `feature/app` |

## Repository structure

    docs/            Project instructions
    notebooks/       EDA and experiments
    src/
      data.py        Shared data loading (used by everyone)
      baseline/      Feature engineering + traditional classifiers
      classifier/    PyTorch classifier
      generative/    Image generation model
      rag/           RAG pipeline (Ollama + vector DB)
      app/           LangChain orchestration + Gradio UI
    knowledge_base/  Documents for the RAG
    models/          Trained weights (not versioned)
    data/            Dataset (not versioned, downloaded automatically)
    reports/         Figures and results

## Setup (Ubuntu)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    # PyTorch with CUDA: get the command from https://pytorch.org/get-started
    pip install -r requirements.txt

    # Ollama
    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull <llm-model>
    ollama pull nomic-embed-text

## Shared conventions

- Image resolution: **<28 or 64>×<28 or 64>** for all components
- Splits: official MedMNIST train / val / test — never modified
- Test set used **only** for final evaluation
- Random seed: **42**
- Normalisation: mean / std defined in `src/data.py`
- Class names and order: from `medmnist.INFO["pathmnist"]["label"]`
- Main metrics: accuracy, precision, recall, F1 (macro) + confusion matrix

## Git workflow

1. `main` must always work — never push broken code to it
2. Work on your own branch: `git checkout -b feature/<component>`
3. Commit often with clear messages
4. Before merging: `git pull origin main` into your branch, check everything runs
5. Open a Pull Request to `main`, ask a teammate to review
