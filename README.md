# Intelligent Multimodal Assistant — PathMNIST

Advanced Deep Learning module project (ISEP). The assistant combines traditional ML,
deep learning, generative AI and an LLM with RAG, orchestrated with LangChain and
exposed through a Gradio interface.

Full instructions: [docs/CONSIGNES.md](docs/CONSIGNES.md) — Final presentation: **04/01/2027**

## Dataset

**PathMNIST** (MedMNIST): colon pathology tissue images (H&E staining), 9 classes,
~107k RGB images, official train / val / test splits.

- Source: [MedMNIST v2](https://medmnist.com) (Yang et al., Scientific Data, 2023), built from
  NCT-CRC-HE-100K (train / val) and CRC-VAL-HE-7K (test) by Kather, Halama and Marx
  ([Zenodo](https://doi.org/10.5281/zenodo.1214456)).
- Licence: CC BY 4.0.
- Class labels (0 to 8): adipose, background, debris, lymphocytes, mucus, smooth muscle,
  normal colon mucosa, cancer-associated stroma, colorectal adenocarcinoma epithelium.

## Team and responsibilities

| Component | Owner | Branch |
|---|---|---|
| EDA + traditional ML baseline | Victor | `feature/eda-baseline` |
| Deep learning classifier | Yann | `feature/classifier` |
| Generative AI | Guilhem | `feature/generative` |
| LLM + RAG | Hugo | `feature/rag` |
| Integration (LangChain + Gradio) | Oscar | `feature/app-oscar` |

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
    deliverables/    Final report (Word, PDF) and PowerPoint presentation

## Setup (Ubuntu)

    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    # PyTorch with CUDA: get the command from https://pytorch.org/get-started
    pip install -r requirements.txt

    # Ollama
    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull qwen2.5:7b       # LLM (agent + RAG)
    ollama pull all-minilm       # embeddings (all-MiniLM-L6-v2, as in TP5)

Versions used to run the app, the baseline and the cVAE training (Python 3.13): torch 2.15.0,
torchvision 0.29.2, medmnist 3.0.2, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0,
scikit-image 0.26.0, joblib 1.6.0, langchain-core 1.9.5, langchain-ollama 1.2.0,
langchain-chroma 1.2.0, langchain-text-splitters 1.2.0, chromadb 1.5.9, gradio 6.33.1.

## Reproducing everything (in this order)

1. `notebooks/01_eda.ipynb` — exploratory analysis (downloads the dataset into `data/`)
2. `notebooks/02_baseline.ipynb` — feature-based baseline → `models/baseline.joblib` (or only the final model: `python -m src.baseline.train`)
3. `notebooks/03_dl_classifier.ipynb` (GPU: `03_dl_classifier_colab.ipynb`) → `models/dl_classifier.pt`
4. `python -m src.generative.beta_search` — choice of β for the cVAE → `reports/cvae_beta_search.csv`
5. `notebooks/generative_cvae.ipynb` (Colab GPU) or `python -m src.generative.train_cvae --epochs 20` → `models/cvae/best.pt` + `history.csv`
6. `python -m src.generative.evaluate_generated` — generated images (and cVAE reconstructions) classified by the CNN.
   Without the ResNet18 weights: `python -m src.generative.train_judge` (small CNN, ~30 min on CPU), then
   `python -m src.generative.evaluate_generated --with cnn --classifier-path models/judge_small_cnn.pt`
7. `notebooks/generative_diffusion.ipynb` (Colab GPU, ~3 h) → conditional diffusion model `models/diffusion/model.pt`. Then:
   - `python -m src.generative.evaluate_generated --generator models/diffusion/model.pt` — generated images classified by the CNN
   - `python -m src.generative.compare_guidance` — class recognised vs variety for guidance 1, 2, 3
   - `python -m src.generative.check_copies` — closest training image of each generated image
8. `python -m src.rag.ingest` then `python -m src.rag.evaluate --generate` — RAG index and evaluation
9. `python -m src.app.app` — Gradio demo

## Getting the trained models without retraining

The weights are not versioned in Git: they are shared within the team (Teams / Drive).
Put them in `models/` with these names, or retrain them with the steps above:

| File | Model | Command that produces it |
| --- | --- | --- |
| `models/baseline.joblib` | calibrated RBF SVM | `python -m src.baseline.train` |
| `models/dl_classifier.pt` | ResNet18 fine-tuned | `notebooks/03_dl_classifier.ipynb` |
| `models/cvae/best.pt` | conditional VAE, β = 1 | `python -m src.generative.train_cvae --epochs 20` |
| `models/diffusion/model.pt` | conditional diffusion, 24 epochs | `notebooks/generative_diffusion.ipynb` |

The diffusion model (47 MB) can be downloaded from the
[`diffusion-v1` release](https://github.com/Xilep05/DeepLearning_Project/releases/tag/diffusion-v1):

    mkdir -p models/diffusion
    curl -L -o models/diffusion/model.pt https://github.com/Xilep05/DeepLearning_Project/releases/download/diffusion-v1/diffusion_model.pt

## Running the application

    ollama serve                 # in another terminal
    python -m src.app.app        # then open http://127.0.0.1:7860

The app finds the trained models in `models/` (not versioned):

| Component | File expected | Produced by |
|---|---|---|
| Baseline | `models/baseline.joblib` | `notebooks/02_baseline.ipynb` |
| DL classifier | `models/dl_classifier.pt` | `notebooks/03_dl_classifier.ipynb` |
| Generative (diffusion) | `models/diffusion/model.pt` | `diffusion-v1` release (command above) |
| Generative, fallback (cVAE) | `models/cvae/best.pt` | `python -m src.generative.train_cvae` |
| RAG vector database | `chroma_db/` | `python -m src.rag.ingest` (built automatically on first question) |

A missing component never crashes the app: its output shows what is missing.

Once the cVAE and the DL classifier are trained, evaluate the generated images with the classifier
(required by the instructions):

    python -m src.generative.evaluate_generated     # -> reports/generative_per_class_cnn.csv + figures
LangChain orchestration is in `src/app/chains.py`, the Gradio UI in `src/app/app.py`.

## LLM + RAG

- Knowledge base: `knowledge_base/` (dataset, H&E staining, colorectal cancer, one file per class, project results). Add `.md`, `.txt` or `.pdf` files there, then rebuild the index with `python -m src.rag.ingest`.
- Pipeline (`src/rag/`): documents split into chunks of 800 characters, embedded with `all-minilm`, stored in Chroma (cosine similarity); the top 4 chunks are given to `qwen2.5:7b` with the question.
- Evaluation: `python -m src.rag.evaluate` (retrieval hit rate for k = 1, 2, 3, 5, 8) and `python -m src.rag.evaluate --generate` (answers without vs with RAG). Results are saved in `reports/`.

### RAG optimisation and evaluation

Experiments are documented in notebooks/04_rag.ipynb.

A grid search compared 63 retrieval configurations using
different chunk sizes, overlaps and top-k values.

The final configuration (800 characters, 100-character
overlap, k=4) was selected based on generation quality.

On eight additional questions with Qwen2.5:1.5b,
the initial RAG configuration achieved 7/8 fully correct
answers, compared with 1/8 without RAG and 5/8 with
the alternative retrieval configuration.

These results are based on a small evaluation set and
should not be interpreted as general benchmark performance.

The default LLM remains qwen2.5:7b.
A lighter model can be selected through the
PATHMNIST_LLM_MODEL environment variable.

## Shared conventions

- Image resolution: **64×64** for all components (`IMG_SIZE` in `src/data.py`)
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
