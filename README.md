# NLP & LLM Evaluation Pipeline  
**Prompt Engineering, Classical NLP Baselines, and Lightweight LLM Fine-Tuning**

## Overview
This repository implements an end-to-end **NLP experimentation and evaluation pipeline** focused on comparing classical supervised models with prompt-based and parameter-efficient LLM approaches. The project emphasizes **rigorous evaluation, reproducibility, and engineering discipline**, aligned with real-world ML workflows.

The core task is **sentiment analysis on the IMDb movie reviews dataset**, extended with prompt engineering, retrieval-style search, and deployment-ready APIs.

---

## Results

| Approach | Test accuracy | Latency per review |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 88.12% | ~1 ms (CPU) |
| FLAN-T5 one-shot prompting | 90.00% | ~284 ms |
| **DistilBERT + LoRA fine-tuning** | **91.34%** | ~50 ms (GPU) |

- **Robustness:** a hand-built set of 63 adversarial reviews (negation, double negatives, sarcasm, out-of-domain) shows where models break; the baseline gets 69.8% on it, with sarcasm and simple negation the weakest. Details in `docs/MODEL_CARD.md`.
- **Search:** a BM25 index over the reviews is scored with MRR@5 and nDCG@5 against hand-labelled relevance judgments (`search_engine/eval.py`, `search_engine/qrels.json`).
- Experiments are tracked in Weights & Biases. More detail: `docs/MODEL_CARD.md`, `docs/PROMPT_PLAYBOOK.md`, `docs/DATASET_CARD.md`.

---

## Key Objectives
- Build **strong NLP baselines** (Logistic Regression, SVM)
- Design and evaluate **prompt-engineering strategies** (0-shot, 1-shot, multi-shot)
- Fine-tune LLMs using **LoRA** under compute constraints
- Perform **robust evaluation** (accuracy, latency, ranking metrics)
- Package models for **API and Streamlit deployment**
- Ensure **reproducibility and experiment tracking**

---

## Project Structure

```
nlp-llm-evaluation/
├── api/                 # FastAPI inference service
├── data/
│   ├── splits/          # train/val/test splits (parquet, included)
│   └── stress_tests/    # 63 adversarial reviews: negation, sarcasm, out-of-domain
├── docs/                # model card, dataset card, prompt playbook, mitigation notes
├── notebooks/           # prompt analysis and final comparison
├── scripts/             # data download, stress-test creation, method comparison, compute budget
├── search_engine/       # BM25 index, search CLI and MRR/nDCG evaluation
├── src/
│   ├── data/            # data loading and splitting
│   ├── models/          # baseline, FLAN-T5 prompting, LoRA fine-tuning
│   └── evaluation/      # robustness and safety evaluation
├── streamlit_app/       # interactive demo
└── requirements.txt
```

Trained models, results and figures are written to `outputs/` when you run the steps below (not committed).

---

## Models & Methods

### Classical NLP Baselines
- TF-IDF + Logistic Regression  
- TF-IDF + Linear SVM  
- Strong baselines used for comparison and sanity checks

### Prompt Engineering
- 5+ prompt templates (zero-, one- and few-shot)
- Logged:
  - Prompt text
  - Model response
  - Latency
  - Accuracy on held-out set

### LLM Fine-Tuning
- Parameter-Efficient Fine-Tuning (LoRA)
- Checkpointed training
- Compared against prompting and classical baselines

---

## Evaluation
- Accuracy, Precision, Recall, F1
- Ranking metrics (MRR, nDCG) for search tasks
- Latency benchmarking
- Stress tests for robustness
- Reproducible runs with fixed seeds

---

## Experiment Tracking & Reproducibility
- **Weights & Biases** for experiment logging
- Fixed random seeds
- Clear separation of code, data, and artifacts

---

## Deployment
- **FastAPI** for model inference
- **Streamlit** application for interactive exploration
- Serialized models for reuse

---

## How to Run

Run every command from the repository root unless noted.

### 1. Set up
```bash
git clone https://github.com/sansritaulak/nlp-llm-evaluation.git
cd nlp-llm-evaluation
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The train/validation/test splits are already in `data/splits/`. To rebuild them from the original IMDb data, run `python scripts/download_data.py` first.

### 2. Train and evaluate the three approaches
```bash
python -m src.models.baseline      # TF-IDF + Logistic Regression / Linear SVM
python -m src.models.prompter      # FLAN-T5 zero-, one- and few-shot prompting
python -m src.models.finetuner     # DistilBERT + LoRA (GPU recommended)
python scripts/compare_all_methods.py
```

### 3. Robustness and safety
```bash
python scripts/create_stress_tests.py
python -m src.evaluation.robustness
python -m src.evaluation.safety
```

### 4. Search
```bash
python search_engine/build_index.py
python search_engine/search.py "great acting but a weak plot" --k 5
python search_engine/eval.py       # prints MRR@5 and nDCG@5
```

A prebuilt index is included in `search_engine/index/`, so you can skip `build_index.py`.

### 5. Demo (needs the trained models from step 2)
```bash
uvicorn api.main:app --reload
streamlit run streamlit_app/app.py
```

---

## Key Takeaways

* Prompt engineering can be competitive with classical ML for certain tasks
* Strong baselines remain essential for honest evaluation
* LoRA enables efficient LLM fine-tuning under resource constraints
* Reproducibility and logging are as important as model accuracy

---

## Future Work

* Larger-scale retrieval-augmented generation (RAG)
* Better calibration and uncertainty estimation
* Dataset shift and robustness benchmarking
* Automated prompt search