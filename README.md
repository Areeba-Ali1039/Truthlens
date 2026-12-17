# TruthLens - hallucination detection (Roll No. 62)

Predicts whether an AI response contains a hallucination, given the reference text.
Dataset: RAGTruth (MIT licence) https://github.com/ParticleMedia/RAGTruth

## Setup
    python -m venv 62          # virtual environment named with roll number
    62\Scripts\activate        # Windows   (Linux/Mac: source 62/bin/activate)
    pip install -r requirements.txt
Copy response.jsonl and source_info.jsonl from the RAGTruth repo into data/.

## Run, in order
    python src/prepare_data.py     # target, group split 70/15/15, SHA-256 of sealed test file
    python src/baseline.py         # dummy + TF-IDF/feature logistic regression (validation only)
    python src/finetune.py --model distilbert-base-uncased --train_n 4000 --epochs 2
    python src/compare.py          # table + chart of all three on validation data

`python src/finetune.py --smoke` only checks that the code runs (tiny random model, no results).
The sealed test file is not used by any script here; it is opened once in Task 9.
