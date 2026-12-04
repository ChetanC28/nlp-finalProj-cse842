# nlp-finalProj-cse842

Semantic change across multiple time periods (SemEval-2027 Task 3, Subtasks 1 and 2), using XL-LEXEME embeddings with temporal trajectory smoothing.

## Dataset

Synthetic English diachronic dataset of Saponara et al. (2026): https://doi.org/10.5281/zenodo.21703081

Extract it into `NLP Dataset/` (gitignored) so it contains `generated_sentences/` and `metadata/`.

## Setup

Requires Python 3.11 (`brew install python@3.11` on macOS).

```bash
./setup.sh                  # creates .venv and installs pinned versions
source .venv/bin/activate   # run this in every new terminal
```

## Embeddings and Fine-tuned Model

Precomputed embeddings: https://drive.google.com/drive/folders/1Mg6vz8DsbIsoXwDlQ-i2v-Dx8KhNonk0?usp=drive_link

Fine-tuned model: https://drive.google.com/drive/folders/1UzeLvdPxFRf77QzXoKfp3JWBx5jO1kXQ?usp=drive_link

Place the embeddings in `cache/` and the fine-tuned model in `models/xl-lexeme-ft/`.

## Subtask 1

```bash
python -m src.subtask1
python -m src.subtask1 --finetuned
```

Use `--both` to run both models and `--final-test` for test results.
Use `--data-dir` if the embeddings are stored elsewhere.

## Subtask 2

```bash
python -m src.subtask2
python -m src.subtask2 --finetuned
```

Use `--finetuned` to run on the fine-tuned vectors (run `python -m src.embed` first as a baseline needs to be established).
Run from the repo root.
