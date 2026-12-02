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
