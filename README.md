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

Use the embedding caches from `src/embed.py`. Settings are saved in `models/subtask1.json`
and `models/subtask1_ft.json`. From the repo root:

```bash
python -m src.subtask1                # pretrained, dev
python -m src.subtask1 --finetuned    # fine-tuned, dev
python -m src.subtask1 --both         # compare both
```

If the caches are elsewhere, use `--data-dir` and `--ft-data-dir`.
Use a fresh `--output-dir` to save predictions and summaries outside the repository.
`--final-test` reproduces the frozen held-out evaluation without tuning.
See `DECISIONS.md` for the method, scoring convention and results.
