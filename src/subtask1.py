# Subtask 1: discover the senses of a word and track their changes over time.
# Our method: average-linkage clustering, followed by smoothing the sense trajectory for 1b.
# The decisions and results are in DECISIONS.md.
#
# Run from the repo root: python -m src.subtask1
# Use --finetuned for fine-tuned vectors, or --both to compare both sets.
"""Sense induction (1a) and sense dynamics (1b) using frozen holdout settings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.special import rel_entr
from scipy.stats import spearmanr

PERIODS = np.array([1810, 1830, 1850, 1870, 1890, 1910, 1930, 1950, 1970, 1990])
KEYS = ["lemma", "sense_id", "year", "text", "start", "end"]
ROOT = Path(__file__).resolve().parents[1]
MODEL_FILE = "models/subtask1.json"
FT_MODEL_FILE = "models/subtask1_ft.json"
METRIC = ("Local synthetic-label proxy: pooled Spearman of base-2 Jensen-Shannon "
          "distance on observed calendar-adjacent (word,start,end) transitions. "
          "No gap bridging, no zero imputation; not verified against official scorer.")


# --- Step 1: induce senses ---

def induce_senses(vectors, threshold):
    """Average-linkage clustering of occurrences of one word, without labels."""
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim != 2 or not len(x):
        raise ValueError("Expected a nonempty matrix of occurrence vectors")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Nonfinite or zero embedding")
    if len(x) == 1:
        return np.zeros(1, dtype=np.int32)
    distances = np.clip(pdist(x / norms, metric="cosine"), 0, 2)
    return fcluster(linkage(distances, method="average"), t=round(float(threshold), 10),
                    criterion="distance").astype(np.int32)


# --- Step 2: estimate sense trajectories and changes ---

def period_distributions(labels, years):
    """Rows are calendar periods; columns are senses. Empty periods stay NaN."""
    years = np.asarray(years)
    if len(labels) != len(years) or not np.isin(years, PERIODS).all():
        raise ValueError("Labels and valid calendar years must be aligned")
    ids, unique = pd.factorize(np.asarray(labels), sort=False)
    if np.any(ids < 0) or not len(ids):
        raise ValueError("Missing sense assignment")
    counts = np.zeros((len(PERIODS), len(unique)), dtype=float)
    np.add.at(counts, (np.searchsorted(PERIODS, years), ids), 1)
    total = counts.sum(axis=1)
    distributions = np.full_like(counts, np.nan)
    distributions[total > 0] = counts[total > 0] / total[total > 0, None]
    return distributions


def smooth(distributions, strength):
    """Gaussian smoothing across observed periods; assignments never change."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Smoothing strength must be finite and nonnegative")
    if strength == 0:
        return distributions.copy()
    observed = np.flatnonzero(np.isfinite(distributions).all(axis=1))
    result = np.full_like(distributions, np.nan)
    if len(observed):
        weights = np.exp(-0.5 * ((observed[:, None] - observed[None, :]) / strength) ** 2)
        weights /= weights.sum(axis=1, keepdims=True)
        result[observed] = weights @ distributions[observed]
    return result


def transition_distances(distributions):
    """One JS distance per adjacent calendar pair; NaN if either period is absent."""
    observed = np.isfinite(distributions).all(axis=1)
    valid = observed[:-1] & observed[1:]
    p, q = distributions[:-1][valid], distributions[1:][valid]
    m = (p + q) / 2
    divergence = (rel_entr(p, m).sum(axis=1) + rel_entr(q, m).sum(axis=1)) / (2 * np.log(2))
    result = np.full(len(PERIODS) - 1, np.nan)
    result[valid] = np.sqrt(np.clip(divergence, 0, 1))
    return result


def predict_baseline(distributions):
    """Change between consecutive observed calendar periods, without smoothing."""
    return transition_distances(distributions)


def predict_temporal(distributions, strength):
    """Smooth the sense distributions, then measure change. Keep the assignments fixed."""
    return transition_distances(smooth(distributions, strength))


def predict(vectors, years, settings):
    """Label-free inference on one word. Returns 1a clusters and 1b distances."""
    labels_1a = induce_senses(vectors, settings["threshold_1a"])
    labels_1b = (labels_1a if settings["threshold_1a"] == settings["threshold_1b"]
                 else induce_senses(vectors, settings["threshold_1b"]))
    distributions = period_distributions(labels_1b, years)
    return {"sense_assignments": labels_1a,
            "period_pairs": list(zip(PERIODS[:-1], PERIODS[1:])),
            "static_distances": predict_baseline(distributions),
            "smoothed_distances": predict_temporal(distributions, settings["sigma"])}


# --- Step 3: evaluate (gold labels are used only here) ---

def evaluate_bcubed(true_senses, predicted_clusters):
    gold, gold_ids = pd.factorize(np.asarray(true_senses), sort=False)
    pred, pred_ids = pd.factorize(np.asarray(predicted_clusters), sort=False)
    if len(gold) != len(pred) or not len(gold) or np.any(gold < 0) or np.any(pred < 0):
        raise ValueError("Invalid labels for BCubed")
    counts = np.zeros((len(pred_ids), len(gold_ids)), dtype=float)
    np.add.at(counts, (pred, gold), 1)
    precision = float((counts ** 2 / counts.sum(axis=1)[:, None]).sum() / len(gold))
    recall = float((counts ** 2 / counts.sum(axis=0)[None, :]).sum() / len(gold))
    return precision, recall, 2 * precision * recall / (precision + recall)


def evaluate_spearman(predicted, gold):
    predicted, gold = np.asarray(predicted, dtype=float), np.asarray(gold, dtype=float)
    if predicted.shape != gold.shape or not np.array_equal(np.isfinite(predicted), np.isfinite(gold)):
        raise ValueError("Prediction and gold transition keys do not match")
    valid = np.isfinite(gold)
    p, g = predicted[valid], gold[valid]
    if len(p) < 2 or np.unique(p).size < 2 or np.unique(g).size < 2:
        return np.nan  # Undefined correlation is not a zero score.
    return float(spearmanr(p, g).statistic)


def configurations(settings):
    """Fixed original baseline, selected clustering, and matched smoothing control."""
    return {"baseline_035": (0.35, 0.0),
            "selected_1a": (settings["threshold_1a"], 0.0),
            "static_1b": (settings["threshold_1b"], 0.0),
            "selected_1b": (settings["threshold_1b"], settings["sigma"])}


def evaluate(df, vectors, words, settings):
    """Macro BCubed over words; pooled Spearman over valid word-period pairs."""
    if len(df) != len(vectors) or vectors.ndim != 2:
        raise ValueError("Embedding / metadata row mismatch")
    positions = df.groupby("lemma", sort=False).indices
    words = list(words)
    missing = sorted(set(words) - set(positions))
    if missing or not words or len(set(words)) != len(words):
        raise ValueError(f'Invalid evaluation word list; unavailable: {missing}')
    configs = configurations(settings)
    word_rows, pair_rows = [], []
    for word in words:
        rows = positions[word]
        years = df.iloc[rows]["year"].to_numpy()
        gold = df.iloc[rows]["sense_id"].to_numpy()
        gold_distances = transition_distances(period_distributions(gold, years))
        # Reuse a clustering when 1a and 1b share a threshold.
        cached = {}
        for role, (threshold, sigma) in configs.items():
            if threshold not in cached:
                labels = induce_senses(vectors[rows], threshold)
                cached[threshold] = (evaluate_bcubed(gold, labels), period_distributions(labels, years),
                                     len(np.unique(labels)))
            (p, r, f), distributions, n_clusters = cached[threshold]
            predicted = predict_temporal(distributions, sigma)
            if not np.array_equal(np.isfinite(predicted), np.isfinite(gold_distances)):
                raise ValueError("Prediction and gold transition keys do not match")
            word_rows.append((word, role, p, r, f, n_clusters))
            for i in np.flatnonzero(np.isfinite(gold_distances)):
                pair_rows.append((word, role, PERIODS[i], PERIODS[i + 1], predicted[i], gold_distances[i]))
    per_word = pd.DataFrame(word_rows, columns=["word", "role", "precision", "recall", "bcubed_f1", "n_clusters"])
    per_pair = pd.DataFrame(pair_rows, columns=["word", "role", "period_start", "period_end", "pred_js_distance", "gold_js_distance"])
    summary = []
    for role, (threshold, sigma) in configs.items():
        w = per_word[per_word.role == role]
        t = per_pair[per_pair.role == role]
        summary.append({"role": role, "threshold": threshold, "sigma": sigma, "words": len(w),
                        "word_period_pairs": len(t), "bcubed_f1": w.bcubed_f1.mean(),
                        "precision": w.precision.mean(), "recall": w.recall.mean(),
                        "mean_clusters": w.n_clusters.mean(),
                        "rho_transition": evaluate_spearman(t.pred_js_distance, t.gold_js_distance)})
    return pd.DataFrame(summary), per_word, per_pair


# --- Step 4: load frozen settings and run dev or test ---

def model_file(finetuned=False):
    return FT_MODEL_FILE if finetuned else MODEL_FILE


def load_settings(finetuned=False, repo=ROOT):
    settings = json.loads((Path(repo) / model_file(finetuned)).read_text())
    if settings["metric"] != METRIC or settings["embeddings"] != ("fine_tuned" if finetuned else "pretrained"):
        raise ValueError("Settings do not match embedding variant or metric")
    for key in ("threshold_1a", "threshold_1b"):
        if not 0 < settings[key] <= 2:
            raise ValueError(f'Invalid {key}')
    return settings


def run_subtask1(df, vectors, split, final_test=False, finetuned=False, settings=None):
    """No tuning or split mutation. Defaults to dev; test is explicit."""
    settings = load_settings(finetuned) if settings is None else settings
    if split.lemma.duplicated().any() or not split.split.isin(["train", "dev", "test"]).all():
        raise ValueError("Invalid word-level split")
    name = "test" if final_test else "dev"
    words = sorted(split.loc[split.split == name, "lemma"])
    return evaluate(df, vectors, words, settings)


def signature(path):
    if path.suffix.lower() == ".csv":
        data = path.read_bytes().replace(b"\r\n", b"\n")
        return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return {"bytes": path.stat().st_size, "sha256": h.hexdigest()}


def find_cache(repo, stem, directory=None):
    directories = [Path(directory)] if directory else [repo.parent, repo / "cache", repo]
    for folder in directories:
        vectors, metadata = folder / f'{stem}.npy', folder / f'{stem}_sentences.parquet'
        if vectors.is_file() and metadata.is_file():
            return vectors, metadata
    raise FileNotFoundError(f'Cannot find {stem}.npy and {stem}_sentences.parquet; specify cache directory')


def verify_inputs(settings, repo, vectors, metadata):
    """Ensure evaluation uses the exact data and splits reviewed before freezing."""
    expected = settings["input_fingerprints"]
    for name, path in [("word_split", repo / "splits/word_split.csv"),
                       ("finetune_split", repo / "splits/finetune_split.csv"),
                       ("vectors", vectors), ("metadata", metadata)]:
        if signature(path) != expected[name]:
            raise ValueError(f'{name} differs from reviewed inputs: {path}. Do not score test until reconciled.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--finetuned", action="store_true")
    group.add_argument("--both", action="store_true")
    p.add_argument("--repo-root", type=Path, default=ROOT)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--ft-data-dir", type=Path)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--final-test", action="store_true", help="Evaluate frozen settings on test, not dev")
    args = p.parse_args()
    repo = args.repo_root.resolve()
    name = "test" if args.final_test else "dev"
    out = (args.output_dir or repo.parent / f'subtask1_clean_{name}').resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Output directory is nonempty: {out}. Use a new directory.')
    variants = [False, True] if args.both else [args.finetuned]
    split = pd.read_csv(repo / "splits/word_split.csv", dtype={"lemma": str})
    all_results = []
    print(METRIC)
    for ft in variants:
        settings = load_settings(ft, repo)
        variant = settings["embeddings"]
        paths = find_cache(repo, "embeddings_ft" if ft else "embeddings",
                           (args.ft_data_dir or args.data_dir) if ft else args.data_dir)
        print(f'Verifying reviewed {variant} inputs...', flush=True)
        verify_inputs(settings, repo, *paths)
        df = pd.read_parquet(paths[1], columns=KEYS)
        vectors = np.load(paths[0], mmap_mode="r", allow_pickle=False)
        summary, words, pairs = run_subtask1(df, vectors, split, args.final_test, ft, settings)
        if not args.final_test:
            tolerances = {"bcubed_f1": 1e-9, "rho_transition": 5e-4}
            for row in summary.itertuples():
                expected = settings["expected_dev"][row.role]
                for metric, atol in tolerances.items():
                    if not np.isclose(getattr(row, metric), expected[metric], atol=atol, rtol=0):
                        raise ValueError(f'Dev reproduction mismatch: {variant}, {row.role}, {metric}')
                if row.words != expected["words"] or row.word_period_pairs != expected["word_period_pairs"]:
                    raise ValueError(f'Dev coverage mismatch: {variant}, {row.role}')
        for table in (summary, words, pairs):
            table.insert(0, "embeddings", variant)
        all_results.append((summary, words, pairs))
    out.mkdir(parents=True, exist_ok=True)
    for i, suffix in enumerate(("comparison", "per_word", "per_transition")):
        pd.concat([r[i] for r in all_results], ignore_index=True).to_csv(out / f'{name}_{suffix}.csv', index=False)
    (out / "run.json").write_text(json.dumps({"split": name, "test_evaluated": args.final_test,
        "metric": METRIC, "implementation": signature(Path(__file__)), "variants": [load_settings(ft, repo) for ft in variants]}, indent=2)+"\n")
    print(pd.concat([r[0] for r in all_results],ignore_index=True).to_string(index=False, float_format=lambda x:f'{x:.6f}'))
    print(f'Outputs: {out}\nTest evaluated: {args.final_test}')


if __name__ == "__main__":
    main()
