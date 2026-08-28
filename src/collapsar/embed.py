"""Embed samples and project them to 2D.

The one rule that makes these frames mean anything: fit the projection ONCE on
the union of every generation, then transform each generation with that same
fitted projection. Fit per generation and each frame gets re-centred and
re-scaled to fill its own axes, so a collapsing cloud looks exactly like a
healthy one. The contraction only shows up on shared axes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def embed_texts(texts: list[str], model_name: str, batch_size: int = 128) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def fit_projection(all_vectors: np.ndarray, method: str = "pca", seed: int = 0):
    if method == "umap":
        try:
            import umap

            return umap.UMAP(n_components=2, random_state=seed, n_neighbors=25, min_dist=0.1).fit(
                all_vectors
            )
        except ImportError:
            method = "pca"
    from sklearn.decomposition import PCA

    return PCA(n_components=2, random_state=seed).fit(all_vectors)


def spread_stats(vectors: np.ndarray) -> dict:
    """Scalar versions of what the picture shows, so the contraction is a number
    as well as a vibe."""
    centroid = vectors.mean(axis=0)
    dists = np.linalg.norm(vectors - centroid, axis=1)
    # Mean pairwise cosine distance on a subsample; vectors are unit-normalised.
    idx = np.random.default_rng(0).choice(len(vectors), size=min(500, len(vectors)), replace=False)
    sub = vectors[idx]
    sims = sub @ sub.T
    n = len(sub)
    off = (sims.sum() - np.trace(sims)) / (n * (n - 1))
    return {
        "embed_mean_dist_to_centroid": float(dists.mean()),
        "embed_dispersion_std": float(dists.std()),
        "embed_mean_pairwise_cosine": float(off),
        "embed_effective_rank": float(_effective_rank(vectors)),
    }


def _effective_rank(vectors: np.ndarray) -> float:
    """exp(entropy of the normalised singular values). Falls as the cloud
    collapses onto fewer directions."""
    centred = vectors - vectors.mean(axis=0)
    sv = np.linalg.svd(centred, compute_uv=False)
    p = sv / sv.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def build_embedding_frames(
    run_dir: Path,
    generations: list[int],
    model_name: str,
    n_per_gen: int,
    method: str = "pca",
) -> dict:
    """Embed n samples per generation, fit one shared projection, write coords."""
    from .data import read_jsonl

    vectors: dict[int, np.ndarray] = {}
    for gen in generations:
        path = run_dir / f"gen{gen:02d}" / "samples.jsonl"
        if not path.exists():
            continue
        texts = read_jsonl(path)[:n_per_gen]
        vectors[gen] = embed_texts(texts, model_name)

    if not vectors:
        return {}

    stacked = np.vstack([vectors[g] for g in sorted(vectors)])
    proj = fit_projection(stacked, method)

    out_dir = run_dir / "embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for gen, vec in sorted(vectors.items()):
        coords = proj.transform(vec)
        np.save(out_dir / f"gen{gen:02d}.npy", coords)
        stats[gen] = spread_stats(vec)
    (out_dir / "spread.json").write_text(json.dumps(stats, indent=2))
    return stats
