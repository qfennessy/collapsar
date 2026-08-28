"""Figures.

The deliverable is figure 1: the two arms on one axis. Everything else supports
it. Plots read from `runs/*/metrics.jsonl`, so you can regenerate figures without
touching a GPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

ARM_STYLE = {
    "replace": {"color": "#c0392b", "marker": "o", "label": "replace"},
    "accumulate": {"color": "#2471a3", "marker": "s", "label": "accumulate"},
}

HEADLINE = [
    ("unique_tokens", "unique tokens", "down = vocabulary shrinking"),
    ("ttr", "type-token ratio", "down = vocabulary shrinking"),
    ("self_bleu", "self-BLEU", "up = samples converging"),
    ("ppl_heldout_real", "perplexity on held-out real text", "up = forgetting the world"),
    ("ppl_under_gen0", "output perplexity under gen-0 model", "down = output getting blander"),
    ("unigram_entropy_bits", "unigram entropy (bits)", "down = mass piling onto few words"),
]


def _load(run_dirs: list[Path]) -> dict[str, list[dict]]:
    series: dict[str, list[dict]] = {}
    baseline: list[dict] = []
    for run_dir in run_dirs:
        path = Path(run_dir) / "metrics.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.open() if line.strip()]
        for row in rows:
            if row.get("arm") == "real":
                baseline.append(row)
            else:
                series.setdefault(row["arm"], []).append(row)
    for arm in series:
        series[arm].sort(key=lambda r: r["generation"])
    if baseline:
        series["real"] = baseline[:1]
    return series


def plot_headline(run_dirs: list[Path], out_path: Path) -> Path:
    """Figure 1. Six panels, two arms, one axis each. If the replace curve does
    not separate from the accumulate curve, the experiment did not run."""
    series = _load(run_dirs)
    real = series.pop("real", [None])[0]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, (key, title, direction) in zip(axes.flat, HEADLINE, strict=False):
        for arm, rows in series.items():
            xs = [r["generation"] for r in rows if r.get(key) is not None]
            ys = [r[key] for r in rows if r.get(key) is not None]
            if not xs:
                continue
            style = ARM_STYLE.get(arm, {"color": "gray", "marker": "^", "label": arm})
            ax.plot(
                xs, ys, lw=2,
                marker=style["marker"], color=style["color"], label=style["label"],
            )
        if real is not None and real.get(key) is not None:
            ax.axhline(real[key], ls="--", lw=1.2, color="#555", label="real data")
        ax.set_title(f"{title}\n{direction}", fontsize=11)
        ax.set_xlabel("generation")
        # Generations are integers, and matplotlib's offset notation ("+1.003e3")
        # hides the absolute scale on the perplexity panels.
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(loc="best", fontsize=9)
    fig.suptitle("Recursive training at 270M: replace vs accumulate", fontsize=14)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_zipf(run_dir: Path, generations: list[int], out_path: Path, budget: int = 200_000) -> Path:
    """Rank-frequency on log-log, one line per generation.

    A healthy corpus is close to straight. Under collapse the tail peels down off
    the line, one generation at a time. This is the picture of the mechanism.
    """
    from .data import read_jsonl
    from .metrics import word_counts

    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.cm.viridis
    for i, gen in enumerate(generations):
        path = Path(run_dir) / f"gen{gen:02d}" / "samples.jsonl"
        if not path.exists():
            continue
        counts = word_counts(read_jsonl(path), budget)
        freqs = np.array(sorted(counts.values(), reverse=True))
        ranks = np.arange(1, len(freqs) + 1)
        color = cmap(i / max(len(generations) - 1, 1))
        ax.loglog(ranks, freqs, lw=1.6, color=color, label=f"gen {gen}")
    ax.set_xlabel("rank")
    ax.set_ylabel("frequency")
    ax.set_title(f"Zipf, {Path(run_dir).name}: the tail peels off")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, which="both")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_embedding_frames(run_dir: Path, generations: list[int], out_path: Path) -> Path:
    """Six frames on shared axes. The cloud contracts to a dot, or it does not."""
    emb_dir = Path(run_dir) / "embeddings"
    frames = [(g, emb_dir / f"gen{g:02d}.npy") for g in generations]
    frames = [(g, p) for g, p in frames if p.exists()]
    if not frames:
        raise FileNotFoundError(f"no embedding coords in {emb_dir}; run `collapsar embed` first")

    allc = np.vstack([np.load(p) for _, p in frames])
    pad = 0.05 * (allc.max(axis=0) - allc.min(axis=0))
    lo, hi = allc.min(axis=0) - pad, allc.max(axis=0) + pad

    n = len(frames)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows), squeeze=False)
    for ax, (gen, path) in zip(axes.flat, frames, strict=False):
        coords = np.load(path)
        ax.scatter(coords[:, 0], coords[:, 1], s=5, alpha=0.35, color="#1f4e79")
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_title(f"generation {gen}  (n={len(coords)})")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(frames) :]:
        ax.axis("off")
    fig.suptitle(f"Sample diversity, {Path(run_dir).name} — shared axes across all frames")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_temperature_sweep(run_dirs: list[Path], out_path: Path, key: str = "ttr") -> Path:
    """Second axis: how fast collapse happens as a function of sampling
    temperature. One line per temperature, all on the replace arm."""
    fig, ax = plt.subplots(figsize=(8, 6))
    cmap = plt.cm.plasma
    entries = []
    for run_dir in run_dirs:
        cfg_path = Path(run_dir) / "config.yaml"
        mpath = Path(run_dir) / "metrics.jsonl"
        if not (cfg_path.exists() and mpath.exists()):
            continue
        import yaml

        temp = yaml.safe_load(cfg_path.read_text())["sample"]["temperature"]
        rows = [json.loads(x) for x in mpath.open() if x.strip()]
        rows = sorted([r for r in rows if r.get("arm") != "real"], key=lambda r: r["generation"])
        entries.append((temp, rows))
    entries.sort(key=lambda e: e[0])
    for i, (temp, rows) in enumerate(entries):
        xs = [r["generation"] for r in rows if r.get(key) is not None]
        ys = [r[key] for r in rows if r.get(key) is not None]
        color = cmap(i / max(len(entries) - 1, 1))
        ax.plot(xs, ys, marker="o", lw=2, color=color, label=f"T={temp}")
    ax.set_xlabel("generation")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel(key)
    ax.set_title(f"{key} vs generation, by sampling temperature (replace arm)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
