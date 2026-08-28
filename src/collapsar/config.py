"""Run configuration.

One YAML file per run. The two arms of the experiment must differ in exactly one
field (`arm`), so everything else lives here and is copied verbatim into the run
directory as provenance. If you change a hyperparameter mid-experiment, the two
curves stop being comparable and the whole thing is worthless.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

Arm = Literal["replace", "accumulate"]
Init = Literal["base", "previous"]


@dataclass
class DataConfig:
    dataset: str = "roneneldan/TinyStories"
    # Three disjoint slices. seed = real training corpus, prompts = prefixes we
    # sample from, heldout = never touches any training arm (leak-checked).
    seed_size: int = 40_000
    prompt_size: int = 5_000
    heldout_size: int = 2_000
    prompt_tokens: int = 12
    min_story_chars: int = 200
    seed: int = 0
    streaming: bool = True
    """Stream rows instead of downloading the whole dataset. We only ever keep a
    bounded number of stories, and TinyStories is several GB, so streaming saves
    a long download on an ephemeral GPU box. Set False if the box has a warm
    HuggingFace cache already."""


@dataclass
class SampleConfig:
    """Sampling knobs.

    temperature < 1.0 or any top-k/top-p truncation cuts the tail directly, which
    IS the collapse mechanism. Truncating means you measure your own decoding
    setting, not recursive training. Keep 1.0 / no truncation for the main run and
    move temperature only in the deliberate sweep.
    """

    n_samples: int = 5_000
    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int = 0
    backend: Literal["auto", "vllm", "hf"] = "auto"
    hf_batch_size: int = 64  # only used by the HF fallback
    gpu_memory_utilization: float = 0.85  # vLLM


@dataclass
class TrainConfig:
    """Fixed compute per generation, deliberately.

    Both arms get the same number of optimizer steps over the same number of
    tokens. The accumulate arm has a bigger pool, so it sees each example fewer
    times; that is the point, not a bug. Equal compute is what makes the two
    curves comparable.
    """

    base_model: str = "google/gemma-3-270m"
    init: Init = "base"  # fresh base model each generation; see docs/DESIGN.md
    steps: int = 1_000
    seq_len: int = 512
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 2e-5
    warmup_steps: int = 50
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    seed: int = 0
    save_optimizer: bool = False


@dataclass
class MetricsConfig:
    token_budget: int = 200_000  # TTR and unique-token counts are length-sensitive
    self_bleu_samples: int = 400
    self_bleu_refs: int = 20
    ppl_max_texts: int = 1_000
    embed_samples: int = 1_000
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    projection: Literal["umap", "pca"] = "pca"
    zipf_rank_lo: int = 10
    zipf_rank_hi: int = 10_000


@dataclass
class RunConfig:
    name: str = "main"
    arm: Arm = "replace"
    generations: int = 6
    out_root: str = "runs"
    base_dir: str = "runs/_base"
    """Shared corpus and generation-0 model. Both arms must start from the same
    M0 or the two curves have different origins and cannot be compared."""

    real_fraction: float = 0.0
    """Extra real data mixed into each generation's training pool, on top of the
    arm's own rule. 0.0 for both main arms. Non-zero is the real-data-fraction
    sweep: how little real data holds the line."""

    data: DataConfig = field(default_factory=DataConfig)
    sample: SampleConfig = field(default_factory=SampleConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)

    # ---- io -------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> RunConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        if overrides:
            raw = _deep_merge(raw, overrides)
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RunConfig:
        sub = {
            "data": DataConfig,
            "sample": SampleConfig,
            "train": TrainConfig,
            "metrics": MetricsConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key in sub:
                kwargs[key] = sub[key](**value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    # ---- paths ----------------------------------------------------------

    @property
    def run_dir(self) -> Path:
        return Path(self.out_root) / self.name

    def gen_dir(self, generation: int) -> Path:
        return self.run_dir / f"gen{generation:02d}"

    @property
    def corpus_dir(self) -> Path:
        return Path(self.base_dir) / "corpus"

    @property
    def gen0_dir(self) -> Path:
        return Path(self.base_dir) / "gen00"

    def fingerprint(self) -> str:
        """Hash of everything except `name`. Two runs that differ only in `arm`
        should differ here; two runs that should be identical must match."""
        payload = self.to_dict()
        payload.pop("name")
        blob = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """Turn `--set train.steps=500 sample.temperature=0.7` into a nested dict."""
    out: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"override must be key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out
