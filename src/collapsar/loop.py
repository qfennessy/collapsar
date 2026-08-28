"""The generational driver.

Structure of a run:

  runs/_base/corpus/{seed,prompts,heldout}.jsonl   cut once, shared by both arms
  runs/_base/prompts.jsonl                         frozen prompt bank
  runs/_base/gen00/{model,samples.jsonl}           M0, shared by both arms
  runs/<arm>/gen01..genNN/{model,samples.jsonl,metrics.json}
  runs/<arm>/metrics.jsonl                         one row per generation

Both arms start from the same M0 on purpose. Different origins would make the
two curves incomparable, and it halves the compute.

Every stage runs as a subprocess. vLLM does not reliably return its GPU memory
inside a live process, and training right after sampling in the same process will
OOM. The subprocess boundary is also what makes `--resume` trivial: a stage is
done if its output file exists.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .config import RunConfig
from .data import build_corpus, make_prompts, read_jsonl, verify_disjoint


def run_stage(argv: list[str], label: str) -> dict:
    print(f"\n=== {label} ===", flush=True)
    print("$ " + " ".join(argv), flush=True)
    proc = subprocess.run(argv, capture_output=False)
    if proc.returncode != 0:
        raise RuntimeError(f"stage failed: {label} (exit {proc.returncode})")
    return {}


def prepare(cfg: RunConfig, force: bool = False) -> None:
    """Cut the corpus, freeze the prompt bank, train M0. Shared by both arms, so
    run it once before launching either."""
    from transformers import AutoTokenizer

    base = Path(cfg.base_dir)
    base.mkdir(parents=True, exist_ok=True)

    paths = build_corpus(cfg.data, cfg.corpus_dir)
    verify_disjoint(paths)
    print(f"corpus ready: {', '.join(f'{k}={p}' for k, p in paths.items())}")

    tok = AutoTokenizer.from_pretrained(cfg.train.base_model)
    prompts_path = base / "prompts.jsonl"
    prompts = make_prompts(cfg.data, paths["prompts"], prompts_path, tok)
    print(f"prompt bank: {len(prompts)} frozen prompts -> {prompts_path}")

    gen0_model = cfg.gen0_dir / "model"
    if force and cfg.gen0_dir.exists():
        shutil.rmtree(cfg.gen0_dir)
    if not (gen0_model / "config.json").exists():
        run_stage(
            [
                sys.executable, "-m", "collapsar.train",
                "--config", str(base / "config.yaml"),
                "--texts", str(paths["seed"]),
                "--init", cfg.train.base_model,
                "--out", str(gen0_model),
                "--generation", "0",
            ],
            "generation 0: fine-tune base model on real TinyStories",
        )
    else:
        print(f"generation 0 model already at {gen0_model}, reusing")

    gen0_samples = cfg.gen0_dir / "samples.jsonl"
    if not gen0_samples.exists():
        run_stage(
            [
                sys.executable, "-m", "collapsar.generate",
                "--config", str(base / "config.yaml"),
                "--model", str(gen0_model),
                "--prompts", str(prompts_path),
                "--out", str(gen0_samples),
            ],
            "generation 0: sample the seed synthetic corpus",
        )
    else:
        print(f"generation 0 samples already at {gen0_samples}, reusing")

    # The real-data reference line for every diversity plot. No model needed, so
    # compute it here once rather than per arm.
    baseline_path = cfg.gen0_dir / "real_baseline.json"
    if not baseline_path.exists():
        from .metrics import real_data_baseline

        baseline = real_data_baseline(cfg, read_jsonl(paths["seed"]))
        baseline_path.write_text(json.dumps(baseline, indent=2))
        print(f"real-data baseline -> {baseline_path}")


def build_pool(cfg: RunConfig, generation: int) -> Path:
    """Write this generation's training pool and return its path.

    replace     generation n trains on generation n-1's output and nothing else.
                Sampling noise from the previous round becomes ground truth, with
                no correction anywhere. This is the doom arm.
    accumulate  generation n trains on the original real corpus plus every
                synthetic batch produced so far. The real data keeps pulling the
                distribution back, so degradation should bound out.
    """
    pool_path = cfg.gen_dir(generation) / "pool.jsonl"
    pool_path.parent.mkdir(parents=True, exist_ok=True)

    def synth(gen: int) -> Path:
        return (cfg.gen0_dir if gen == 0 else cfg.gen_dir(gen)) / "samples.jsonl"

    texts: list[str] = []
    provenance: dict[str, int] = {}

    if cfg.arm == "replace":
        src = synth(generation - 1)
        texts = read_jsonl(src)
        provenance[f"synthetic_gen{generation - 1:02d}"] = len(texts)
    elif cfg.arm == "accumulate":
        real = read_jsonl(cfg.corpus_dir / "seed.jsonl")
        texts.extend(real)
        provenance["real_seed"] = len(real)
        for gen in range(0, generation):
            batch = read_jsonl(synth(gen))
            texts.extend(batch)
            provenance[f"synthetic_gen{gen:02d}"] = len(batch)
    else:
        raise ValueError(f"unknown arm {cfg.arm!r}")

    if cfg.real_fraction > 0:
        import random

        real = read_jsonl(cfg.corpus_dir / "seed.jsonl")
        n = min(len(real), int(round(cfg.real_fraction * len(texts))))
        extra = random.Random(cfg.data.seed + generation).sample(real, n)
        texts.extend(extra)
        provenance["real_topup"] = n

    with pool_path.open("w") as fh:
        for text in texts:
            fh.write(json.dumps({"text": text}) + "\n")
    (pool_path.parent / "pool_provenance.json").write_text(
        json.dumps({"total": len(texts), **provenance}, indent=2)
    )
    print(f"generation {generation} pool: {len(texts)} texts {provenance}")
    return pool_path


def run_arm(cfg: RunConfig, resume: bool = True) -> None:
    base = Path(cfg.base_dir)
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    cfg.save(cfg.run_dir / "config.yaml")
    config_path = str(cfg.run_dir / "config.yaml")
    gen0_model = str(cfg.gen0_dir / "model")
    prompts_path = str(base / "prompts.jsonl")
    heldout = str(cfg.corpus_dir / "heldout.jsonl")

    if not Path(gen0_model, "config.json").exists():
        raise RuntimeError(
            f"no generation-0 model at {gen0_model}. Run `collapsar prepare` first — "
            "both arms must start from the same M0."
        )

    _link_gen0(cfg)
    _seed_gen0_metrics(cfg, config_path, gen0_model, heldout)

    started = time.time()
    for gen in range(1, cfg.generations + 1):
        gen_dir = cfg.gen_dir(gen)
        gen_dir.mkdir(parents=True, exist_ok=True)
        model_dir = gen_dir / "model"
        samples = gen_dir / "samples.jsonl"
        metrics = gen_dir / "metrics.json"

        pool = build_pool(cfg, gen)

        if not (resume and (model_dir / "config.json").exists()):
            init = cfg.train.base_model if cfg.train.init == "base" else str(
                (cfg.gen0_dir if gen == 1 else cfg.gen_dir(gen - 1)) / "model"
            )
            run_stage(
                [
                    sys.executable, "-m", "collapsar.train",
                    "--config", config_path,
                    "--texts", str(pool),
                    "--init", init,
                    "--out", str(model_dir),
                    "--generation", str(gen),
                ],
                f"[{cfg.arm}] generation {gen}: fine-tune",
            )

        if not (resume and samples.exists()):
            run_stage(
                [
                    sys.executable, "-m", "collapsar.generate",
                    "--config", config_path,
                    "--model", str(model_dir),
                    "--prompts", prompts_path,
                    "--out", str(samples),
                ],
                f"[{cfg.arm}] generation {gen}: sample",
            )

        if not (resume and metrics.exists()):
            run_stage(
                [
                    sys.executable, "-m", "collapsar.metrics",
                    "--config", config_path,
                    "--samples", str(samples),
                    "--heldout", heldout,
                    "--model", str(model_dir),
                    "--gen0-model", gen0_model,
                    "--generation", str(gen),
                    "--out", str(metrics),
                ],
                f"[{cfg.arm}] generation {gen}: metrics",
            )

        elapsed = (time.time() - started) / 60
        print(f"\n--- {cfg.arm} generation {gen}/{cfg.generations} done, {elapsed:.1f} min in ---")

    print(f"\nrun complete: {cfg.run_dir}")


def _link_gen0(cfg: RunConfig) -> None:
    """Expose the shared generation-0 directory inside this arm's run dir.

    M0 is shared by both arms, so it physically lives in `runs/_base/gen00`. But
    every downstream tool (zipf plots, embedding frames, the figure code) globs
    `<run>/gen*`, and the curves need their origin point. A link keeps one copy on
    disk and a uniform layout to read.
    """
    link = cfg.run_dir / "gen00"
    if link.exists() or link.is_symlink():
        return
    target = cfg.gen0_dir.resolve()
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        # Filesystems without symlinks: copy the samples, skip the weights.
        link.mkdir(parents=True, exist_ok=True)
        shutil.copy2(target / "samples.jsonl", link / "samples.jsonl")
        if (target / "metrics.json").exists():
            shutil.copy2(target / "metrics.json", link / "metrics.json")


def _seed_gen0_metrics(cfg: RunConfig, config_path: str, gen0_model: str, heldout: str) -> None:
    """Copy generation 0's metrics (and the real-data baseline) into this arm's
    metrics.jsonl so both curves share an origin point and a reference line."""
    dest = cfg.run_dir / "metrics.jsonl"
    if dest.exists():
        return
    shared = cfg.gen0_dir / "metrics.json"
    if not shared.exists():
        run_stage(
            [
                sys.executable, "-m", "collapsar.metrics",
                "--config", config_path,
                "--samples", str(cfg.gen0_dir / "samples.jsonl"),
                "--heldout", heldout,
                "--model", gen0_model,
                "--gen0-model", gen0_model,
                "--generation", "0",
                "--out", str(shared),
            ],
            "generation 0: metrics (shared by both arms)",
        )
    row = json.loads(shared.read_text())
    row["arm"] = cfg.arm
    with dest.open("a") as fh:
        baseline_path = cfg.gen0_dir / "real_baseline.json"
        if baseline_path.exists():
            fh.write(json.dumps(json.loads(baseline_path.read_text())) + "\n")
        fh.write(json.dumps(row) + "\n")
