"""Command line.

Typical 12-hour day:

    collapsar prepare   --config configs/base.yaml
    collapsar calibrate --config configs/base.yaml --steps 250 500 1000 2000
    collapsar run       --config configs/replace.yaml
    collapsar run       --config configs/accumulate.yaml
    collapsar embed     --config configs/replace.yaml
    collapsar figures   --runs runs/replace runs/accumulate
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .config import RunConfig, parse_overrides


def _cfg(args) -> RunConfig:
    return RunConfig.load(args.config, parse_overrides(args.overrides))


def cmd_prepare(args) -> None:
    from .loop import prepare

    cfg = _cfg(args)
    Path(cfg.base_dir).mkdir(parents=True, exist_ok=True)
    cfg.save(Path(cfg.base_dir) / "config.yaml")
    prepare(cfg, force=args.force)


def cmd_run(args) -> None:
    from .loop import run_arm

    cfg = _cfg(args)
    print(f"arm={cfg.arm}  generations={cfg.generations}  fingerprint={cfg.fingerprint()}")
    run_arm(cfg, resume=not args.no_resume)


def cmd_check(args) -> None:
    """Cheap pre-flight. Run this before you burn GPU hours."""
    from .data import verify_disjoint

    cfg = _cfg(args)
    problems = []

    paths = {n: cfg.corpus_dir / f"{n}.jsonl" for n in ("seed", "prompts", "heldout")}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        problems.append(f"missing corpus files: {missing} — run `collapsar prepare`")
    else:
        verify_disjoint(paths)
        print("corpus: three slices, no leak")

    if cfg.sample.temperature != 1.0:
        problems.append(
            f"sample.temperature={cfg.sample.temperature}. Below 1.0 truncates the tail "
            "directly, which is the collapse mechanism itself. Only do this in the "
            "deliberate temperature sweep."
        )
    if cfg.sample.top_p != 1.0 or cfg.sample.top_k not in (-1, 0):
        problems.append(
            f"top_p={cfg.sample.top_p} top_k={cfg.sample.top_k}. Any truncation makes the "
            "main run measure your decoder, not recursive training."
        )
    try:
        import vllm  # noqa: F401

        print("sampler: vllm available")
    except Exception:
        print("sampler: vllm NOT available, falling back to slow HF generate")

    try:
        import torch

        print(f"torch {torch.__version__}, cuda={torch.cuda.is_available()}")
    except Exception as exc:
        problems.append(f"torch not importable: {exc}")

    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print("\npre-flight clean")


def cmd_calibrate(args) -> None:
    """Find the training step count before committing twelve hours to it.

    Under-train and nothing drifts, so both curves are flat and you learn
    nothing. Over-train and you collapse in a single step, so there are no
    dynamics to look at. Run generation 1 of the replace arm at several step
    counts and pick the one that moves the metrics a visible but not fatal
    amount.
    """
    cfg = _cfg(args)
    results = []
    for steps in args.steps:
        name = f"_calib_steps{steps}"
        argv = [
            sys.executable, "-m", "collapsar.cli", "run",
            "--config", args.config,
            "--set", f"name={name}", "arm=replace", "generations=1",
            f"train.steps={steps}",
            f"sample.n_samples={args.n_samples}",
            *args.overrides,
        ]
        print(f"\n########## calibrate: {steps} steps ##########")
        subprocess.run(argv, check=True)
        metrics = Path(cfg.out_root) / name / "gen01" / "metrics.json"
        if metrics.exists():
            row = json.loads(metrics.read_text())
            row["train_steps"] = steps
            results.append(row)
        if args.clean:
            shutil.rmtree(Path(cfg.out_root) / name, ignore_errors=True)

    out = Path(cfg.out_root) / "calibration.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\ncalibration -> {out}\n")

    def line(label, row):
        print(
            f"{label:>8} {row.get('ttr', 0):>10.5f} {row.get('unique_tokens', 0):>8} "
            f"{row.get('self_bleu', 0):>10.3f} {row.get('ppl_heldout_real', 0):>10.3f}"
        )

    print(f"{'steps':>8} {'ttr':>10} {'uniq':>8} {'selfBLEU':>10} {'ppl_real':>10}")
    gen0 = cfg.gen0_dir / "metrics.json"
    if gen0.exists():
        # The row every calibration point is measured against. Lexical metrics use
        # a fixed TOKEN budget, so a smaller sample count here stays comparable as
        # long as `budget_met` is true.
        line("gen0", json.loads(gen0.read_text()))
        print(f"{'':>8} {'-' * 42}")
    for row in results:
        line(str(row["train_steps"]), row)
    print(
        "\nPick the step count where generation 1 has moved off the gen0 row but has not "
        "flattened — roughly a few percent off on TTR, not half. Then use that number for "
        "every generation in both arms."
    )


def cmd_embed(args) -> None:
    from .embed import build_embedding_frames

    cfg = _cfg(args)
    gens = list(range(0, cfg.generations + 1))
    stats = build_embedding_frames(
        cfg.run_dir, gens, cfg.metrics.embed_model, cfg.metrics.embed_samples,
        cfg.metrics.projection,
    )
    print(json.dumps(stats, indent=2))


def cmd_figures(args) -> None:
    from .plots import plot_embedding_frames, plot_headline, plot_temperature_sweep, plot_zipf

    runs = [Path(r) for r in args.runs]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(plot_headline(runs, out_dir / "fig1_headline.png"))
    for run in runs:
        gens = sorted(
            int(p.name[3:]) for p in run.glob("gen*") if (p / "samples.jsonl").exists()
        )
        if not gens:
            continue
        try:
            print(plot_zipf(run, gens, out_dir / f"zipf_{run.name}.png", cfg_budget(args)))
        except Exception as exc:
            print(f"zipf skipped for {run}: {exc}")
        try:
            print(plot_embedding_frames(run, gens, out_dir / f"embed_{run.name}.png"))
        except FileNotFoundError as exc:
            print(f"embedding frames skipped for {run}: {exc}")
    if args.sweep:
        sweep_runs = [Path(r) for r in args.sweep]
        print(plot_temperature_sweep(sweep_runs, out_dir / "fig2_temperature.png"))


def cfg_budget(args) -> int:
    return args.token_budget


def cmd_report(args) -> None:
    """Dump the metric table as markdown, for pasting into the writeup."""
    rows = []
    seen_real = False
    for run in args.runs:
        path = Path(run) / "metrics.jsonl"
        if not path.exists():
            continue
        for line in path.open():
            if not line.strip():
                continue
            row = json.loads(line)
            # Every arm carries its own copy of the real-data baseline; show it once.
            if row.get("arm") == "real":
                if seen_real:
                    continue
                seen_real = True
            rows.append(row)
    cols = [
        "arm", "generation", "unique_tokens", "ttr", "self_bleu",
        "ppl_heldout_real", "ppl_under_gen0", "zipf_slope", "unigram_entropy_bits",
    ]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    for row in sorted(rows, key=lambda r: (r.get("arm", ""), r.get("generation", 0))):
        print("| " + " | ".join(_fmt(row.get(c)) for c in cols) + " |")


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser(prog="collapsar", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--config", required=True)
        p.add_argument("--set", nargs="*", default=[], dest="overrides",
                       help="dotted overrides, e.g. train.steps=500 sample.temperature=0.7")

    p = sub.add_parser("prepare", help="cut corpus, freeze prompts, train generation 0")
    add_common(p)
    p.add_argument("--force", action="store_true", help="retrain generation 0 from scratch")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("check", help="pre-flight: leak check and sampling-knob audit")
    add_common(p)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("run", help="run one arm end to end")
    add_common(p)
    p.add_argument("--no-resume", action="store_true", help="redo stages even if outputs exist")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("calibrate", help="pick train.steps on generation 1 before committing")
    add_common(p)
    p.add_argument("--steps", type=int, nargs="+", default=[125, 250, 500, 1000])
    p.add_argument("--n-samples", type=int, default=1500, dest="n_samples")
    p.add_argument("--clean", action="store_true", help="delete calibration run dirs afterwards")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("embed", help="embed samples and project to 2D on shared axes")
    add_common(p)
    p.set_defaults(func=cmd_embed)

    p = sub.add_parser("figures", help="render all figures from metrics on disk")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default="figures")
    p.add_argument("--sweep", nargs="*", default=None, help="run dirs for the temperature sweep")
    p.add_argument("--token-budget", type=int, default=200_000)
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("report", help="markdown table of every metric row")
    p.add_argument("--runs", nargs="+", required=True)
    p.set_defaults(func=cmd_report)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
