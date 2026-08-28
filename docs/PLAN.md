# The 12-hour plan

Created 2026-08-28. Last edited 2026-08-28.

Twelve hours, one GPU box. The times assume an A100; on a T4 roughly double the
sampling and training blocks and drop to four generations per arm.

The rule for the day: **the deliverable is two curves on one axis.** Anything
that does not move that forward is optional.

## Hour 0 to 1 — box and pre-flight

```bash
./scripts/setup_gpu.sh
huggingface-cli login          # Gemma 3 is gated; do this BEFORE the meter runs
source .venv/bin/activate
collapsar check --config configs/base.yaml
```

`check` verifies the three corpus slices do not overlap, confirms temperature is
still 1.0 with no truncation, and tells you whether vLLM loaded. If vLLM is
missing, fix it now — the HF fallback sampler is roughly an order of magnitude
slower and will not fit in the day.

## Hour 1 to 2 — corpus and generation 0

```bash
collapsar prepare --config configs/base.yaml
```

Cuts the corpus, freezes the prompt bank, fine-tunes M0 on 40k real TinyStories,
samples its 5,000 completions, and computes the real-data baseline. Both arms
share all of it.

Before moving on, read twenty of `runs/_base/gen00/samples.jsonl` by eye. They
should look like TinyStories. If they look like generic web text, M0 is
under-trained and every generation after it is built on sand.

## Hour 2 to 3 — calibrate, and do not skip this

```bash
./scripts/calibrate.sh
```

This is the single decision most likely to waste the day. Under-train each round
and nothing drifts, so both curves are flat and there is nothing to look at.
Over-train and the replace arm collapses in one step, so there are no dynamics
either.

Runs generation 1 of the replace arm at 125, 250, 500 and 1000 steps and prints
the metrics side by side. Pick the step count where generation 1 has clearly
moved off generation 0 but has not flattened — as a rough target, type-token
ratio down a few percent, not down by half. Use that number for every generation
in both arms.

Watch the `epochs_over_pool` number in each training round's output as well. The
replace arm's pool is only 1,400-2,500 packed blocks, so step counts add up fast:
500 steps is about 3-6 epochs over it, 1,000 steps is 6-12. Above roughly four
epochs the arm memorises its pool rather than drifting, and training prints a
warning. If every step count in the grid trips that warning, raise
`sample.n_samples` instead of lowering steps further.

## Hour 3 to 9 — the main run

```bash
STEPS=<calibrated> ./scripts/run_all.sh
```

Roughly 25 to 40 minutes per generation on an A100: train, sample 5,000, score.
Twelve generations across both arms. Runs unattended and resumes if it dies.

Do not sit and watch it. Use the time for the writeup skeleton and the figure
captions. Check in every couple of hours:

```bash
collapsar report --runs runs/replace runs/accumulate
```

**Budget checkpoint at hour 7.** If fewer than four generations per arm are done,
stop at four. Four generations of both arms beats six of one.

## Hour 9 to 10 — figures

`run_all.sh` does this at the end, but rerun it any time from metrics on disk, no
GPU needed:

```bash
collapsar embed   --config configs/base.yaml --set name=replace arm=replace
collapsar figures --runs runs/replace runs/accumulate --out figures
```

Then do the thing no metric does: put generation 1 and generation 5 of the
replace arm side by side and read them. Watching every character in the world
converge on two names is more convincing than any number in the table.

## Hour 10 to 11 — writeup

Two curves, the Zipf plot, the six embedding frames, the sample excerpts, and the
metrics table. State the training-step count, the sampling settings, and the
fixed token budget, because all three are load-bearing.

## Hour 11 to 12 — only if everything above is done

The temperature sweep:

```bash
./scripts/sweep_temperature.sh
```

Four temperatures, four generations, the replace arm only, reusing the same M0.
The result — collapse rate as a function of sampling temperature — is clean and
cheap, but it is a bonus. Do not start it before the main figure exists.

The real-data-fraction sweep is the other bonus axis and is not wired up as a
script. `real_fraction` in the config mixes a percentage of real data into every
generation's pool, so `--set name=frac05 arm=replace real_fraction=0.05` is a
complete sweep point. How little real data holds the line is an open question
with practical stakes.

## What will bite you

| symptom | cause | what to do |
|---|---|---|
| both curves flat | under-trained per round | raise `train.steps`, recalibrate |
| replace arm dead at generation 1 | over-trained per round | lower `train.steps` |
| `epochs_over_pool` warning fires | pool too small for the step count | lower `train.steps` or raise `sample.n_samples` |
| collapse in both arms, immediately | temperature or top-p truncation | run `collapsar check` |
| unique-token counts jumping around | token budget not met | check `budget_met` in metrics |
| OOM after the first sample round | vLLM memory not released | stages must be subprocesses |
| perplexity on real data suspiciously low | held-out leak | run `collapsar check` |
