# collapsar

What happens to a language model that is trained on the output of a language
model, six times in a row.

Created 2026-08-28. Last edited 2026-08-28.

## The short version

A model that writes text never quite reproduces the distribution it learned. It
samples, and sampling misses rare things. A word that should appear once in
10,000 times shows up zero times in 5,000 samples. Train the next model on that
output and it learns the word does not exist. That model writes even fewer rare
words, and the one after it learns from a thinner vocabulary still.

Nothing in the loop corrects this. Each round's sampling noise becomes the next
round's ground truth, so the errors compound instead of averaging out.

The collapse arrives in two stages. First the rare words quietly disappear, which
you have to measure to see. Then the whole thing contracts onto a few favourite
phrasings, which you do not have to measure at all. By generation five you are
reading the same paragraph over and over with the names swapped.

## The experiment

Two arms, six generations each, identical everything else.

- **replace** — generation n trains only on generation n-1's output. No real data
  after the start. This is the arm that is expected to die.
- **accumulate** — generation n trains on the original real corpus plus every
  synthetic batch produced so far. The real data keeps pulling it back.

The deliverable is those two curves on one axis. One arm running alone is a
reproduction of a known result; the pair is the actual question, because the
open argument in the literature is whether collapse is caused by recursive
training itself or by *throwing the real data away* each round.

Gemma 3 270M, full fine-tuning, TinyStories as the seed corpus. Small enough that
the whole thing runs in an afternoon, legible enough that a human can read the
collapse rather than take a metric's word for it.

## Quick start

On a fresh Linux CUDA box:

```bash
git clone <this repo> && cd collapsar
./scripts/setup_gpu.sh
huggingface-cli login          # Gemma 3 is a gated repo
source .venv/bin/activate

collapsar check --config configs/base.yaml     # leak check + sampling audit
./scripts/calibrate.sh                          # pick train.steps FIRST
STEPS=<what calibration told you> ./scripts/run_all.sh
```

Before renting anything, run the preflight on a laptop. It uses the real Gemma 3
270M and real TinyStories at laptop-sized budgets, so every integration failure —
the gated download, the model class, packing, saving and reloading tied
embeddings, sampling, perplexity — happens on your own time rather than on the
meter. Takes a few minutes:

```bash
collapsar prepare --config configs/preflight.yaml
collapsar run     --config configs/preflight.yaml --set name=pf_replace arm=replace
```

Locally, to check the wiring without downloading Gemma at all:

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]" torch transformers datasets accelerate
pytest -q
collapsar prepare --config configs/smoke.yaml
collapsar run --config configs/smoke.yaml --set name=smoke_replace arm=replace
```

The smoke config uses a tiny random model and 120 samples. It proves the pipeline
is connected. It proves nothing about collapse.

## What gets measured

Every generation, on a fixed sample and token budget:

| metric | direction under collapse | what it means |
|---|---|---|
| unique tokens, type-token ratio | down | the vocabulary is shrinking |
| self-BLEU, distinct-2/3 | up / down | samples are converging on each other |
| perplexity on held-out real text | up | the model is forgetting the world |
| perplexity of its output under the gen-0 model | down | the output is getting blander |
| Zipf slope, unigram entropy | steeper / down | the tail is peeling off |

Plus two pictures. Six embedding frames on shared axes, where the cloud of
samples contracts toward a dot. And a Zipf plot where you watch the tail lift off
the line one generation at a time.

## The knob that will ruin it

Sampling temperature. Anything below 1.0, and any top-k or top-p truncation, cuts
the tail of the distribution directly — which is the collapse mechanism itself,
handed to you for free. Greedy decoding will flatten everything by generation two
and teach you nothing.

The main run is temperature 1.0 with no truncation. `collapsar check` refuses to
pass if that has been changed. Temperature is worth moving only as a deliberate
second experiment (`scripts/sweep_temperature.sh`), where the relationship between
temperature and collapse rate is the result.

## Layout

```
configs/base.yaml            the one config; both arms are overrides of it
src/collapsar/config.py      run config, provenance fingerprint
src/collapsar/data.py        three disjoint corpus slices, leak checks
src/collapsar/generate.py    sampling (vLLM, HF fallback)
src/collapsar/train.py       full fine-tune, one generation
src/collapsar/metrics.py     the measurements
src/collapsar/embed.py       embeddings, shared 2D projection
src/collapsar/plots.py       figures
src/collapsar/loop.py        the generational driver
src/collapsar/cli.py         command line
docs/DESIGN.md               why each decision was made
docs/PLAN.md                 the 12-hour schedule
docs/RUNBOOK.md              what to do when it goes wrong
```

## Prior work

- Shumailov et al., *The Curse of Recursion* (2023), *AI models collapse when
  trained on recursively generated data*, Nature (2024).
- Alemohammad et al., *Self-Consuming Generative Models Go MAD* (2023).
- Gerstgrasser et al., *Is Model Collapse Inevitable?* (2024) — the accumulate
  result this repo's second arm is built around.
