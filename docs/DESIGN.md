# Design decisions

Created 2026-08-28. Last edited 2026-08-28.

Every choice here is one that could have gone the other way. Written down so that
when a result looks strange, you can check whether a decision caused it.

## Both arms, or the project is a reproduction

Running only the replace arm reproduces a 2023 result. The open question is
whether collapse is caused by recursive training as such, or by *discarding the
real data* each round. Gerstgrasser et al. argue it is the discarding: if you
accumulate instead of replacing, degradation bounds out rather than running away.

So the two arms are the experiment, and the deliverable is both curves on one
axis. If only one arm finishes, the day produced a reproduction, not a result.

## Both arms start from the same generation-0 model

`collapsar prepare` builds the corpus and trains M0 once, into `runs/_base/`.
Both arms then read that same M0. Two separately-trained M0s would give the
curves different origins, so any early divergence would be ambiguous between the
data rule and initialisation noise. It also halves the compute.

## Fresh base model each generation, not a chain of weights

`train.init: base` by default: generation n starts from the *pretrained* Gemma 3
270M and fine-tunes on generation n's pool. The only thing carrying information
across generations is the data.

The alternative (`train.init: previous`) chains the weights, so drift comes from
both data and accumulated optimisation history and you cannot separate them.
That is a legitimate but different experiment. The config supports it; the main
run does not use it.

## Full fine-tuning, not LoRA

The whole point is watching the weights genuinely move. A low-rank constraint
bounds how far the model can drift, which distorts exactly the dynamics being
measured. At 270M a full fine-tune is short enough that there is no reason to
accept the distortion.

## Fixed step budget, not fixed epochs

Both arms take the same number of optimizer steps over the same number of tokens
every generation. The accumulate arm's pool grows each round, so it sees each
example fewer times.

This is on purpose and it is worth being clear about the trade-off. Equal compute
makes the two curves comparable. Equal epochs would give accumulate more total
compute every round, and then "accumulate degrades less" could just mean
"accumulate got more training". The cost is that accumulate's effective epochs
fall over generations; `pool_provenance.json` and the `epochs_over_pool` field in
each generation's training stats record this so it can be checked.

The size of that asymmetry is worth knowing before you read the curves. Measured
against real Gemma 3 output at the default budgets, the replace arm's pool is
roughly 1,400-2,500 packed blocks, while the accumulate arm's pool by generation
six is around 27,000. At the same step count, replace does several epochs over
its pool and accumulate does well under one.

So the replace arm degrades for two reasons at once: the tail loss this
experiment is about, and ordinary overfitting to a small pool. Those are not
fully separable here, and the writeup should say so rather than claim the first
alone. They are also not independent in the real world — throwing the real data
away is *what makes* the pool small. Keeping epochs low (the reason `steps`
defaults to 500 and training warns above four epochs) limits how much of the
effect is plain memorisation.

## Three disjoint corpus slices

- `seed` — real training corpus, 40k stories. M0 trains on it, accumulate keeps it.
- `prompts` — 5k *different* stories, used only for their first 12 tokens.
- `heldout` — 2k validation stories that never touch any training pool.

Prompts are disjoint from `seed` so a model cannot recite a memorised
continuation instead of generating one. Held-out is disjoint from both because
"perplexity on real data" is the headline forgetting metric, and if it leaked
that metric would measure memorisation instead — silently, with a plausible-
looking curve. `verify_disjoint` raises on any overlap and runs inside
`collapsar check`, `collapsar prepare`, and the test suite.

## The prompt bank is frozen once

Same 5,000 prompts, same order, every generation and both arms. If the prompts
moved, changes in the samples would be ambiguous between the weights and the
inputs.

## Temperature 1.0, no truncation

Sampling below 1.0, or with top-k or top-p, truncates the tail directly. Tail
loss *is* the collapse mechanism, so a truncated main run measures the decoder
rather than recursive training, and it collapses fast enough to look like a
strong result. `collapsar check` exits non-zero if these have been changed.

Temperature is worth studying, but as a deliberate second axis with its own runs.
See `configs/sweep_temperature.yaml`.

## Every stage runs as a subprocess

vLLM claims a fixed slice of GPU memory and does not reliably return it inside a
live process, so training immediately after sampling in the same process will
OOM. A subprocess boundary fixes that, and makes `--resume` trivial: a stage is
done if its output file exists. A crashed run picks up where it stopped rather
than restarting a twelve-hour job.

## Metrics on a fixed token budget

Type-token ratio and unique-token counts are length-sensitive. Measuring 200k
tokens of generation 1 against 180k of generation 4 manufactures a trend that
looks exactly like collapse. Every lexical metric takes whole texts until it
crosses a fixed budget, and records `budget_actual` and `budget_met` so a
generation that could not fill the budget is visible rather than silently
misleading.

## One shared 2D projection across all six frames

The embedding projection is fitted once on the union of every generation, then
each generation is transformed with it. Fitting per generation re-centres and
re-scales each frame to fill its own axes, so a collapsed cloud looks exactly
like a healthy one. Contraction is only visible on shared axes.

`spread.json` records scalar versions of the same thing — mean distance to
centroid, mean pairwise cosine similarity, effective rank — so the claim does not
rest on a picture.

## One config file, both arms as overrides

There is no `replace.yaml` and no `accumulate.yaml`. Two hand-maintained files
would eventually differ in some field nobody noticed, and the entire claim is
that the arms are identical apart from the data rule. `test_loop.py` asserts that
the two derived configs differ in exactly `{name, arm}`.
