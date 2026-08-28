# Runbook

Created 2026-08-28. Last edited 2026-08-28.

## Resuming a dead run

Every stage writes a file and every stage is skipped if that file exists. Rerun
the same command; it picks up where it stopped.

```bash
collapsar run --config configs/base.yaml --set name=replace arm=replace
```

To force a redo, pass `--no-resume`, or delete the specific output. Deleting
`runs/replace/gen03/model` reruns generation 3 onward; deleting
`runs/replace/gen03/metrics.json` only rescores it.

Note that `metrics.jsonl` at the run root is appended to, so a rescored
generation adds a second row rather than replacing the first. The plots take the
rows in file order, so delete the stale row if you rescore.

## Reading a run directory

```
runs/_base/corpus/{seed,prompts,heldout}.jsonl   the three disjoint slices
runs/_base/prompts.jsonl                         the frozen prompt bank
runs/_base/gen00/model/                          M0, shared by both arms
runs/_base/gen00/samples.jsonl                   M0's output
runs/_base/gen00/real_baseline.json              metrics on real data
runs/<arm>/gen00 -> runs/_base/gen00              symlink; both arms share one M0
runs/<arm>/config.yaml                           exact config used, provenance
runs/<arm>/genNN/pool.jsonl                      what this generation trained on
runs/<arm>/genNN/pool_provenance.json            where every text in it came from
runs/<arm>/genNN/model/                          the checkpoint
runs/<arm>/genNN/samples.jsonl                   its 5,000 completions
runs/<arm>/genNN/metrics.json                    its scores
runs/<arm>/metrics.jsonl                         one row per generation
runs/<arm>/embeddings/                           2D coords + spread.json
```

`gen00` inside an arm is a symlink to the shared base directory, so there is one
copy of M0 on disk but every tool that globs `<run>/gen*` still finds the origin
point of the curves. On a filesystem without symlinks the samples are copied
instead and the weights are left in `runs/_base`.

```
```

## Disk

Each Gemma 3 270M checkpoint is roughly 0.5 GB in bf16. Thirteen checkpoints is
about 7 GB, plus a few hundred MB of samples. On a small boot disk, delete
intermediate checkpoints once their samples and metrics exist — everything
downstream reads the samples, not the weights. Keep `gen00` and the final
generation of each arm.

## Sanity checks worth doing by hand

**Read the samples.** Twenty from generation 1, twenty from the last generation,
both arms. If the replace arm has not visibly degraded but the metrics say it
has, trust the reading and go looking for a bug in the metrics.

**Check the pool provenance.** `runs/replace/gen04/pool_provenance.json` should
name exactly one source, `synthetic_gen03`. If `real_seed` appears in a replace
pool, the arm rule is broken and the result is meaningless.

**Check the budget was met.** If `budget_met` is false in any generation's
metrics, that generation's lexical numbers are not comparable with the others —
usually because samples got shorter, which is itself a collapse signal, but it
contaminates type-token ratio.

**Check the leak report.** Every generation's metrics carry a `leak_check` with
the rate of generated samples that exactly match a held-out story. A couple of
hits on children's stories is noise. A rate above roughly one percent means
something is wrong with the corpus split.

## Common failures

**Gated repo error on Gemma 3.** `huggingface-cli login` with a token whose
account has accepted the licence. Do it before starting the meter.

**OOM during training right after sampling.** vLLM did not give its memory back.
The stages are meant to run as subprocesses; if you called `train_generation`
directly from a notebook after `sample_corpus`, that is the cause.

**vLLM returns fewer outputs than prompts.** Prompts that tokenise to nothing get
dropped. `make_prompts` filters empty prompts, but check
`empty_completions` in the generate stats.

**`no training blocks` on the replace arm.** The previous generation produced
almost no text, so packing produced zero full blocks. That is terminal collapse
rather than a bug, but it ends the run — record the generation it happened at,
it is a result.

**Both arms identical.** Check `runs/replace/config.yaml` and
`runs/accumulate/config.yaml` actually differ in `arm`. The override is
positional and easy to typo.
