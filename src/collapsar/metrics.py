"""Per-generation measurements.

Everything here is computed on a fixed budget so generations are comparable.
Type-token ratio in particular is length-sensitive: measure 200k tokens of
generation 1 against 180k of generation 4 and you have manufactured a trend.

The four headline numbers, and which way each moves under collapse:

  unique_tokens / ttr        fall   vocabulary shrinks
  self_bleu                  rises  samples converge on each other
  ppl_heldout_real           rises  model forgets the real world
  ppl_under_gen0             falls  output gets blander, gen0 finds it unsurprising

Zipf slope and unigram entropy come along free because we already have the counts.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

WORD_SPLIT = str.maketrans({c: f" {c} " for c in ".,!?;:\"'()"})


def word_tokens(text: str) -> list[str]:
    return text.lower().translate(WORD_SPLIT).split()


def take_token_budget(texts: Iterable[str], budget: int) -> tuple[list[str], int]:
    """Take whole texts until we cross `budget` word tokens. Returns the texts and
    the exact token count, which callers should record: if a generation cannot
    fill the budget, the comparison is off and you need to know."""
    kept, total = [], 0
    for text in texts:
        toks = word_tokens(text)
        if not toks:
            continue
        kept.append(text)
        total += len(toks)
        if total >= budget:
            break
    return kept, total


def lexical_stats(texts: list[str], budget: int) -> dict:
    kept, total = take_token_budget(texts, budget)
    counts = Counter()
    for text in kept:
        counts.update(word_tokens(text))
    n_tokens = sum(counts.values())
    n_types = len(counts)
    hapax = sum(1 for c in counts.values() if c == 1)
    probs = [c / n_tokens for c in counts.values()]
    entropy = -sum(p * math.log2(p) for p in probs) if n_tokens else 0.0
    return {
        "budget_requested": budget,
        "budget_actual": total,
        "budget_met": total >= budget,
        "n_texts_used": len(kept),
        "unique_tokens": n_types,
        "ttr": round(n_types / n_tokens, 6) if n_tokens else 0.0,
        "hapax_fraction": round(hapax / n_types, 6) if n_types else 0.0,
        "unigram_entropy_bits": round(entropy, 4),
        "_counts": counts,
    }


def distinct_n(texts: list[str], n: int, budget: int) -> float:
    kept, _ = take_token_budget(texts, budget)
    grams, total = set(), 0
    for text in kept:
        toks = word_tokens(text)
        for i in range(len(toks) - n + 1):
            grams.add(tuple(toks[i : i + n]))
            total += 1
    return round(len(grams) / total, 6) if total else 0.0


def zipf_slope(counts: Counter, rank_lo: int, rank_hi: int) -> dict:
    """Fit log(freq) = a + b*log(rank) over the mid-tail.

    Under collapse the tail peels off the line and the fitted slope steepens,
    because the rare words that held the tail up stop being generated at all.
    """
    freqs = sorted(counts.values(), reverse=True)
    hi = min(rank_hi, len(freqs))
    if hi <= rank_lo + 10:
        return {"zipf_slope": None, "zipf_r2": None, "zipf_n_ranks": max(hi - rank_lo, 0)}
    xs = [math.log(r) for r in range(rank_lo, hi + 1)]
    ys = [math.log(freqs[r - 1]) for r in range(rank_lo, hi + 1)]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return {
        "zipf_slope": round(slope, 4),
        "zipf_r2": round(1 - ss_res / ss_tot, 4) if ss_tot else None,
        "zipf_n_ranks": n,
    }


def self_bleu(texts: list[str], n_samples: int, n_refs: int, seed: int = 0) -> float:
    """Mean BLEU of each sample against a random handful of its siblings.

    Rises as the model's outputs converge on each other. O(n_samples * n_refs),
    so keep both modest; the trend across generations is what matters, not the
    third decimal place.
    """
    from sacrebleu.metrics import BLEU

    rng = random.Random(seed)
    pool = [t for t in texts if len(word_tokens(t)) >= 5]
    if len(pool) < n_refs + 2:
        return float("nan")
    picks = rng.sample(pool, min(n_samples, len(pool)))
    bleu = BLEU(effective_order=True)
    scores = []
    for text in picks:
        refs = rng.sample(pool, n_refs)
        refs = [r for r in refs if r != text][: n_refs - 1] or [pool[0]]
        scores.append(bleu.sentence_score(text, refs).score)
    return round(sum(scores) / len(scores), 4)


def perplexity(
    model_path: str, texts: list[str], seq_len: int = 512, max_texts: int = 1000
) -> float:
    """Token-level perplexity of `texts` under the model at `model_path`.

    Used two ways. Held-out real text under generation n rises as the model
    forgets the world. Generation n's own output under the generation-0 model
    falls as that output gets blander.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    tok = AutoTokenizer.from_pretrained(model_path)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    model.eval()

    total_nll, total_tokens = 0.0, 0
    for text in texts[:max_texts]:
        enc = tok(text, return_tensors="pt", truncation=True, max_length=seq_len)
        ids = enc["input_ids"].to(device)
        if ids.shape[1] < 2:
            continue
        with torch.no_grad():
            out = model(input_ids=ids, labels=ids)
        n = ids.shape[1] - 1
        total_nll += out.loss.float().item() * n
        total_tokens += n
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return round(math.exp(total_nll / total_tokens), 4) if total_tokens else float("nan")


def compute_generation_metrics(
    cfg,
    generation: int,
    sample_texts: list[str],
    heldout_texts: list[str],
    model_path: str,
    gen0_model_path: str,
) -> dict:
    m = cfg.metrics
    lex = lexical_stats(sample_texts, m.token_budget)
    counts = lex.pop("_counts")
    out: dict = {
        "generation": generation,
        "arm": cfg.arm,
        "n_samples": len(sample_texts),
        **lex,
        **zipf_slope(counts, m.zipf_rank_lo, m.zipf_rank_hi),
        "distinct_2": distinct_n(sample_texts, 2, m.token_budget),
        "distinct_3": distinct_n(sample_texts, 3, m.token_budget),
        "self_bleu": self_bleu(sample_texts, m.self_bleu_samples, m.self_bleu_refs),
    }
    out["ppl_heldout_real"] = perplexity(
        model_path, heldout_texts, cfg.train.seq_len, m.ppl_max_texts
    )
    out["ppl_under_gen0"] = perplexity(
        gen0_model_path, sample_texts, cfg.train.seq_len, m.ppl_max_texts
    )
    return out


def real_data_baseline(cfg, real_texts: list[str]) -> dict:
    """The same lexical numbers computed on real TinyStories. Every diversity plot
    needs this line, otherwise a falling curve has nothing to fall away from."""
    lex = lexical_stats(real_texts, cfg.metrics.token_budget)
    counts = lex.pop("_counts")
    return {
        "generation": -1,
        "arm": "real",
        "n_samples": len(real_texts),
        **lex,
        **zipf_slope(counts, cfg.metrics.zipf_rank_lo, cfg.metrics.zipf_rank_hi),
        "distinct_2": distinct_n(real_texts, 2, cfg.metrics.token_budget),
        "distinct_3": distinct_n(real_texts, 3, cfg.metrics.token_budget),
        "self_bleu": self_bleu(
            real_texts, cfg.metrics.self_bleu_samples, cfg.metrics.self_bleu_refs
        ),
    }


def word_counts(texts: list[str], budget: int) -> Counter:
    kept, _ = take_token_budget(texts, budget)
    counts: Counter = Counter()
    for text in kept:
        counts.update(word_tokens(text))
    return counts


def load_metrics(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "metrics.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def append_metrics(run_dir: Path, record: dict) -> None:
    path = Path(run_dir) / "metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(record) + "\n")


def main() -> None:
    """Metrics run in their own process: they load two models and we want the
    memory back before the next training round starts."""
    import argparse

    from .config import RunConfig, parse_overrides
    from .data import check_generated_leak, read_jsonl

    ap = argparse.ArgumentParser(description="Score one generation.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen0-model", required=True)
    ap.add_argument("--generation", type=int, required=True)
    ap.add_argument("--out", required=True, help="metrics.json for this generation")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = ap.parse_args()

    cfg = RunConfig.load(args.config, parse_overrides(args.overrides))
    samples = read_jsonl(Path(args.samples))
    heldout = read_jsonl(Path(args.heldout))
    record = compute_generation_metrics(
        cfg, args.generation, samples, heldout, args.model, args.gen0_model
    )
    record["leak_check"] = check_generated_leak(samples, Path(args.heldout))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=2))
    append_metrics(Path(args.out).parent.parent, record)
    print(json.dumps({k: v for k, v in record.items() if not k.startswith("_")}))


if __name__ == "__main__":
    main()
