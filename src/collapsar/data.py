"""Corpus preparation and the leak check.

Three disjoint slices, cut once and frozen for the whole experiment:

  seed     the real training corpus. Generation 0 is fine-tuned on this, and the
           accumulate arm keeps it forever.
  prompts  prefixes we sample completions from. Disjoint from `seed` so a model
           cannot recite a memorised continuation instead of generating one.
  heldout  never touches any training arm, in either arm, in any generation. This
           is what "perplexity on real data" is measured against, so if it leaks
           the headline metric is a lie.

`verify_disjoint` asserts all three. Run it before you burn GPU hours, and again
at the end of the run.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from pathlib import Path

from .config import DataConfig

SPLITS = ("seed", "prompts", "heldout")


def _norm(text: str) -> str:
    return " ".join(text.split()).strip()


def _fingerprint(text: str) -> str:
    return hashlib.sha1(_norm(text).lower().encode()).hexdigest()


def build_corpus(cfg: DataConfig, out_dir: Path) -> dict[str, Path]:
    """Cut the three slices and write them as jsonl. Idempotent: if the files are
    already there with the right sizes, reuse them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"{name}.jsonl" for name in SPLITS}
    wanted = {
        "seed": cfg.seed_size,
        "prompts": cfg.prompt_size,
        "heldout": cfg.heldout_size,
    }
    reusable = all(p.exists() for p in paths.values()) and all(
        _count_lines(paths[n]) == wanted[n] for n in SPLITS
    )
    if reusable:
        return paths

    from datasets import load_dataset

    train = load_dataset(cfg.dataset, split="train", streaming=cfg.streaming)
    val = load_dataset(cfg.dataset, split="validation", streaming=cfg.streaming)

    rng = random.Random(cfg.seed)

    def usable(ds, limit: int) -> list[str]:
        # TinyStories has very short stories; drop the runts so `prompt_tokens`
        # never eats the whole story.
        keep: list[str] = []
        for row in ds:
            text = _norm(row["text"])
            if len(text) >= cfg.min_story_chars:
                keep.append(text)
            if len(keep) >= limit:
                break
        return keep

    # Pull generously, then shuffle and cut, so the slices are not adjacent
    # blocks of the original file order.
    need_train = cfg.seed_size + cfg.prompt_size
    pool = usable(train, int(need_train * 1.3) + 1000)
    rng.shuffle(pool)
    if len(pool) < need_train:
        raise RuntimeError(f"only {len(pool)} usable train stories, need {need_train}")
    seed_texts = pool[: cfg.seed_size]
    prompt_texts = pool[cfg.seed_size : need_train]

    heldout_texts = usable(val, int(cfg.heldout_size * 1.3) + 500)
    rng.shuffle(heldout_texts)
    heldout_texts = heldout_texts[: cfg.heldout_size]
    if len(heldout_texts) < cfg.heldout_size:
        raise RuntimeError(f"only {len(heldout_texts)} usable validation stories")

    _write_jsonl(paths["seed"], seed_texts)
    _write_jsonl(paths["prompts"], prompt_texts)
    _write_jsonl(paths["heldout"], heldout_texts)
    verify_disjoint(paths)
    return paths


def make_prompts(cfg: DataConfig, prompt_path: Path, out_path: Path, tokenizer) -> list[str]:
    """Freeze the prompt bank: the first `prompt_tokens` tokens of each prompt
    story. Identical for every generation and both arms, so any change in the
    samples comes from the weights, not the inputs."""
    if out_path.exists():
        return [json.loads(line)["prompt"] for line in out_path.open()]

    prompts: list[str] = []
    for text in read_jsonl(prompt_path):
        ids = tokenizer(text, add_special_tokens=False)["input_ids"][: cfg.prompt_tokens]
        prompt = tokenizer.decode(ids)
        if prompt.strip():
            prompts.append(prompt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for i, prompt in enumerate(prompts):
            fh.write(json.dumps({"id": i, "prompt": prompt}) + "\n")
    return prompts


def verify_disjoint(paths: dict[str, Path]) -> None:
    """Hard failure if any story appears in more than one slice."""
    seen: dict[str, str] = {}
    for name in SPLITS:
        for text in read_jsonl(paths[name]):
            key = _fingerprint(text)
            if key in seen and seen[key] != name:
                raise AssertionError(
                    f"leak: a story appears in both {seen[key]!r} and {name!r} "
                    f"(prefix: {text[:60]!r})"
                )
            seen[key] = name


def check_generated_leak(samples: Iterable[str], heldout_path: Path) -> dict:
    """Cheap sanity check that the model is not regurgitating the held-out set
    verbatim. Reports the overlap rate rather than raising, because a couple of
    collisions on a 2k held-out set of children's stories is noise, not a leak."""
    heldout = {_fingerprint(t) for t in read_jsonl(heldout_path)}
    total = 0
    hits = 0
    for text in samples:
        total += 1
        if _fingerprint(text) in heldout:
            hits += 1
    return {"checked": total, "exact_heldout_matches": hits, "rate": hits / max(total, 1)}


def read_jsonl(path: Path, key: str = "text") -> list[str]:
    out = []
    with Path(path).open() as fh:
        for line in fh:
            if line.strip():
                out.append(json.loads(line)[key])
    return out


def _write_jsonl(path: Path, texts: list[str], key: str = "text") -> None:
    with Path(path).open("w") as fh:
        for text in texts:
            fh.write(json.dumps({key: text}) + "\n")


def _count_lines(path: Path) -> int:
    with Path(path).open() as fh:
        return sum(1 for line in fh if line.strip())
