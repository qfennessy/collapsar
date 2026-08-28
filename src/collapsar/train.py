"""Full fine-tune of one generation.

Full fine-tuning, not LoRA, on purpose. This experiment is about the weights
genuinely moving; a low-rank constraint would bound the drift we are trying to
watch. At 270M a full fine-tune is a short job, so there is no reason to accept
the distortion.

Also deliberate: a plain manual loop instead of `Trainer`. Both arms must run
identical hyperparameters, and a 90-line loop is something you can read and audit
in a minute.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from .config import RunConfig, parse_overrides


def pack_blocks(texts: list[str], tokenizer, seq_len: int, seed: int) -> list[list[int]]:
    """Concatenate everything with EOS separators and chop into fixed blocks.

    Packing keeps the token budget per step exactly equal across arms even though
    the accumulate arm's pool is far larger. Equal compute is what makes the two
    curves comparable.
    """
    eos = tokenizer.eos_token_id
    rng = random.Random(seed)
    order = list(range(len(texts)))
    rng.shuffle(order)

    buf: list[int] = []
    blocks: list[list[int]] = []
    for idx in order:
        ids = tokenizer(texts[idx], add_special_tokens=False)["input_ids"]
        buf.extend(ids)
        buf.append(eos)
        while len(buf) >= seq_len:
            blocks.append(buf[:seq_len])
            buf = buf[seq_len:]
    rng.shuffle(blocks)
    return blocks


def train_generation(
    cfg: RunConfig,
    texts: list[str],
    init_from: str,
    out_dir: Path,
    generation: int,
) -> dict:
    import torch
    from torch.optim import AdamW
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    device = _device()
    dtype = getattr(torch, cfg.train.dtype, torch.float32)
    if device != "cuda" and dtype == torch.bfloat16:
        dtype = torch.float32  # bf16 autocast off-CUDA is a trap; keep it simple

    seed = cfg.train.seed + 1000 * generation
    torch.manual_seed(seed)
    random.seed(seed)

    tok = AutoTokenizer.from_pretrained(cfg.train.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(init_from, dtype=dtype).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    blocks = pack_blocks(texts, tok, cfg.train.seq_len, seed)
    if not blocks:
        raise RuntimeError("no training blocks; corpus is empty or shorter than seq_len")

    opt = AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=(0.9, 0.95),
    )
    sched = get_cosine_schedule_with_warmup(opt, cfg.train.warmup_steps, cfg.train.steps)

    micro = cfg.train.batch_size
    accum = cfg.train.grad_accum
    needed = cfg.train.steps * micro * accum
    # Wrap around if the pool is small. Epochs-over-a-tiny-pool is what a
    # collapsing arm looks like from the inside, and hiding it would be a lie.
    idx = [i % len(blocks) for i in range(needed)]
    epochs = needed / len(blocks)

    losses: list[float] = []
    start = time.time()
    cursor = 0
    for step in range(cfg.train.steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum):
            batch = [blocks[i] for i in idx[cursor : cursor + micro]]
            cursor += micro
            input_ids = torch.tensor(batch, dtype=torch.long, device=device)
            out = model(input_ids=input_ids, labels=input_ids)
            loss = out.loss / accum
            loss.backward()
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        opt.step()
        sched.step()
        losses.append(step_loss)
        if step % 50 == 0 or step == cfg.train.steps - 1:
            print(f"  step {step:>5}/{cfg.train.steps}  loss {step_loss:.4f}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)

    if epochs > 4:
        print(
            f"  WARNING: {epochs:.1f} epochs over a pool of {len(blocks)} blocks. Above ~4 the "
            f"model memorises the pool, which collapses the arm in one step and leaves no "
            f"dynamics to plot. Lower train.steps or raise sample.n_samples.",
            flush=True,
        )

    tail = losses[-50:] if len(losses) >= 50 else losses
    return {
        "generation": generation,
        "init_from": init_from,
        "n_texts": len(texts),
        "n_blocks": len(blocks),
        "epochs_over_pool": round(epochs, 2),
        "tokens_seen": needed * cfg.train.seq_len,
        "steps": cfg.train.steps,
        "loss_first": round(losses[0], 4),
        "loss_final_mean50": round(sum(tail) / len(tail), 4),
        "loss_final_ppl": round(math.exp(min(sum(tail) / len(tail), 20)), 2),
        "seconds": round(time.time() - start, 1),
        "device": device,
        "dtype": str(dtype),
    }


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune one generation.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--texts", required=True, help="jsonl with a `text` field, the training pool")
    ap.add_argument("--init", required=True, help="model id or checkpoint dir to start from")
    ap.add_argument("--out", required=True, help="checkpoint dir to write")
    ap.add_argument("--generation", type=int, required=True)
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = ap.parse_args()

    cfg = RunConfig.load(args.config, parse_overrides(args.overrides))
    texts = [json.loads(line)["text"] for line in Path(args.texts).open() if line.strip()]
    stats = train_generation(cfg, texts, args.init, Path(args.out), args.generation)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
