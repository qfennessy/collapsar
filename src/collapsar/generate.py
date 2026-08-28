"""Sampling one generation's corpus.

Runs as its own process (see `loop.py`). vLLM grabs a fixed slice of GPU memory
and does not reliably give it back inside a live process, so training in the same
process as a finished vLLM engine will OOM. A subprocess boundary is the cheap
fix.

The sampling settings are the single most dangerous knob in this experiment.
Temperature below 1.0, top-k, or top-p all truncate the tail of the distribution
directly. Tail truncation IS the collapse mechanism, so a truncated main run
measures your decoder, not recursive training. Defaults are 1.0 / no truncation.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import RunConfig, parse_overrides


def sample_corpus(
    model_path: str,
    prompts: list[str],
    cfg: RunConfig,
    out_path: Path,
) -> dict:
    backend = _resolve_backend(cfg.sample.backend)
    start = time.time()
    if backend == "vllm":
        texts = _sample_vllm(model_path, prompts, cfg)
    else:
        texts = _sample_hf(model_path, prompts, cfg)
    elapsed = time.time() - start

    out_path.parent.mkdir(parents=True, exist_ok=True)
    empty = 0
    with out_path.open("w") as fh:
        for i, (prompt, completion) in enumerate(zip(prompts, texts, strict=True)):
            full = (prompt + completion).strip()
            if not completion.strip():
                empty += 1
            fh.write(
                json.dumps({"id": i, "prompt": prompt, "completion": completion, "text": full})
                + "\n"
            )
    return {
        "backend": backend,
        "n": len(texts),
        "empty_completions": empty,
        "seconds": round(elapsed, 1),
        "temperature": cfg.sample.temperature,
        "top_p": cfg.sample.top_p,
        "top_k": cfg.sample.top_k,
    }


def _resolve_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import vllm  # noqa: F401

        return "vllm"
    except Exception:
        return "hf"


def _sample_vllm(model_path: str, prompts: list[str], cfg: RunConfig) -> list[str]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model_path,
        dtype=cfg.train.dtype,
        gpu_memory_utilization=cfg.sample.gpu_memory_utilization,
        seed=cfg.sample.seed,
        enforce_eager=False,
    )
    params = SamplingParams(
        n=1,
        temperature=cfg.sample.temperature,
        top_p=cfg.sample.top_p,
        top_k=cfg.sample.top_k,
        max_tokens=cfg.sample.max_new_tokens,
        seed=cfg.sample.seed,
    )
    outputs = llm.generate(prompts, params)
    # vLLM may return out of order; sort back onto the prompt order.
    ordered = sorted(outputs, key=lambda o: int(o.request_id))
    return [o.outputs[0].text for o in ordered]


def _sample_hf(model_path: str, prompts: list[str], cfg: RunConfig) -> list[str]:
    """Fallback sampler. Correct but slow; fine for smoke tests and calibration,
    painful for a 5,000-sample production round."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = _device()
    tok = AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=getattr(torch, cfg.train.dtype, torch.float32)
    ).to(device)
    model.eval()
    torch.manual_seed(cfg.sample.seed)

    out: list[str] = []
    bs = cfg.sample.hf_batch_size
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=cfg.sample.temperature,
                top_p=cfg.sample.top_p,
                top_k=0 if cfg.sample.top_k < 0 else cfg.sample.top_k,
                max_new_tokens=cfg.sample.max_new_tokens,
                pad_token_id=tok.pad_token_id,
            )
        for j in range(len(batch)):
            new_tokens = gen[j][enc["input_ids"].shape[1] :]
            out.append(tok.decode(new_tokens, skip_special_tokens=True))
    return out


def _device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample one generation's synthetic corpus.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, help="checkpoint dir to sample from")
    ap.add_argument("--prompts", required=True, help="prompts.jsonl")
    ap.add_argument("--out", required=True, help="samples.jsonl to write")
    ap.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = ap.parse_args()

    cfg = RunConfig.load(args.config, parse_overrides(args.overrides))
    prompts = [json.loads(line)["prompt"] for line in Path(args.prompts).open() if line.strip()]
    prompts = prompts[: cfg.sample.n_samples]
    stats = sample_corpus(args.model, prompts, cfg, Path(args.out))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
