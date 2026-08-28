"""The arm rule is the experiment. If `build_pool` is wrong, both curves are
still smooth and plausible and the result is silently meaningless."""

import json
from pathlib import Path

import pytest

from collapsar.config import RunConfig, parse_overrides
from collapsar.loop import build_pool


def _write(path: Path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for t in texts:
            fh.write(json.dumps({"text": t}) + "\n")


@pytest.fixture
def staged(tmp_path):
    """A run where generations 0..2 have already produced samples."""
    cfg = RunConfig(
        name="arm",
        out_root=str(tmp_path / "runs"),
        base_dir=str(tmp_path / "runs" / "_base"),
        generations=6,
    )
    _write(cfg.corpus_dir / "seed.jsonl", [f"real story {i}" for i in range(10)])
    _write(cfg.gen0_dir / "samples.jsonl", [f"gen0 sample {i}" for i in range(4)])
    for gen in (1, 2):
        _write(cfg.gen_dir(gen) / "samples.jsonl", [f"gen{gen} sample {i}" for i in range(4)])
    return cfg


def test_replace_trains_only_on_the_previous_generation(staged):
    staged.arm = "replace"
    pool = build_pool(staged, generation=3)
    texts = [json.loads(x)["text"] for x in pool.open()]
    assert all(t.startswith("gen2 ") for t in texts)
    assert len(texts) == 4
    prov = json.loads((pool.parent / "pool_provenance.json").read_text())
    assert prov == {"total": 4, "synthetic_gen02": 4}


def test_replace_never_touches_real_data_after_generation_zero(staged):
    staged.arm = "replace"
    pool = build_pool(staged, generation=2)
    texts = [json.loads(x)["text"] for x in pool.open()]
    assert not any("real story" in t for t in texts)


def test_accumulate_keeps_the_real_corpus_and_every_synthetic_batch(staged):
    staged.arm = "accumulate"
    pool = build_pool(staged, generation=3)
    prov = json.loads((pool.parent / "pool_provenance.json").read_text())
    assert prov == {
        "total": 22,
        "real_seed": 10,
        "synthetic_gen00": 4,
        "synthetic_gen01": 4,
        "synthetic_gen02": 4,
    }


def test_accumulate_pool_grows_every_generation(staged):
    staged.arm = "accumulate"
    sizes = [
        json.loads((build_pool(staged, g).parent / "pool_provenance.json").read_text())["total"]
        for g in (1, 2, 3)
    ]
    assert sizes == sorted(sizes) and len(set(sizes)) == 3


def test_real_fraction_tops_up_the_replace_arm(staged):
    staged.arm = "replace"
    staged.real_fraction = 0.5
    pool = build_pool(staged, generation=3)
    prov = json.loads((pool.parent / "pool_provenance.json").read_text())
    assert prov["real_topup"] == 2
    assert prov["total"] == 6


def test_unknown_arm_is_a_hard_error(staged):
    staged.arm = "sideways"
    with pytest.raises(ValueError, match="unknown arm"):
        build_pool(staged, generation=1)


def test_the_two_arms_differ_in_exactly_one_field():
    """The deliverable is the claim that the arms are identical apart from the
    data rule, so assert it rather than trusting two YAML files to stay in sync."""
    replace = RunConfig.load("configs/base.yaml", parse_overrides(["name=replace", "arm=replace"]))
    accumulate = RunConfig.load(
        "configs/base.yaml", parse_overrides(["name=accumulate", "arm=accumulate"])
    )
    a, b = replace.to_dict(), accumulate.to_dict()
    differing = {k for k in a if a[k] != b[k]}
    assert differing == {"name", "arm"}


def test_fingerprint_ignores_name_but_not_hyperparameters():
    base = RunConfig.load("configs/base.yaml", parse_overrides(["name=one"]))
    renamed = RunConfig.load("configs/base.yaml", parse_overrides(["name=two"]))
    retuned = RunConfig.load("configs/base.yaml", parse_overrides(["train.steps=999"]))
    assert base.fingerprint() == renamed.fingerprint()
    assert base.fingerprint() != retuned.fingerprint()


def test_main_config_does_not_truncate_the_tail():
    """Temperature below 1.0 or any top-k/top-p is the collapse mechanism handed
    to you for free, and would make the main run measure the decoder."""
    cfg = RunConfig.load("configs/base.yaml")
    assert cfg.sample.temperature == 1.0
    assert cfg.sample.top_p == 1.0
    assert cfg.sample.top_k == -1
