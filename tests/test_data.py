"""The leak check is the test that matters most.

If held-out text ends up in a training pool, "perplexity on real data" measures
memorisation instead of forgetting, and the headline claim of the experiment is
wrong in a way no plot would reveal.
"""

import json
from pathlib import Path

import pytest

from collapsar.data import check_generated_leak, verify_disjoint


def _write(path: Path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for t in texts:
            fh.write(json.dumps({"text": t}) + "\n")


def test_disjoint_passes_on_clean_slices(tmp_path):
    paths = {
        "seed": tmp_path / "seed.jsonl",
        "prompts": tmp_path / "prompts.jsonl",
        "heldout": tmp_path / "heldout.jsonl",
    }
    _write(paths["seed"], ["a cat sat", "a dog ran"])
    _write(paths["prompts"], ["a bird flew"])
    _write(paths["heldout"], ["a fish swam"])
    verify_disjoint(paths)


def test_disjoint_catches_a_leak_across_whitespace_and_case(tmp_path):
    paths = {
        "seed": tmp_path / "seed.jsonl",
        "prompts": tmp_path / "prompts.jsonl",
        "heldout": tmp_path / "heldout.jsonl",
    }
    _write(paths["seed"], ["A  cat   SAT"])
    _write(paths["prompts"], ["a bird flew"])
    _write(paths["heldout"], ["a cat sat"])
    with pytest.raises(AssertionError, match="leak"):
        verify_disjoint(paths)


def test_generated_leak_reports_a_rate(tmp_path):
    heldout = tmp_path / "heldout.jsonl"
    _write(heldout, ["a fish swam", "a cat sat"])
    report = check_generated_leak(["a fish swam", "something new"], heldout)
    assert report["checked"] == 2
    assert report["exact_heldout_matches"] == 1
    assert report["rate"] == 0.5
