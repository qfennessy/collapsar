"""Metrics must move the right direction under collapse, and must not move for
the wrong reason (corpus length)."""

import random

import pytest

from collapsar.metrics import (
    distinct_n,
    lexical_stats,
    self_bleu,
    take_token_budget,
    zipf_slope,
)

RICH = [
    " ".join(random.Random(i).sample(
        ["dragon", "meadow", "kettle", "sparrow", "lantern", "harbour", "thistle",
         "marble", "orchard", "whisper", "cinder", "velvet", "anchor", "pebble"], 8)
    )
    for i in range(300)
]
COLLAPSED = ["tim was happy and tim was glad and tim was happy"] * 300


def test_ttr_falls_when_the_corpus_collapses():
    rich = lexical_stats(RICH, budget=1500)
    poor = lexical_stats(COLLAPSED, budget=1500)
    assert rich["ttr"] > poor["ttr"]
    assert rich["unique_tokens"] > poor["unique_tokens"]
    assert rich["unigram_entropy_bits"] > poor["unigram_entropy_bits"]


def test_self_bleu_rises_when_samples_converge():
    rich = self_bleu(RICH, n_samples=60, n_refs=8)
    poor = self_bleu(COLLAPSED, n_samples=60, n_refs=8)
    assert poor > rich


def test_distinct_n_falls_when_samples_converge():
    assert distinct_n(RICH, 2, 1500) > distinct_n(COLLAPSED, 2, 1500)


def test_token_budget_is_honoured_so_generations_are_comparable():
    # A generation that produces longer texts must not get credit for more types.
    short = ["one two three"] * 500
    kept, total = take_token_budget(short, budget=90)
    assert total >= 90
    assert total < 90 + 3  # stops at the first text that crosses the line
    assert len(kept) * 3 == total


def test_budget_met_flag_flags_a_short_corpus():
    stats = lexical_stats(["a b c"], budget=10_000)
    assert stats["budget_met"] is False
    assert stats["budget_actual"] == 3


def test_zipf_slope_steepens_as_the_tail_disappears():
    """A healthy corpus sits near a straight line on log-log. As the tail thins,
    the fitted slope over a fixed rank window gets more negative."""
    from collections import Counter

    def zipf_counts(alpha: float, n_types: int = 2000) -> Counter:
        return Counter({f"w{r}": max(1, round(100_000 / r**alpha)) for r in range(1, n_types + 1)})

    healthy = zipf_slope(zipf_counts(1.0), 10, 500)
    thinned = zipf_slope(zipf_counts(1.5), 10, 500)
    assert healthy["zipf_slope"] == pytest.approx(-1.0, abs=0.05)
    assert thinned["zipf_slope"] < healthy["zipf_slope"]


def test_zipf_slope_declines_to_fit_too_few_ranks():
    from collections import Counter

    assert zipf_slope(Counter({"a": 3, "b": 1}), 10, 500)["zipf_slope"] is None
