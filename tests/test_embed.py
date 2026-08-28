"""The embedding frames only mean something on shared axes."""

import numpy as np

from collapsar.embed import fit_projection, spread_stats


def test_one_projection_fitted_on_the_union_preserves_relative_spread():
    rng = np.random.default_rng(0)
    wide = rng.normal(0, 1.0, size=(300, 16))
    narrow = rng.normal(0, 0.1, size=(300, 16))
    proj = fit_projection(np.vstack([wide, narrow]), "pca")
    a, b = proj.transform(wide), proj.transform(narrow)
    # Fitted separately, both clouds would fill their own axes and look alike.
    assert a.std() > 5 * b.std()


def test_spread_stats_shrink_as_the_cloud_contracts():
    rng = np.random.default_rng(0)

    def unit(scale):
        v = rng.normal(0, scale, size=(400, 16))
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    wide = unit(1.0)
    tight = unit(1.0) * 0.02 + unit(1.0)[0]
    tight /= np.linalg.norm(tight, axis=1, keepdims=True)

    w, t = spread_stats(wide), spread_stats(tight)
    assert t["embed_mean_dist_to_centroid"] < w["embed_mean_dist_to_centroid"]
    assert t["embed_mean_pairwise_cosine"] > w["embed_mean_pairwise_cosine"]
    assert t["embed_effective_rank"] < w["embed_effective_rank"]
