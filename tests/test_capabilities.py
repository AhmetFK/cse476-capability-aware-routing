"""Tests for capability matching, aggregation and popularity."""

import numpy as np

from capnet.capabilities import Catalog, aggregate, covers, matches, parent
from capnet.simulation import load_config

OD, IC, TR = "vision/object_detection", "vision/image_captioning", "language/translation"


def test_parent():
    assert parent(OD) == "vision"
    assert parent("vision/*") == "vision"
    assert parent("vision") == ""


def test_exact_and_prefix_match():
    assert matches(OD, OD)
    assert matches(OD, "vision/*")      # aggregate route serves a specific request
    assert matches("vision/*", OD)      # "any vision agent" served by a specific route
    assert not matches(OD, IC)
    assert not matches(TR, "vision/*")


def test_prefix_respects_name_boundary():
    assert not covers("vision/object/*", OD)  # 'vision/object' is not a path prefix of OD
    assert not covers("vis/*", OD)
    assert covers("vision/*", OD)


def test_aggregate():
    assert aggregate([OD, IC, TR]) == ["language/translation", "vision/*"]
    assert aggregate([OD, "vision/*"]) == ["vision/*"]  # already-aggregated input merges
    assert aggregate([TR]) == [TR]                       # single member stays specific
    assert aggregate([]) == []


def test_catalog_popularity_is_zipf():
    cat = Catalog.from_config(load_config("configs/base.yaml"))
    assert len(cat.names) == 5
    assert np.isclose(cat.popularity.sum(), 1.0)
    assert np.all(np.diff(cat.popularity) < 0)  # rank 1 most popular


def test_catalog_sampling_follows_popularity():
    cat = Catalog.from_config(load_config("configs/base.yaml"))
    rng = np.random.default_rng(0)
    draws = [cat.sample(rng) for _ in range(20000)]
    freq = np.array([draws.count(n) for n in cat.names]) / len(draws)
    assert np.allclose(freq, cat.popularity, atol=0.02)
