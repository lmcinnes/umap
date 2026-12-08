"""Resolution of ``negative_selection_range`` ("auto", int, fraction)."""

import numpy as np
import pytest

from umap import UMAP
from umap.layouts import (
    NEGATIVE_SELECTION_PARAMS,
    resolve_negative_selection_range,
)


def test_default_is_auto():
    assert UMAP().negative_selection_range == "auto"


@pytest.mark.parametrize(
    "n, expected",
    [
        (1, 1),  # off
        (1_999, 1_999),  # the 1,000 floor is over half of n: off
        (2_000, 1_000),  # floor
        (5_000, 1_000),  # floor (15% would be 750)
        (10_000, 1_500),
        (70_000, 10_500),
        (1_000_000, 150_000),
        (1_333_334, 200_000),  # ceiling
        (7_042_386, 200_000),
    ],
)
def test_default_auto_rule(n, expected):
    # 15% of n, clipped to [1,000, 200,000], off when over half of n.
    assert resolve_negative_selection_range(n, "auto") == expected


def test_auto_rule_parameters():
    defaults = dict(NEGATIVE_SELECTION_PARAMS)
    params = dict(c=100.0, beta=0.5, floor=1_000, ceiling=50_000, max_fraction=0.5)
    # c * sqrt(n): 100 * 1000 = 100,000 -> capped at the 50,000 ceiling.
    assert resolve_negative_selection_range(1_000_000, "auto", params) == 50_000
    # 100 * 300 = 30,000 of 90,000 is below max_fraction: active window.
    assert resolve_negative_selection_range(90_000, "auto", params) == 30_000
    # 100 * 100 = 10,000 of 10,000 is above max_fraction: switched off.
    assert resolve_negative_selection_range(10_000, "auto", params) == 10_000
    # The floor applies before the max_fraction switch.
    assert resolve_negative_selection_range(1_000_000, "auto", {**params, "c": 0.1}) == 1_000
    # Overrides do not leak into the module defaults.
    assert NEGATIVE_SELECTION_PARAMS == defaults


def test_beta_zero_is_a_constant_fraction():
    params = dict(c=0.25, beta=0.0, floor=1, max_fraction=1.0)
    for n in (4_000, 40_000, 400_000):
        assert resolve_negative_selection_range(n, "auto", params) == n // 4


def test_int_is_an_absolute_count():
    assert resolve_negative_selection_range(10_000, 500) == 500
    assert resolve_negative_selection_range(10_000, np.int64(500)) == 500
    assert resolve_negative_selection_range(300, 500) == 300


def test_float_is_a_fraction():
    assert resolve_negative_selection_range(10_000, 0.25) == 2_500
    assert resolve_negative_selection_range(10_000, np.float32(0.5)) == 5_000
    assert resolve_negative_selection_range(10_000, 1.0) == 10_000
    assert resolve_negative_selection_range(3, 1e-6) == 1


@pytest.mark.parametrize("bad", ["fixed", True, 0, -5, 0.0, 1.5, -0.1, None, [1]])
def test_invalid_values_rejected(bad):
    with pytest.raises(ValueError, match="negative_selection_range"):
        resolve_negative_selection_range(1_000, bad)


def test_umap_validates_negative_selection_range():
    data = np.random.RandomState(0).normal(size=(60, 4)).astype(np.float32)
    with pytest.raises(ValueError, match="negative_selection_range"):
        UMAP(
            negative_selection_range=2.0, compatibility_layout=False, n_epochs=5
        ).fit(data)
