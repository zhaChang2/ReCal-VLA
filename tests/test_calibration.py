# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0

import pytest

from recal_vla.calibration import group_advantage, replay_slopes


def test_group_advantage_is_grpo_normalization():
    a = group_advantage([1, 0, 1, 0])
    assert sum(a) == pytest.approx(0.0) and a[0] == pytest.approx(-a[1])
    assert group_advantage([1, 1, 1, 1]) == [0.0] * 4


def test_identical_wm_gives_unit_slopes():
    rows = [{"y_true": [1, 0, 0, 1, 1, 0, 0, 0], "y_wm": [1, 0, 0, 1, 1, 0, 0, 0]}] * 3
    assert replay_slopes(rows) == (pytest.approx(1.0), pytest.approx(1.0))


def test_shared_offset_cancels():
    # the WM judges one extra success in every group (an offset): advantages still correlate
    rows = [{"y_true": [1, 0, 0, 0, 0, 0, 0, 0], "y_wm": [1, 1, 0, 0, 0, 0, 0, 0]}]
    kappa, lam = replay_slopes(rows)
    assert 0 < kappa < 1 and 0 < lam < 1


def test_flipped_ranking_gives_negative_slopes_and_constant_groups_are_unmeasured():
    rows = [{"y_true": [1, 0, 1, 0], "y_wm": [0, 1, 0, 1]}]
    kappa, lam = replay_slopes(rows)
    assert kappa == pytest.approx(-1.0) and lam == pytest.approx(-1.0)
    assert replay_slopes([{"y_true": [1, 1], "y_wm": [0, 1]}]) == (None, None)
