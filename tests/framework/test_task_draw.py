# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0

"""Task-balanced training-state draw (draw_states_by_task in libero_env)."""

import pytest

pytest.importorskip("rlinf", reason="needs the base framework prepared by scripts/setup.sh")

import numpy as np
from rlinf.envs.libero.libero_env import draw_states_by_task

CAND = np.arange(500)
TASK = CAND // 50  # ten tasks, fifty states each


def test_tasks_follow_task_prob():
    prob = np.array([0.4, 0.3, 0.1, 0.1, 0.1, 0, 0, 0, 0, 0])
    out = draw_states_by_task(np.random.default_rng(0), CAND, TASK, prob, 20000)
    freq = np.bincount(out // 50, minlength=10) / len(out)
    assert np.abs(freq - prob).max() < 0.015


def test_states_are_uniform_inside_a_task_and_valid():
    out = draw_states_by_task(np.random.default_rng(1), CAND, TASK, np.eye(10)[3], 20000)
    assert set(out // 50) == {3}
    counts = np.bincount(out - 150, minlength=50)
    assert counts.min() > 0.6 * counts.mean()


def test_tasks_without_states_get_no_weight():
    cand = CAND[TASK != 2]
    out = draw_states_by_task(np.random.default_rng(2), cand, cand // 50, np.full(10, 0.1), 5000)
    assert 2 not in set(out // 50) and set(out).issubset(set(cand))


def test_same_generator_same_draws():
    a = draw_states_by_task(np.random.default_rng(7), CAND, TASK, np.full(10, 0.1), 64)
    b = draw_states_by_task(np.random.default_rng(7), CAND, TASK, np.full(10, 0.1), 64)
    assert (a == b).all()
