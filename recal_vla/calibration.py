# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0

"""Replay-based advantage calibration: the slopes kappa and lambda."""

import math
from collections.abc import Iterable, Sequence

__all__ = ["group_advantage", "replay_slopes"]


def group_advantage(outcomes: Sequence[float]) -> list[float]:
    """GRPO advantage of one group: (y - mean) / std (unbiased std); zeros for a constant group."""
    y = [float(v) for v in outcomes]
    mean = sum(y) / len(y)
    var = sum((v - mean) ** 2 for v in y) / (len(y) - 1)
    return [0.0] * len(y) if var == 0 else [(v - mean) / math.sqrt(var) for v in y]


def replay_slopes(rows: Iterable[dict]) -> tuple[float | None, float | None]:
    """(kappa, lambda) = (sum ab / sum b^2, sum ab / sum a^2) over the rows' group advantages.

    ``b`` and ``a`` are the group-normalized ``y_true`` and ``y_wm`` of each row. Returns
    (None, None) when every replayed group is constant.
    """
    ab = aa = bb = 0.0
    for row in rows:
        b, a = group_advantage(row["y_true"]), group_advantage(row["y_wm"])
        ab += sum(p * q for p, q in zip(a, b))
        aa += sum(q * q for q in a)
        bb += sum(p * p for p in b)
    if aa <= 0 or bb <= 0:
        return None, None
    return ab / bb, ab / aa
