# Copyright 2026 The ReCal-VLA Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Replay-based advantage calibration.

At a stage end the world model replays held-out environment groups: same initial frame,
same recorded actions. Each replayed group gives two outcome vectors of length M (the group
size): ``y_true`` from the environment and ``y_wm`` judged by the WM's reward model. Both are
normalized within the group as in GRPO, giving ``b`` (environment) and ``a`` (WM) advantages.
Two regression slopes through the origin summarize how well WM advantages track environment
advantages:

    kappa  = sum(a * b) / sum(b * b)   reverse slope: how much of an environment update the WM
                                       reproduces
    lambda = sum(a * b) / sum(a * a)   forward slope: the MSE-optimal scale of a WM advantage

Groups with all-equal outcomes have zero advantage and add nothing to either sum.
"""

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
    """(kappa, lambda) over replay rows ``{"y_true": [...], "y_wm": [...]}``.

    Returns (None, None) when nothing was measured (every replayed group constant).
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
