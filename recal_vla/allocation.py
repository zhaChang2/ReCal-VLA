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

"""Environment fraction, per-task allocation and WM advantage weight of the next stage (the route).

Inputs: the environment groups dumped in the stage just trained, the replay rows of the WM that
will serve the next stage, and the previous route.

Per-task signal share. A group of task t is informative when its M outcomes are not all equal
(a constant group has zero GRPO advantage). With i_t informative groups out of n_t,
``share_t = (i_t + 1) / (n_t + 2)`` (posterior mean under a uniform prior), so a task with few or
no environment groups keeps a nonzero share.

Modes (``--mode``):
  recal        ReCal-VLA. Environment fraction p = clip(1 - kappa, p_min, 1) with
               p_min = 1 / (stage steps x rollout epochs); per-task environment probability
               s_t = min(1, c share_t) with c set so that mean_t s_t = p; WM advantage weight
               w = max(lambda, 0).
  uniform      Ablation without per-task allocation: s_t = p for every task (same p and w).
  fixed        Fixed Hybrid (1:1) with task-weighted states: every state runs one environment
               and one WM group, states drawn by task with probability share_t / sum(share); w = 1.

The hybrid env reads ``p_wm[t] = 1 - s_t / 2`` (a state of task t runs its environment group with
probability s_t, else two WM groups) and, for ``fixed``, ``task_prob``.
When the replay measured nothing (all replayed groups constant), the previous mean environment
probability and weight are kept.

Naming: "sim" in file names and route keys (``sim_dump``, ``sim_prob``) means the environment
(the LIBERO simulator); "seg<N>" is the stage that ends at GRPO step N.
"""

import argparse
import glob
import json
import os

from recal_vla.calibration import replay_slopes

__all__ = ["task_shares", "fill_to_mean", "build_route", "initial_route"]

MODES = ("recal", "uniform", "fixed")


def task_shares(dump_dir: str, num_tasks: int, group_size: int):
    """Per-task signal share of one stage, over every worker's environment dumps.

    Returns ``(groups, informative, share)``: per task, the number of environment groups, how many
    of them were informative (outcomes not all equal), and ``share_t = (i_t + 1) / (n_t + 2)``.
    """
    groups = [0] * num_tasks
    informative = [0] * num_tasks
    for meta_path in glob.glob(os.path.join(dump_dir, "w*", "ep*", "meta.json")):
        with open(meta_path) as f:
            meta = json.load(f)
        outcomes, tasks = meta["y_true"], meta["task_ids"]
        for first in range(0, len(outcomes) - group_size + 1, group_size):
            task = int(tasks[first])
            group = outcomes[first : first + group_size]
            groups[task] += 1
            informative[task] += len({bool(v) for v in group}) > 1
    share = [(informative[t] + 1) / (groups[t] + 2) for t in range(num_tasks)]
    return groups, informative, share


def fill_to_mean(share: list[float], mean: float) -> list[float]:
    """Per-task probabilities ``s_t = min(1, c * share_t)`` whose mean is ``mean`` (0 < mean <= 1).

    The scale ``c`` is found by bisection.
    """
    if mean >= 1.0:
        return [1.0] * len(share)
    lo, hi = 0.0, 1.0 / min(share)
    for _ in range(200):
        c = (lo + hi) / 2
        if sum(min(1.0, c * x) for x in share) / len(share) < mean:
            lo = c
        else:
            hi = c
    return [min(1.0, hi * x) for x in share]


def initial_route(num_tasks: int, rollout_epoch: int) -> dict:
    """Route of the first stage: 1:1 layout (one environment and one WM group per state), w = 1."""
    return {
        "mode": "initial",
        "rollout_epoch": rollout_epoch,
        "p_wm": [0.5] * num_tasks,
        "sim_prob": [1.0] * num_tasks,
        "wm_adv_weight": 1.0,
        "kappa": None,
        "lambda": None,
    }


def build_route(
    mode: str,
    dump_dir: str,
    rows: list[dict],
    previous: dict,
    rollout_epoch: int,
    stage_steps: int,
    num_tasks: int = 10,
    workers: int = 8,
    group_size: int = 8,
) -> dict:
    """Route of the next stage.

    Args:
        mode: ``recal``, ``uniform`` or ``fixed`` (see the module docstring).
        dump_dir: environment dumps of the stage just trained (``<sim_dump>/seg<N>``).
        rows: replay rows of the WM that serves the next stage (ignored by ``fixed``).
        previous: route of the stage just trained (fallback when the replay measured nothing).
        rollout_epoch: rollout epochs per GRPO step.
        stage_steps: GRPO steps per stage (sets the floor of the environment fraction).
        num_tasks, workers, group_size: suite and layout sizes.

    Returns:
        The route dict read by the hybrid env and by ``scripts/train_recal.sh``. The key names
        (``sim_prob`` = per-task environment probability ``s_t``, ``p_wm``, ``wm_adv_weight`` = w)
        are part of that interface.
    """
    groups, informative, share = task_shares(dump_dir, num_tasks, group_size)
    route = {
        "mode": mode,
        "rollout_epoch": rollout_epoch,
        "share": share,
        "sim_groups_per_task": groups,
        "informative_per_task": informative,
    }

    if mode == "fixed":
        total = sum(share)
        route.update(
            {
                "p_wm": [0.5] * num_tasks,
                "task_prob": [x / total for x in share],
                "wm_adv_weight": 1.0,
                "kappa": None,
                "sim_prob": [1.0] * num_tasks,
                "lambda": None,
            }
        )
    elif mode in ("recal", "uniform"):
        kappa, lam = replay_slopes(rows)
        if kappa is None:
            # Nothing measured: keep the previous stage's mean environment probability and weight.
            env_fraction = sum(previous.get("sim_prob", [1.0] * num_tasks)) / num_tasks
            weight = float(previous.get("wm_adv_weight", 1.0))
        else:
            floor = 1.0 / (stage_steps * rollout_epoch)
            env_fraction = min(1.0, max(floor, 1.0 - kappa))
            weight = max(lam, 0.0)
        if mode == "recal":
            env_prob = fill_to_mean(share, env_fraction)
        else:
            env_prob = [env_fraction] * num_tasks
        route.update(
            {
                "p_wm": [1 - x / 2 for x in env_prob],
                "sim_prob": env_prob,
                "wm_adv_weight": weight,
                "kappa": kappa,
                "groups": len(rows),
                "lambda": lam,
            }
        )
    else:
        raise ValueError(f"unknown mode {mode!r}, expected one of {MODES}")

    slots = workers * rollout_epoch  # one initial state per env worker and rollout epoch
    mean_env_prob = sum(route["sim_prob"]) / num_tasks
    route["sim_traj_per_step"] = slots * mean_env_prob * group_size
    route["wm_traj_per_step"] = slots * 2 * group_size - route["sim_traj_per_step"]
    return route


def _read_rows(path: str | None) -> list[dict]:
    if not path or path == "-":
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def _format(value: float | None) -> str:
    return "nan" if value is None else f"{value:.4f}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser("init", help="route of the first stage (1:1, w = 1)")
    init.add_argument("--out", required=True)
    init.add_argument("--rollout-epoch", type=int, default=2)
    init.add_argument("--num-tasks", type=int, default=10)

    nxt = sub.add_parser("next", help="route of the next stage")
    nxt.add_argument("--mode", choices=MODES, required=True)
    nxt.add_argument(
        "--dump",
        required=True,
        help="environment dumps of the stage just trained (<sim_dump>/seg<N>)",
    )
    nxt.add_argument(
        "--rows", default="-", help="replay rows (jsonl) of the WM serving the next stage, or -"
    )
    nxt.add_argument("--previous", required=True, help="route json of the stage just trained")
    nxt.add_argument("--stage-steps", type=int, required=True)
    nxt.add_argument("--rollout-epoch", type=int, default=2)
    nxt.add_argument("--num-tasks", type=int, default=10)
    nxt.add_argument("--workers", type=int, default=8)
    nxt.add_argument("--group-size", type=int, default=8)
    nxt.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.cmd == "init":
        route = initial_route(args.num_tasks, args.rollout_epoch)
    else:
        with open(args.previous) as f:
            previous = json.load(f)
        route = build_route(
            args.mode,
            args.dump,
            _read_rows(args.rows),
            previous,
            args.rollout_epoch,
            args.stage_steps,
            args.num_tasks,
            args.workers,
            args.group_size,
        )

    tmp = args.out + ".tmp"  # write-then-rename: a crash never leaves a half-written route
    with open(tmp, "w") as f:
        json.dump(route, f)
    os.replace(tmp, args.out)

    env_fraction = sum(route["sim_prob"]) / len(route["sim_prob"])
    print(
        f"kappa={_format(route['kappa'])} lambda={_format(route['lambda'])} "
        f"env_fraction={env_fraction:.4f} w={route['wm_adv_weight']:.4f}"
    )


if __name__ == "__main__":
    main()
