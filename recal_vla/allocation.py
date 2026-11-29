# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0

"""Route of the next stage: environment fraction, per-task allocation and WM advantage weight.

Modes: ``recal`` (ReCal-VLA), ``uniform`` (no per-task allocation), ``fixed`` (Fixed Hybrid 1:1
with task-weighted states). "sim" in file and route-key names means the environment; ``seg<N>``
is the stage that ends at GRPO step N.
"""

import argparse
import glob
import json
import os

from recal_vla.calibration import replay_slopes

__all__ = ["task_shares", "fill_to_mean", "build_route", "initial_route"]

MODES = ("recal", "uniform", "fixed")


def task_shares(dump_dir: str, num_tasks: int, group_size: int):
    """Per task: environment groups, informative groups (outcomes not all equal), and the share
    ``(i_t + 1) / (n_t + 2)``, over the stage's environment dumps."""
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
    """Per-task probabilities ``s_t = min(1, c * share_t)`` with the given mean (c by bisection)."""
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
    """Route of the next stage (read by the hybrid env and ``scripts/train_recal.sh``)."""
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
