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

"""Training data of one (optional) WM refresh, as symlinks in the WM-trainer layout.

Train: every environment episode dumped since the last refresh (stages after the newest
``<wm_dir>/decision_seg<N>.json`` marked done), plus a replay of ``--replay-frac`` x that many
older episodes. Validation: the held-out worker of the recent stages. The held-out worker is never
used for training, so the replay calibration measures the WM on episodes it has not seen.

usage: python -m recal_vla.refresh_data --dump <sim_dump> --wm-dir <wm> --step N --out <dir>
           [--replay-frac 0.25] [--seed N] [--held-out w07]
prints a JSON summary (episode-block and trajectory counts).
"""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np


def _stage_end(segment: Path) -> int | None:
    """GRPO step at which a ``seg<N>`` dump directory ends, or None for other names."""
    suffix = segment.name[3:]
    return int(suffix) if suffix.isdigit() else None


def _done_boundaries(wm_dir: Path, step: int) -> list[int]:
    """Stage ends before ``step`` whose ``decision_seg<N>.json`` is marked done."""
    out = []
    for f in wm_dir.glob("decision_seg*.json"):
        n = int(f.stem.split("seg")[-1])
        if n < step and json.loads(f.read_text()).get("done"):
            out.append(n)
    return out


def _traj_count(ep_dirs) -> int:
    """Number of trajectories (environments) in the given episode-block directories."""
    return sum(int(np.load(Path(e) / "rgb.npy", mmap_mode="r").shape[1]) for e in ep_dirs)


def build(dump, wm_dir, step, out, replay_frac=0.25, seed=0, held_out="w07") -> dict:
    """Write the refresh data of the stage that ends at ``step`` into ``out``; return a summary."""
    dump, wm_dir, out = Path(dump), Path(wm_dir), Path(out)
    step = int(step)
    if out.exists():
        raise SystemExit(f"refusing to replace existing refresh data: {out}")
    since = max(_done_boundaries(wm_dir, step), default=0)

    # Recent stages: training workers -> train_data, held-out worker -> val_data.
    recent = [
        d
        for d in sorted(dump.glob("seg*"))
        if _stage_end(d) is not None and since < _stage_end(d) <= step
    ]
    (out / "train_data").mkdir(parents=True)
    (out / "val_data").mkdir()
    train_eps = []
    for segment in recent:
        for w in sorted(segment.glob("w*")):
            eps = sorted(w.glob("ep*"))
            if not eps:
                continue
            split = "val_data" if w.name == held_out else "train_data"
            os.symlink(w.resolve(), out / split / f"{segment.name}_{w.name}")
            if split == "train_data":
                train_eps += eps
    if not train_eps or not any((out / "val_data").iterdir()):
        raise SystemExit(
            "a refresh needs environment episodes from both training and held-out workers"
        )

    # Replay of older training episodes, to keep the WM from forgetting earlier stages.
    pool = []
    for segment in sorted(dump.glob("seg*")):
        if _stage_end(segment) is not None and _stage_end(segment) <= since:
            for w in sorted(segment.glob("w*")):
                if w.name != held_out:
                    pool += [(segment.name, w.name, e) for e in sorted(w.glob("ep*"))]
    n_replay = min(len(pool), int(round(replay_frac * len(train_eps))))
    chosen = random.Random(int(seed)).sample(pool, n_replay) if n_replay else []
    if chosen:
        replay_dir = out / "train_data" / "replay"
        replay_dir.mkdir()
        for segment_name, worker_name, ep in chosen:
            os.symlink(ep.resolve(), replay_dir / f"{segment_name}_{worker_name}_{ep.name}")

    summary = {
        "recent_ep_dirs": len(train_eps),
        "replay_ep_dirs": n_replay,
        "replay_pool": len(pool),
        "recent_traj": _traj_count(train_eps),
        "replay_traj": _traj_count([c[2] for c in chosen]),
    }
    summary["train_traj"] = summary["recent_traj"] + summary["replay_traj"]
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dump", required=True, help="environment dumps of the run (<run>/sim_dump)"
    )
    parser.add_argument("--wm-dir", required=True, help="the run's WM directory (<run>/wm)")
    parser.add_argument("--step", type=int, required=True, help="GRPO step the stage ends at")
    parser.add_argument("--out", required=True, help="new directory for the refresh data")
    parser.add_argument("--replay-frac", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--held-out", default="w07")
    args = parser.parse_args(argv)
    summary = build(
        args.dump, args.wm_dir, args.step, args.out, args.replay_frac, args.seed, args.held_out
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
