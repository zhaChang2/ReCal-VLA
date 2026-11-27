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

"""Replay held-out environment groups through one world model (stage-end calibration data).

The WM refresh never trains on the held-out env worker (``--held-out``, default ``w07``). Each of
its dumped groups gives the first environment frame, the instruction and the recorded actions; the
WM renders the episode open loop from them and its reward model judges success. One jsonl row per
group: ``{"y_true": [...], "y_wm": [...], "task_id", "path", "slot", "version"}``. Newest stage
first, so a time limit drops the oldest groups. No new environment interaction is needed.

Needs the base framework prepared by scripts/setup.sh on PYTHONPATH (see README).

usage: python -m recal_vla.replay --config <run config.yaml> --dump <sim_dump> --wm <WM dir>
           --name <version> --out <jsonl> --minutes M [--part I --parts K]
"""

import argparse
import glob
import json
import os
import time

import numpy as np


def load_groups(dump: str, held_out: str, group_size: int) -> list[dict]:
    """Every dumped group of the held-out worker, newest stage first."""
    groups = []
    segments = sorted(
        glob.glob(os.path.join(dump, "seg*")), key=lambda d: -int(os.path.basename(d)[3:])
    )
    for segment in segments:
        for path in sorted(glob.glob(os.path.join(segment, held_out, "ep*"))):
            with open(os.path.join(path, "meta.json")) as f:
                meta = json.load(f)
            for slot in range(len(meta["y_true"]) // group_size):
                first = slot * group_size
                groups.append(
                    {
                        "path": path,
                        "slot": slot,
                        "task": meta["instructions"][first],
                        "task_id": meta["task_ids"][first],
                        "y_true": meta["y_true"][first : first + group_size],
                    }
                )
    return groups


def build_env(config: str, wm_dir: str, group_size: int):
    """A Wan WM env of one group, configured like the WM half of the run's hybrid train env."""
    import torch
    from omegaconf import OmegaConf
    from rlinf.envs.world_model.world_model_wan_env import WanEnv
    from rlinf.scheduler import Worker

    from recal_vla.envs.hybrid_env import _SHARED_KEYS

    Worker.torch_device_type = "cuda"
    full = OmegaConf.load(config)
    full.env.train.wm.wan_wm_hf_ckpt_path = wm_dir  # the reward model path follows it
    train = OmegaConf.to_container(full.env.train, resolve=True)
    sub = train["wm"]
    for key in _SHARED_KEYS:
        if key in train:
            sub[key] = train[key]
    sub["video_cfg"] = dict(train["video_cfg"], save_video=False)
    torch.manual_seed(0)
    return WanEnv(OmegaConf.create(sub), group_size, 0, 1)


def replay(env, group: dict, frame_dataset, group_size: int) -> list[bool]:
    """WM success judgment of every rollout of one group, replayed open loop from its first
    frame."""
    import torch

    rgb = np.load(os.path.join(group["path"], "rgb.npy"), mmap_mode="r")
    actions = np.load(os.path.join(group["path"], "actions.npy"), mmap_mode="r")
    envs = np.arange(group_size) + group["slot"] * group_size
    chunk = int(env.cfg.chunk)
    env.dataset = frame_dataset(
        torch.as_tensor(np.array(rgb[0, envs])), [group["task"]] * group_size
    )
    env.is_start = False
    env.reset(episode_indices=np.arange(group_size))
    seen = torch.zeros(group_size, dtype=torch.bool)
    for k in range((rgb.shape[0] - 1) // chunk):  # actions[t] produced frame t
        step = np.array(actions[1 + chunk * k : 1 + chunk * (k + 1)][:, envs])
        _, _, _, _, infos = env.chunk_step(torch.as_tensor(step).permute(1, 0, 2))
        seen |= torch.as_tensor(infos[-1]["episode"]["success_once"]).bool().cpu()
    return [bool(x) for x in seen]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True, help="the run's composed config.yaml")
    parser.add_argument(
        "--dump", required=True, help="environment dumps of the run (<run>/sim_dump)"
    )
    parser.add_argument("--wm", required=True, help="WM directory to replay through")
    parser.add_argument("--name", required=True, help="WM version tag written into every row")
    parser.add_argument("--out", required=True, help="jsonl file the rows are appended to")
    parser.add_argument("--part", type=int, default=0, help="index of this part (one per GPU)")
    parser.add_argument("--parts", type=int, default=1, help="number of parts")
    parser.add_argument("--minutes", type=float, required=True, help="time limit of this part")
    parser.add_argument(
        "--held-out", default="w07", help="env worker whose dumps the WM never trains on"
    )
    parser.add_argument("--group-size", type=int, default=8)
    args = parser.parse_args(argv)

    from recal_vla.envs.hybrid_env import _FrameDataset

    groups = load_groups(args.dump, args.held_out, args.group_size)[args.part :: args.parts]
    env = build_env(args.config, args.wm, args.group_size)
    end = time.time() + 60 * args.minutes
    with open(args.out, "a") as f:
        for group in groups:
            if time.time() > end:
                break
            row = {k: group[k] for k in ("path", "slot", "task_id", "y_true")}
            row.update(version=args.name, y_wm=replay(env, group, _FrameDataset, args.group_size))
            f.write(json.dumps(row) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
