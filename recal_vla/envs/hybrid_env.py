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

"""LIBERO simulator and Wan world model side by side, sharing initial states.

Env layout per worker: ``[sim groups | WM groups]``. WM group ``g`` starts from the t0 frame
that the simulator rendered for sim group ``g % num_sim_groups``, so every WM group has a
paired simulator group on the same initial state. GRPO groups are contiguous blocks of
``group_size`` envs, so they never mix sources (per-source normalization).

Routed layout (``route.file`` set; ReCal-VLA): one initial state per worker and rollout epoch.
The route file is written at every stage boundary by ``recal_vla.allocation`` and holds, per
task t, ``p_wm[t] = 1 - s_t / 2`` where ``s_t`` is the per-task environment probability. A
state of task t collects its simulator group with probability ``s_t = 2 (1 - p_wm[t])`` (plus
its paired WM group), otherwise it runs two WM groups. ``task_prob`` (optional) draws the
training states by task instead of uniformly (the Fixed-Hybrid + task-balancing control).

``dump_sim_dir`` writes every simulator group as episodes in the WM-trainer layout
(``<dir>/w<rank>/ep<k>/{rgb,actions,success}.npy, meta.json``): the data of the WM refresh and
of the stage-end replay calibration.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict
from rlinf.envs.libero.libero_env import LiberoEnv
from rlinf.envs.world_model.world_model_wan_env import WanEnv

__all__ = ["HybridLiberoWanEnv"]

# Keys shared by both sub-envs; the hybrid config is the single source of truth.
_SHARED_KEYS = (
    "group_size",
    "auto_reset",
    "ignore_terminations",
    "max_episode_steps",
    "max_steps_per_rollout_epoch",
    "reward_coef",
    "use_rel_reward",
    "use_fixed_reset_state_ids",
    "reset_gripper_open",
    "seed",
    "is_eval",
)


class _FrameDataset:
    """Stand-in for NpyTrajectoryDatasetWrapper: one single-frame episode per WM env."""

    def __init__(self, frames: torch.Tensor, tasks: list[str]):
        # frames: uint8 [N, H, W, 3] -> float [N, 3, H, W] in [0, 1], as the npy wrapper yields
        self.images = frames.permute(0, 3, 1, 2).float() / 255.0
        self.tasks = tasks

    def __len__(self):
        return len(self.tasks)

    def __getitem__(self, index):
        return {
            "start_items": [{"image": self.images[index].clone()}],
            "target_items": [],  # single-frame start, no KIR history
            "task": self.tasks[index],
        }


class HybridLiberoWanEnv:
    """One env worker's LIBERO simulator block and Wan WM block, exposed as one batched env.

    Envs ``[0, num_sim_envs)`` are simulator envs and the rest are WM envs; ``is_sim`` marks them
    for the per-source advantage weight. The interface (``reset``, ``chunk_step``, ``offload``,
    ``onload``, ``is_start``, ...) is the one the framework's env worker expects.
    """

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        self.cfg = cfg
        route = cfg.get("route", None) or {}
        self._route = None
        self._task_prob = None
        if route:
            table = json.loads(Path(route["file"]).read_text())
            self._route = np.clip(np.asarray(table["p_wm"], dtype=float), 0.0, 1.0)
            if table.get("task_prob") is not None:
                self._task_prob = np.asarray(table["task_prob"], dtype=float)
                assert len(self._task_prob) == len(self._route) and self._task_prob.min() >= 0, (
                    self._task_prob
                )
            # one stream per (seed, worker, stage): a rerun of a stage draws the same layout
            self._route_rng = np.random.default_rng(
                [int(cfg.get("seed", 0)), seed_offset, int(route.get("segment", 0))]
            )
            assert cfg.num_sim_groups == cfg.num_wm_groups == 1, "routing places one state per slot"
        self.group_size = cfg.group_size
        self.num_sim_envs = cfg.num_sim_groups * self.group_size
        self.num_wm_envs = cfg.num_wm_groups * self.group_size
        assert self.num_sim_envs + self.num_wm_envs == num_envs, (
            f"num_envs {num_envs} != (num_sim_groups + num_wm_groups) * group_size "
            f"= {self.num_sim_envs} + {self.num_wm_envs}"
        )
        assert cfg.num_sim_groups > 0 and cfg.num_wm_groups > 0
        assert not cfg.auto_reset, "paired starts are only defined per rollout epoch"
        self.num_envs = num_envs
        # Sim steps in LIBERO subprocesses (pipe wait releases the GIL) while the WM uses the GPU.
        self._pool = ThreadPoolExecutor(1) if cfg.get("parallel_chunk_step", False) else None

        sim_cfg, wm_cfg = self._sub_cfg(cfg.sim), self._sub_cfg(cfg.wm)
        self.sim = LiberoEnv(
            sim_cfg, self.num_sim_envs, seed_offset, total_num_processes, worker_info
        )
        if self._task_prob is not None:
            self.sim.set_task_prob(self._task_prob)
        self.wm = WanEnv(
            wm_cfg,
            self.num_wm_envs,
            seed_offset,
            total_num_processes,
            worker_info=worker_info,
        )
        # Sim group feeding each WM env's start frame.
        wm_group = np.arange(self.num_wm_envs) // self.group_size
        self.wm_source_env = (wm_group % cfg.num_sim_groups) * self.group_size
        self.is_sim = torch.cat([torch.ones(self.num_sim_envs), torch.zeros(self.num_wm_envs)])
        # Optional dump of the simulator block's episodes as WM fine-tuning / calibration data
        # (layout: <dir>/w<rank>/ep<k>/{rgb,actions,success}.npy + meta.json).
        dump_dir = cfg.get("dump_sim_dir", None)
        self._dump_dir = Path(dump_dir) / f"w{seed_offset:02d}" if dump_dir else None
        self._dump_frames, self._dump_actions, self._dump_success = None, None, None
        self._dump_meta = None
        self._dump_count = 0
        # Keep one rollout epoch in every N (whole epochs, so success/failure stay unselected).
        self._dump_every = int(cfg.get("dump_every_n_resets", 1))
        self._num_resets = 0
        if self._dump_dir is not None:
            if self.sim.ignore_terminations or self.sim.auto_reset:
                raise ValueError("labelled sim dumps require raw terminations and no auto reset")
            self._dump_dir.mkdir(parents=True, exist_ok=True)
            # Continue numbering after a restart so earlier segments are never overwritten.
            self._dump_count = len(list(self._dump_dir.glob("ep*")))

    @property
    def routed(self):
        return self._route is not None

    def _sub_cfg(self, sub):
        sub = OmegaConf.create(OmegaConf.to_container(sub, resolve=True))
        with open_dict(sub):
            for key in _SHARED_KEYS:
                if key in self.cfg:
                    sub[key] = self.cfg[key]
            sub.video_cfg = OmegaConf.to_container(self.cfg.video_cfg, resolve=True)
            sub.video_cfg["save_video"] = False
        return sub

    @property
    def is_start(self):
        return self.sim.is_start

    @is_start.setter
    def is_start(self, value):
        self.sim.is_start = value
        self.wm.is_start = value

    @property
    def elapsed_steps(self):
        if self.routed and self.num_sim_envs == 0:
            return self.wm.elapsed_steps[: self.num_wm_envs]
        return self.sim.elapsed_steps

    def _set_routed_layout(self):
        """Draw this epoch's layout: sim + WM group with probability s_t, else two WM groups."""
        # finish_rollout drew this epoch's state already; its task sets the chance of a sim group
        task = int(self._sim_task_ids()[0])
        active = bool(self._route_rng.random() < 2.0 * (1.0 - self._route[task]))
        self.num_sim_envs = self.group_size if active else 0
        self.num_wm_envs = self.num_envs - self.num_sim_envs
        self.wm_source_env = np.zeros(self.num_wm_envs, dtype=np.int64)
        self.is_sim = torch.cat([torch.ones(self.num_sim_envs), torch.zeros(self.num_wm_envs)])
        self.wm.resize_batch(self.num_wm_envs)

    @property
    def info_logging_keys(self):
        return []

    def update_reset_state_ids(self):
        self.sim.update_reset_state_ids()

    def reset(self, env_idx=None, **kwargs):
        assert env_idx is None, "hybrid env only supports full resets"
        if self.routed:
            self._set_routed_layout()
        sim_obs, _ = self.sim.reset()
        if self._dump_dir is not None:
            self._flush_dump()
            if self.num_sim_envs and self._num_resets % self._dump_every == 0:
                self._dump_frames = [_np_uint8(sim_obs["main_images"])]
                # actions[t] is the action that produced frame t; the dataset overwrites t=0
                self._dump_actions = [np.zeros((self.num_sim_envs, 7), dtype=np.float32)]
                self._dump_success = [np.zeros(self.num_sim_envs, dtype=bool)]
                # task and instruction (perturbed under LIBERO-PRO) of each env, for the WM replay
                self._dump_meta = {
                    "task_ids": [int(t) for t in self._sim_task_ids()[: self.num_sim_envs]],
                    "instructions": [
                        str(x) for x in sim_obs["task_descriptions"][: self.num_sim_envs]
                    ],
                }
            self._num_resets += 1
        src = self.wm_source_env
        frames = sim_obs["main_images"][src]
        tasks = [sim_obs["task_descriptions"][i] for i in src]
        self.wm.dataset = _FrameDataset(frames, tasks)
        self.wm.is_start = False  # explicit episode_indices below
        wm_obs, _ = self.wm.reset(episode_indices=np.arange(len(src)))
        return self._merge_obs(_head(sim_obs, self.num_sim_envs), wm_obs), {}

    def chunk_step(self, chunk_actions):
        n = self.num_sim_envs
        wm_actions = chunk_actions[n:]
        if self.routed and n == 0:
            obs, rew, term, trunc, infos = self.wm.chunk_step(wm_actions)
            # A reset renders the shared start; inactive sim groups execute no action chunks.
            return (
                [obs[-1]],
                rew,
                term,
                trunc,
                [
                    {
                        "episode": {
                            key: infos[-1]["episode"][key]
                            for key in ("success_once", "return", "episode_len", "reward")
                        }
                    }
                ],
            )
        if self._pool is None:
            sim_out = self.sim.chunk_step(chunk_actions[:n])
            wm_out = self.wm.chunk_step(wm_actions)
        else:
            sim_future = self._pool.submit(self.sim.chunk_step, chunk_actions[:n])
            try:
                wm_out = self.wm.chunk_step(wm_actions)
            finally:
                sim_out = sim_future.result()
        sim_obs_list, sim_rew, sim_term, sim_trunc, sim_infos = sim_out
        wm_obs_list, wm_rew, wm_term, wm_trunc, wm_infos = wm_out
        if self._dump_frames is not None:
            sim_actions = np.asarray(torch.as_tensor(chunk_actions[:n]).float().cpu())
            for i, step_obs in enumerate(sim_obs_list):
                self._dump_frames.append(_np_uint8(step_obs["main_images"]))
                self._dump_actions.append(sim_actions[:, i, :7])
                self._dump_success.append(sim_term[:, i].detach().cpu().numpy().astype(bool))
            # Write as soon as the episode is complete: the last rollout epoch before a
            # segment ends is never followed by another reset.
            if len(self._dump_frames) - 1 >= self.cfg.max_episode_steps:
                self._flush_dump()
        obs = self._merge_obs(sim_obs_list[-1], wm_obs_list[-1])
        infos = self._merge_infos(sim_infos[-1], wm_infos[-1])
        return (
            [obs],
            _cat(sim_rew, wm_rew).float(),
            _cat(sim_term, wm_term),
            _cat(sim_trunc, wm_trunc),
            [infos],
        )

    def _merge_obs(self, sim_obs, wm_obs):
        """Concatenate simulator and WM observations (WM envs get zero proprioceptive states)."""
        sim_states = sim_obs["states"].float().cpu()
        return {
            "main_images": _cat(sim_obs["main_images"], wm_obs["main_images"]),
            "wrist_images": None,  # WM has no wrist view; OFT here uses one image
            "states": torch.cat(
                [sim_states, sim_states.new_zeros(self.num_wm_envs, sim_states.shape[1])]
            ),
            "task_descriptions": list(sim_obs["task_descriptions"])
            + list(wm_obs["task_descriptions"]),
        }

    def _merge_infos(self, sim_info, wm_info):
        """Concatenate the per-env episode statistics of both blocks."""
        sim_ep, wm_ep = sim_info["episode"], wm_info["episode"]
        episode = {
            key: _cat(sim_ep[key], wm_ep[key]).float()
            for key in ("success_once", "return", "episode_len", "reward")
        }
        if self.routed:
            return {"episode": episode}
        sim_success = sim_ep["success_once"].float().cpu()
        wm_success = wm_ep["success_once"].float().cpu()
        episode["sim_success_once"] = sim_success
        episode["wm_success_once"] = wm_success
        # Per WM group: WM-judged success rate minus its paired sim group's true rate.
        g = self.group_size
        wm_rate = wm_success.view(-1, g).mean(dim=1)
        sim_rate = sim_success.view(-1, g).mean(dim=1)
        paired_sim = sim_rate[torch.as_tensor(self.wm_source_env[::g] // g)]
        episode["pair_gap"] = wm_rate - paired_sim
        return {"episode": episode}

    def offload(self):
        self.wm.offload()

    def onload(self):
        self.wm.onload()

    def _flush_dump(self):
        """Write the finished episode block; tmp dir + rename so readers never see partial files."""
        if not self._dump_frames or len(self._dump_frames) < 2:
            return
        final = self._dump_dir / f"ep{self._dump_count:05d}"
        tmp = self._dump_dir / f".tmp_ep{self._dump_count:05d}"
        tmp.mkdir(parents=True, exist_ok=True)
        np.save(tmp / "rgb.npy", np.stack(self._dump_frames))  # [T+1, N, H, W, 3] uint8
        np.save(tmp / "actions.npy", np.stack(self._dump_actions))  # [T+1, N, 7]
        success = np.stack(self._dump_success)
        np.save(tmp / "success.npy", success)  # [T+1, N]
        if self._dump_meta is not None:
            meta = dict(self._dump_meta, y_true=[bool(x) for x in success.any(axis=0)])
            (tmp / "meta.json").write_text(json.dumps(meta))
        os.rename(tmp, final)
        self._dump_count += 1
        self._dump_frames, self._dump_actions, self._dump_success = None, None, None
        self._dump_meta = None

    def _sim_task_ids(self):
        """Task of each sim env's drawn state, before or after the sim reset."""
        return self.sim._get_task_and_trial_ids_from_reset_state_ids(self.sim.reset_state_ids)[0]

    def close(self):
        if self._dump_dir is not None:
            self._flush_dump()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        self.wm.close()
        self.sim.env.close()


def _head(x, m):
    """First m envs of a (nested) per-env value; non-batched leaves pass through."""
    if isinstance(x, dict):
        return {k: _head(v, m) for k, v in x.items()}
    if isinstance(x, (torch.Tensor, np.ndarray)):
        return x[:m] if x.ndim > 0 and x.shape[0] > m else x
    if isinstance(x, (list, tuple)) and len(x) > m:
        return x[:m]
    return x


def _cat(a, b):
    """Concatenate two per-env values on the CPU."""
    return torch.cat([torch.as_tensor(a).cpu(), torch.as_tensor(b).cpu()])


def _np_uint8(images):
    """Images (tensor or array) as a uint8 numpy array."""
    return np.asarray(torch.as_tensor(images).cpu()).astype(np.uint8)
