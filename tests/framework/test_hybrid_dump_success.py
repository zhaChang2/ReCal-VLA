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

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def load_methods():
    path = Path(__file__).parents[2] / "recal_vla/envs/hybrid_env.py"
    tree = ast.parse(path.read_text())
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HybridLiberoWanEnv"
    )
    cls.body = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name in {"chunk_step", "_flush_dump"}
    ]
    module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    namespace = {
        "np": np,
        "torch": torch,
        "os": __import__("os"),
        "_np_uint8": np.asarray,
        "_cat": lambda a, b: torch.cat([a, b]),
        "_head": lambda a, n: a[:n],
    }
    exec(compile(module, str(path), "exec"), namespace)
    return namespace["HybridLiberoWanEnv"]


def test_sim_labels_match_dumped_frames(tmp_path):
    cls = load_methods()
    env = object.__new__(cls)
    env.num_sim_envs, env.routed = 2, False
    env._pool, env._dump_dir, env._dump_count, env._dump_meta = None, tmp_path, 0, None
    env._dump_frames = [np.zeros((2, 1, 1, 3), dtype=np.uint8)]
    env._dump_actions = [np.zeros((2, 7), dtype=np.float32)]
    env._dump_success = [np.zeros(2, dtype=bool)]
    env.cfg = SimpleNamespace(max_episode_steps=2)
    images = [{"main_images": np.full((2, 1, 1, 3), i, dtype=np.uint8)} for i in (1, 2)]
    term = torch.tensor([[False, True], [True, False]])
    other = torch.zeros((2, 2))
    env.sim = SimpleNamespace(chunk_step=lambda a: (images, other, term, other, [{}]))
    env.wm = SimpleNamespace(chunk_step=lambda a: ([{}], other, other, other, [{}]))
    env._merge_obs = lambda a, b: {}
    env._merge_infos = lambda a, b: {}
    env.chunk_step(torch.zeros((4, 2, 7)))
    out = tmp_path / "ep00000"
    assert np.load(out / "rgb.npy").shape[:2] == (3, 2)
    assert np.load(out / "actions.npy").shape[:2] == (3, 2)
    np.testing.assert_array_equal(np.load(out / "success.npy"), [[0, 0], [0, 1], [1, 0]])
