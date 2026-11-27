# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np

from recal_vla.refresh_data import build


def block(root, step, worker):
    p = root / f"seg{step:02d}" / worker / "ep00000"
    p.mkdir(parents=True)
    np.save(p / "actions.npy", np.zeros((2, 8, 7), dtype=np.float32))
    np.save(p / "rgb.npy", np.zeros((2, 8, 2, 2, 3), dtype=np.uint8))


def test_refresh_uses_recent_stages_and_never_trains_on_the_held_out_worker(tmp_path):
    dump, wm = tmp_path / "sim_dump", tmp_path / "wm"
    wm.mkdir()
    for step in [20, 25, 40]:
        for worker in ["w00", "w01", "w07"]:
            block(dump, step, worker)
    (wm / "decision_seg20.json").write_text(json.dumps({"done": True}))
    out = tmp_path / "data"
    summary = build(dump, wm, 40, out, 0.25, 1)
    assert (
        summary["recent_traj"] == 32 and summary["replay_pool"] == 2 and summary["replay_traj"] == 8
    )
    for p in (out / "train_data").rglob("*"):
        assert "w07" not in str(p.resolve())
    assert len(list((out / "val_data").iterdir())) == 2
