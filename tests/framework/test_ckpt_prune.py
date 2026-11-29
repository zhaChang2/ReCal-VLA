# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("rlinf", reason="needs the base framework prepared by scripts/setup.sh")

import logging
from types import SimpleNamespace

from omegaconf import OmegaConf
from rlinf.runners.embodied_runner import EmbodiedRunner


def _ckpt(root, step, complete=True):
    d = root / f"global_step_{step}" / "actor" / "dcp_checkpoint"
    d.mkdir(parents=True)
    if complete:
        (d / ".metadata").write_text("x")


def test_keeps_newest_complete(tmp_path):
    for s in (20, 40, 60, 80):
        _ckpt(tmp_path, s)
    _ckpt(tmp_path, 100, complete=False)  # interrupted save is never counted
    (tmp_path / "notes").mkdir()
    fake = SimpleNamespace(
        cfg=OmegaConf.create({"runner": {"max_ckpt_to_keep": 2}}), logger=logging.getLogger("t")
    )
    EmbodiedRunner._prune_checkpoints(fake, str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "global_step_100",
        "global_step_60",
        "global_step_80",
        "notes",
    ]


def test_disabled_by_default(tmp_path):
    for s in (20, 40, 60):
        _ckpt(tmp_path, s)
    fake = SimpleNamespace(cfg=OmegaConf.create({"runner": {}}), logger=logging.getLogger("t"))
    EmbodiedRunner._prune_checkpoints(fake, str(tmp_path))
    assert len(list(tmp_path.iterdir())) == 3
