# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0

"""Route building: per-task shares, environment fraction by task, Fixed Hybrid, the CLI."""

import json

import pytest

from recal_vla import allocation as al
from recal_vla.calibration import replay_slopes


def write_dump(root, groups):
    """groups: list of (task, outcomes of 8); one episode dir per group, spread over workers."""
    for i, (task, y) in enumerate(groups):
        d = root / f"w{i % 8:02d}" / f"ep{i:05d}"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(
            json.dumps({"task_ids": [task] * 8, "instructions": ["x"] * 8, "y_true": y})
        )


MIXED, ALLWIN, ALLFAIL = [1, 0, 1, 1, 0, 0, 1, 0], [1] * 8, [0] * 8


def test_shares_count_informative_groups_with_a_uniform_prior(tmp_path):
    write_dump(tmp_path, [(0, MIXED)] * 3 + [(0, ALLWIN)] + [(1, ALLWIN)] * 4 + [(2, ALLFAIL)])
    groups, informative, share = al.task_shares(str(tmp_path), 10, 8)
    assert groups[:3] == [4, 4, 1] and informative[:3] == [3, 0, 0]
    assert (
        share[0] == pytest.approx(4 / 6)
        and share[1] == pytest.approx(1 / 6)
        and share[3] == pytest.approx(0.5)
    )


@pytest.mark.parametrize("mean", [0.025, 0.2, 0.5, 0.8, 0.99])
def test_fill_hits_the_mean_and_caps_at_one(mean):
    share = [0.9, 0.8, 0.05, 0.1, 0.5, 0.5, 0.3, 0.2, 0.7, 0.6]
    s = al.fill_to_mean(share, mean)
    assert sum(s) / len(s) == pytest.approx(mean, abs=1e-6)
    assert max(s) <= 1.0 and min(s) > 0
    ratios = [x / y for x, y in zip(s, share) if x < 1.0]
    assert max(ratios) - min(ratios) < 1e-6  # below the cap, proportional to the share


def test_recal_uses_one_minus_kappa_and_lambda(tmp_path):
    write_dump(tmp_path, [(t, MIXED if t < 5 else ALLWIN) for t in range(10) for _ in range(4)])
    rows = [{"y_true": MIXED, "y_wm": MIXED}] * 3 + [
        {"y_true": MIXED, "y_wm": ALLWIN}
    ] * 3  # WM right on half
    kappa, lam = replay_slopes(rows)
    table = al.build_route("recal", str(tmp_path), rows, al.initial_route(10, 2), 2, 20)
    assert table["kappa"] == pytest.approx(0.5) and table["lambda"] == pytest.approx(1.0)
    assert sum(table["sim_prob"]) / 10 == pytest.approx(1 - kappa, abs=1e-6)
    assert table["wm_adv_weight"] == pytest.approx(lam)
    assert all(p == pytest.approx(1 - s / 2) for p, s in zip(table["p_wm"], table["sim_prob"]))
    assert (
        table["sim_prob"][0] > table["sim_prob"][9]
    )  # informative tasks get more environment groups
    assert table["sim_traj_per_step"] == pytest.approx(128 * (1 - kappa), abs=1e-3)


def test_recal_floor_and_unmeasured_fallback(tmp_path):
    write_dump(tmp_path, [(t, MIXED) for t in range(10)])
    perfect = [{"y_true": MIXED, "y_wm": MIXED}] * 4
    table = al.build_route("recal", str(tmp_path), perfect, {}, 2, 20)
    assert sum(table["sim_prob"]) / 10 == pytest.approx(1 / 40, abs=1e-6)
    keep = al.build_route(
        "recal", str(tmp_path), [], {"sim_prob": [0.3] * 10, "wm_adv_weight": 0.4}, 2, 20
    )
    assert (
        sum(keep["sim_prob"]) / 10 == pytest.approx(0.3, abs=1e-6) and keep["wm_adv_weight"] == 0.4
    )


def test_uniform_matches_recal_mean_and_weight_but_spreads_evenly(tmp_path):
    write_dump(tmp_path, [(t, MIXED if t < 5 else ALLWIN) for t in range(10) for _ in range(4)])
    rows = [{"y_true": MIXED, "y_wm": MIXED}] * 3 + [{"y_true": MIXED, "y_wm": ALLWIN}] * 3
    gated = al.build_route("recal", str(tmp_path), rows, {}, 2, 20)
    flat = al.build_route("uniform", str(tmp_path), rows, {}, 2, 20)
    assert flat["sim_prob"] == [pytest.approx(0.5)] * 10 and "task_prob" not in flat
    assert sum(flat["sim_prob"]) == pytest.approx(sum(gated["sim_prob"]), abs=1e-6)
    assert flat["wm_adv_weight"] == gated["wm_adv_weight"] and flat["kappa"] == gated["kappa"]
    assert flat["p_wm"] == [pytest.approx(0.75)] * 10


def test_fixed_keeps_every_state_paired_and_draws_tasks_by_share(tmp_path):
    write_dump(tmp_path, [(0, MIXED)] * 8 + [(1, ALLWIN)] * 8)
    table = al.build_route("fixed", str(tmp_path), [], {}, 2, 20)
    assert table["p_wm"] == [0.5] * 10 and table["wm_adv_weight"] == 1.0
    assert sum(table["task_prob"]) == pytest.approx(1.0)
    assert table["task_prob"][0] > table["task_prob"][2] > table["task_prob"][1]
    assert table["sim_traj_per_step"] == pytest.approx(128)


def test_unknown_mode_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        al.build_route("auto", str(tmp_path), [], {}, 2, 20)


def test_cli_writes_init_and_next(tmp_path, capsys):
    dump = tmp_path / "seg20"
    write_dump(dump, [(t, MIXED) for t in range(10)])
    rows = tmp_path / "rows.jsonl"
    rows.write_text(
        "\n".join(json.dumps({"y_true": MIXED, "y_wm": y}) for y in (MIXED, ALLWIN)) + "\n"
    )
    first, second = tmp_path / "seg020.json", tmp_path / "seg040.json"
    al.main(["init", "--out", str(first)])
    assert json.loads(first.read_text())["p_wm"] == [0.5] * 10
    al.main(
        [
            "next",
            "--mode",
            "recal",
            "--dump",
            str(dump),
            "--rows",
            str(rows),
            "--previous",
            str(first),
            "--stage-steps",
            "20",
            "--out",
            str(second),
        ]
    )
    assert json.loads(second.read_text())["mode"] == "recal"
    assert "kappa=" in capsys.readouterr().out
