# ReCal-VLA

**Replay-calibrated hybrid GRPO for vision-language-action (VLA) post-training with world-model rollouts.**

ReCal-VLA trains a VLA policy with GRPO on a mixture of environment rollouts and rollouts imagined by a
video world model (WM). A WM does not have to be accurate in absolute terms to be useful for GRPO: a
shared offset in its success judgments cancels inside a group, while errors in *relative* outcomes
distort advantages. ReCal-VLA measures exactly that, cheaply, and uses it to decide how much to trust
the WM and how much environment interaction to spend.

<p align="center">
  <img src="docs/method.png" alt="ReCal-VLA overview" width="100%"/>
</p>

## Method in brief

1. **Per-source normalization.** Every GRPO group holds rollouts from a single source (environment or
   WM) started from the same initial state, so environment and WM advantages are normalized
   separately. WM advantages are multiplied by a weight `w`.
2. **Replay-based advantage calibration.** At the end of every stage, the WM replays held-out
   environment groups from the same first frame with the recorded actions. No new environment
   interaction is needed. With `b` the group-normalized environment outcomes and `a` the WM's,
   - `kappa  = Σab / Σb²` (how much of an environment update the WM reproduces),
   - `lambda = Σab / Σa²` (the least-squares scale of a WM advantage).
3. **Environment fraction and per-task allocation.** The next stage uses the WM weight
   `w = max(lambda, 0)` and the environment fraction `p = clip(1 - kappa, p_min, 1)`. The fraction is
   spread over tasks by their recent share of informative groups,
   `share_t = (i_t + 1) / (n_t + 2)`, with `s_t ∝ share_t` (capped at 1) and `mean_t s_t = p`.
4. **(Optional) WM refresh.** The WM can be fine-tuned on new environment episodes between stages.
   It never trains on the held-out worker, so the replay measures it on unseen episodes.

See the paper for the full method, analysis and results.

## Results

<!-- TODO: copy the main LIBERO table (success rate and environment trajectories per suite) from the final paper. -->
See the paper for success rates and environment budgets on LIBERO Spatial / Object / Goal / Long.

## Repository layout

| Path | What it is |
|---|---|
| `recal_vla/calibration.py` | Group-normalized advantages and the replay slopes `kappa`, `lambda` |
| `recal_vla/allocation.py` | Environment fraction, per-task allocation and WM weight of the next stage (the *route*); CLI |
| `recal_vla/replay.py` | Open-loop replay of held-out environment groups through a WM (calibration data) |
| `recal_vla/refresh_data.py` | Training data of an optional WM refresh (held-out worker excluded) |
| `recal_vla/envs/hybrid_env.py` | Paired LIBERO + Wan environment: environment and WM groups on the same initial states, routed layout, episode dumps |
| `configs/recal_grpo_openvlaoft_base.yaml` | Shared training config (GRPO, OpenVLA-OFT, rollout and optimizer settings) |
| `configs/recal_libero_<suite>.yaml` | Per-suite configs (Spatial / Object / Goal / Long): assets, normalization key, episode length |
| `configs/env/` | Hybrid environment configs (LIBERO + Wan world model) |
| `scripts/train_recal.sh` | The stage loop: train → (refresh) → replay → next route; resumable |
| `scripts/setup.sh` | Fetch the base framework and the WM trainer at pinned commits and apply `patches/` |
| `scripts/download_assets.sh` | Download the world models, reward models and SFT policies |
| `patches/` | Small changes to the base framework (env registration, source tags, WM-advantage weight, task-weighted initial states, WM env batching) and a one-line WM-trainer fix |
| `tests/` | Unit tests (`tests/framework/` needs the base framework and is skipped without it) |
| `docs/` | Figures used in this README |

Naming: in file names and route keys, `sim` means the environment (the LIBERO simulator) and
`seg<N>` is the stage that ends at GRPO step `N`.

## Installation

```bash
git clone <this repository> ReCal-VLA && cd ReCal-VLA
bash scripts/setup.sh ./work                   # prints the FRAMEWORK_DIR / WM_TRAINER_DIR exports
bash scripts/download_assets.sh ./assets       # prints the RECAL_ASSETS export
pip install -e .
```

Then install the Python environment of the base framework for OpenVLA-OFT on LIBERO with the Wan world
model, following its documentation. `scripts/setup.sh` also accepts mirrors through `FRAMEWORK_URL` and
`WM_TRAINER_URL`.

| Asset | Source | Used as |
|---|---|---|
| Wan world model + reward model, per suite | `RLinf/RLinf-Wan-LIBERO-{Spatial,Object,Goal,Long}` | initial WM; the reward model stays frozen |
| One-trajectory SFT OpenVLA-OFT, per suite | `Haozhan72/Openvla-oft-SFT-libero{-spatial,-object,-goal,10}-traj1` | initial policy |

Hardware: one node with 8× A100-80GB.

## Training

```bash
export FRAMEWORK_DIR=$PWD/work/framework WM_TRAINER_DIR=$PWD/work/wm_trainer RECAL_ASSETS=$PWD/assets
export PYTHON=/path/to/env/bin/python

bash scripts/train_recal.sh spatial runs/spatial_recal recal           # ReCal-VLA, 300 steps
bash scripts/train_recal.sh spatial runs/spatial_uniform uniform       # ablation: no per-task allocation
bash scripts/train_recal.sh spatial runs/spatial_fixed fixed           # Fixed Hybrid 1:1 + task-weighted states
```

Suites: `spatial`, `object`, `goal`, `long`. Useful variables: `TOTAL_STEPS` (300), `STAGE_STEPS` (20),
`REFRESH_WM` (1; 0 keeps the released WM), `WM_RELEASED_FROM` (serve the released WM from step N on),
`CALIBRATE_ONCE` (1: the first replay's `kappa`, `lambda` in every stage), `REPLAY_MINUTES` (30).
Rerunning a command resumes from the newest complete checkpoint.

Per run directory: `route/seg*.json` (route of every stage: `kappa`, `lambda`, `sim_prob`, `wm_adv_weight`,
per-task shares), `wm/replay_v*/rows.jsonl` (replay outcomes), `sim_dump/` (environment episodes),
`rl/` (TensorBoard logs, checkpoints), `stages.log`.

The script calls `ray stop --force` after every stage, so run it on a machine or container of its own.

## Development

```bash
pip install -e ".[dev]"
make check      # ruff format + lint (line length 100), shell syntax
make format     # apply the formatting
make test       # unit tests; tests/framework/ also runs when the base framework is on PYTHONPATH
```

## Acknowledgements

ReCal-VLA is built on [RLinf](https://github.com/RLinf/RLinf). We thank the RLinf team for their RL
infrastructure for embodied agents, which we use as our base framework, for their released Wan world
models and reward models for LIBERO, and for their [diffsynth-studio](https://github.com/RLinf/diffsynth-studio)
fork, which we use to fine-tune the world model. We use only part of their code base, unmodified except for
the changes in `patches/`.

We also thank the authors of [OpenVLA-OFT](https://github.com/moojink/openvla-oft),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO),
[Wan](https://github.com/Wan-Video/Wan2.2) and [SimpleVLA-RL](https://github.com/PRIME-RL/SimpleVLA-RL)
(one-trajectory SFT checkpoints).

## Citation

```bibtex
@inproceedings{recalvla2027,
  title     = {ReCal-VLA},
  author    = {TODO},
  booktitle = {TODO},
  year      = {2027}
}
```

## License

Apache License 2.0 (see `LICENSE`). The files changed by `patches/` keep their own licenses and copyright
notices; see `NOTICE`.
