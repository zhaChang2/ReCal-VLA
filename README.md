# ReCal-VLA

Code for **ReCal-VLA: Sample-Efficient VLA Reinforcement Learning via Replay-Calibrated World-Model Mixing**.

[Project page](https://zhachang2.github.io/ReCal-VLA-page/)


<p align="center">
  <img src="docs/method.png" alt="ReCal-VLA overview" width="100%"/>
</p>

## Overview

ReCal-VLA post-trains a VLA policy with GRPO on a mixture of environment rollouts and world-model (WM)
rollouts. At the end of each stage, held-out environment actions are replayed through the WM, and two
regression slopes between WM and environment advantages set the WM advantage weight and the environment
fraction of the next stage. See the paper for more details.

## Setup

```bash
bash scripts/setup.sh ./work                   # fetches the base framework and the WM trainer, applies patches/
bash scripts/download_assets.sh ./assets       # downloads the world models, reward models and SFT policies
pip install -e .
```

Then install the Python environment of the base framework (OpenVLA-OFT on LIBERO with the Wan world model)
following its documentation.

## Training

```bash
export FRAMEWORK_DIR=$PWD/work/framework WM_TRAINER_DIR=$PWD/work/wm_trainer RECAL_ASSETS=$PWD/assets
export PYTHON=/path/to/env/bin/python

bash scripts/train_recal.sh spatial runs/spatial_recal recal
```

Suites: `spatial`, `object`, `goal`, `long`. Rerunning a command resumes from the newest complete checkpoint.
The script runs `ray stop --force` after every stage, so use a machine of its own.

## Citation

```bibtex
@misc{recalvla2027,
  title  = {ReCal-VLA: Sample-Efficient VLA Reinforcement Learning via Replay-Calibrated World-Model Mixing},
  author = {Chang, Xiaowen and Xu, Haoming and Deng, Yiqi and Xu, Yaqing and Guo, Xiurui and Xue, Wenchao and Xu, Jiafeng and Dong, Hao},
  year   = {2027}
}
```

## Acknowledgements

ReCal-VLA is built on [RLinf](https://github.com/RLinf/RLinf). We thank the RLinf team for their
infrastructure, for their released Wan world models and reward models for LIBERO, and for their
[diffsynth-studio](https://github.com/RLinf/diffsynth-studio) fork. We also thank the authors of
[OpenVLA-OFT](https://github.com/moojink/openvla-oft), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO), [Wan](https://github.com/Wan-Video/Wan2.2) and
[SimpleVLA-RL](https://github.com/PRIME-RL/SimpleVLA-RL).

## License

Apache License 2.0 (see `LICENSE`). Files changed by `patches/` keep their own licenses; see `NOTICE`.
