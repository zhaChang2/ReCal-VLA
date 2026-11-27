#!/usr/bin/env bash
# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Download the released checkpoints used by ReCal-VLA (see the acknowledgements in README.md):
#   <assets>/wm/<suite>    Wan world model + reward model of each LIBERO suite
#   <assets>/sft/<suite>   one-trajectory SFT OpenVLA-OFT policy of each suite
#
#   bash scripts/download_assets.sh <assets dir> [spatial object goal long]
# Needs huggingface-cli (pip install -U huggingface_hub). Then export RECAL_ASSETS=<assets dir>.
set -euo pipefail
OUT=${1:?assets dir}; shift
SUITES=("$@"); ((${#SUITES[@]})) || SUITES=(spatial object goal long)
declare -A WM=(
    [spatial]=RLinf/RLinf-Wan-LIBERO-Spatial
    [object]=RLinf/RLinf-Wan-LIBERO-Object
    [goal]=RLinf/RLinf-Wan-LIBERO-Goal
    [long]=RLinf/RLinf-Wan-LIBERO-Long
)
declare -A SFT=(
    [spatial]=Haozhan72/Openvla-oft-SFT-libero-spatial-traj1
    [object]=Haozhan72/Openvla-oft-SFT-libero-object-traj1
    [goal]=Haozhan72/Openvla-oft-SFT-libero-goal-traj1
    [long]=Haozhan72/Openvla-oft-SFT-libero10-traj1
)
for s in "${SUITES[@]}"; do
    huggingface-cli download "${WM[$s]}" --local-dir "$OUT/wm/$s"
    huggingface-cli download "${SFT[$s]}" --local-dir "$OUT/sft/$s"
done
echo "export RECAL_ASSETS=$OUT"
