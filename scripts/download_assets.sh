#!/usr/bin/env bash
# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Download the world models (wm/<suite>) and one-trajectory SFT policies (sft/<suite>); needs huggingface-cli.
#   bash scripts/download_assets.sh <assets dir> [spatial object goal long]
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
