#!/usr/bin/env bash
# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0
#
# Fetch the two upstream code bases ReCal-VLA runs on (see the acknowledgements in README.md) at pinned
# commits and apply our patches. Nothing of them is included in this repository.
#
#   bash scripts/setup.sh <work dir>
#
# Result: <work dir>/framework (FRAMEWORK_DIR) and <work dir>/wm_trainer (WM_TRAINER_DIR).
# Install the Python environment of the framework (OpenVLA-OFT + LIBERO + Wan world model) as
# documented there.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${1:?work dir}
FRAMEWORK_URL=${FRAMEWORK_URL:-https://github.com/RLinf/RLinf.git}   # override for a mirror
FRAMEWORK_COMMIT=56e75bf21297ddf051087f52cf6c9c726887cfbf
WM_TRAINER_URL=${WM_TRAINER_URL:-https://github.com/RLinf/diffsynth-studio.git}
WM_TRAINER_COMMIT=2a2e05f
mkdir -p "$WORK"

fetch() {   # fetch <url> <commit> <dir> <patch>
    [[ -d $3 ]] && return 0
    git clone "$1" "$3"
    git -C "$3" checkout -q "$2"
    git -C "$3" checkout -q -B recal-vla
    git -C "$3" apply --index "$4"
}
fetch "$FRAMEWORK_URL" "$FRAMEWORK_COMMIT" "$WORK/framework" "$HERE/patches/base_framework.patch"
fetch "$WM_TRAINER_URL" "$WM_TRAINER_COMMIT" "$WORK/wm_trainer" "$HERE/patches/wm_trainer.patch"
# our Hydra configs next to the framework's own (the configs reference its env/model defaults)
cp -r "$HERE/configs/." "$WORK/framework/examples/embodiment/config/"

echo "export FRAMEWORK_DIR=$WORK/framework WM_TRAINER_DIR=$WORK/wm_trainer"
