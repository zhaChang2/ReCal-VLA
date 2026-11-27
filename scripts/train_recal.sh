#!/usr/bin/env bash
# Copyright 2026 The ReCal-VLA Authors.
# SPDX-License-Identifier: Apache-2.0
#
# ReCal-VLA training on one LIBERO suite (one 8-GPU node), stage by stage.
#
#   bash scripts/train_recal.sh <suite: spatial|object|goal|long> <run dir> [mode: recal|uniform|fixed]
#
# Every stage of STAGE_STEPS GRPO steps:
#   1. train with the stage's route (environment fraction, per-task environment probability, WM weight w);
#      every environment group is dumped to <run>/sim_dump/seg<END>;
#   2. (optional) refresh the WM on the new environment episodes (never on the held-out worker);
#   3. replay the held-out worker's groups through the WM that serves the next stage -> kappa, lambda;
#   4. write the next route (python -m recal_vla.allocation next).
# The first stage is the 1:1 layout with w = 1. Rerunning the same command resumes from the newest complete
# checkpoint and redoes an interrupted stage end.
#
# Modes: recal (ReCal-VLA), uniform (no per-task allocation), fixed (Fixed Hybrid 1:1 + task-weighted states).
#
# Environment:
#   FRAMEWORK_DIR   base framework prepared by scripts/setup.sh                     (required)
#   WM_TRAINER_DIR  world-model trainer prepared by scripts/setup.sh (required if REFRESH_WM=1)
#   RECAL_ASSETS    assets dir from scripts/download_assets.sh: wm/<suite>, sft/<suite>       (required)
#   PYTHON          interpreter of the training environment                        (default: python)
#   TOTAL_STEPS=300 STAGE_STEPS=20 EVAL_EVERY=10 REPLAY_MINUTES=30
#   REFRESH_WM=1          0 keeps the released WM all along (kappa and lambda then describe that WM)
#   WM_RELEASED_FROM=0    N > 0: from step N on, serve the released WM instead of refreshed ones
#   CALIBRATE_ONCE=0      1: use the first replay's kappa and lambda in every stage (ablation)
#   SMOKE=1               one GPU, tiny batches, three 2-step stages: checks every stage end to end
#
# The script runs `ray stop --force` after every stage: use a machine (or container) of its own.
{
set -euo pipefail

# ----------------------------------------------------------------------------------------------------------
# Arguments and settings
# ----------------------------------------------------------------------------------------------------------
SUITE=${1:?suite: spatial|object|goal|long}
RUN=${2:?run directory}
MODE=${3:-recal}
case $MODE in recal|uniform|fixed) ;; *) echo "unknown mode $MODE" >&2; exit 2 ;; esac
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${FRAMEWORK_DIR:?set FRAMEWORK_DIR}" "${RECAL_ASSETS:?set RECAL_ASSETS}"
PY=${PYTHON:-python}
BIN=$(dirname "$(command -v "$PY")")

# Training config (configs/recal_libero_<suite>.yaml) and the reward model shipped with the suite's WM.
case $SUITE in
    spatial | object) RM=resnet_rm.pth ;;
    goal)             RM=taskemb_resnet_rm.pth ;;
    long)             RM=task_embed_multi_rm ;;
    *) echo "unknown suite $SUITE" >&2; exit 2 ;;
esac
CONFIG=recal_libero_$SUITE
WM0=$RECAL_ASSETS/wm/$SUITE
RM0=$WM0/$RM   # the released reward model, frozen throughout
TOTAL=${TOTAL_STEPS:-300} SEG=${STAGE_STEPS:-20} EVAL=${EVAL_EVERY:-10} MINUTES=${REPLAY_MINUTES:-30}
REFRESH=${REFRESH_WM:-1} RELEASED_FROM=${WM_RELEASED_FROM:-0} ONCE=${CALIBRATE_ONCE:-0}
NGPU=8 EPOCHS=2 BATCH=2048 EVAL_ENVS=64 EVAL_EPOCHS=4 ENVS=128 HELD_OUT=w07
[[ $SUITE == long ]] && EVAL_ENVS=32 EVAL_EPOCHS=8
ACCEL=(); EXTRA=()
if [[ ${SMOKE:-0} == 1 ]]; then
    TOTAL=6 SEG=2 EVAL=2 MINUTES=3 NGPU=1 ENVS=16 BATCH=32 EVAL_ENVS=2 EVAL_EPOCHS=1
    ACCEL=(--num_processes 1)
    EXTRA=(env.train.max_episode_steps=64 env.train.max_steps_per_rollout_epoch=64 actor.model.is_lora=True
           actor.micro_batch_size=2)
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
fi
test -s "$WM0/model-00001.safetensors" && test -s "$WM0/Wan2.2_VAE.pth" && test -e "$RM0"
((REFRESH == 0)) || : "${WM_TRAINER_DIR:?set WM_TRAINER_DIR (or REFRESH_WM=0)}"

# Run layout: environment episodes, WMs + replays, routes, policy checkpoints.
DUMP=$RUN/sim_dump WMS=$RUN/wm ROUTES=$RUN/route CKPT=$RUN/rl/$(basename "$RUN")/checkpoints
mkdir -p "$DUMP" "$WMS" "$ROUTES"
git_head() { git -C "$1" rev-parse HEAD 2>/dev/null || echo -; }
echo "$(date -Is) suite=$SUITE mode=$MODE recal=$(git_head "$HERE") framework=$(git_head "$FRAMEWORK_DIR")" \
    >> "$RUN/launch.txt"
export PYTHONPATH="$HERE:${WM_TRAINER_DIR:-}:$FRAMEWORK_DIR${PYTHONPATH:+:$PYTHONPATH}"
export EMBODIED_PATH="$FRAMEWORK_DIR/examples/embodiment" REPO_PATH="$FRAMEWORK_DIR" RECAL_ASSETS
export LIBERO_TYPE=${LIBERO_TYPE:-standard} ROBOT_PLATFORM=LIBERO MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAY_memory_monitor_refresh_ms=0

# ----------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------
log() { echo "[$(date -Is)] $*" | tee -a "$RUN/stages.log"; }
route_file() { printf '%s/seg%03d.json' "$ROUTES" "$1"; }
complete_ckpt() { test -f "$CKPT/global_step_$1/actor/dcp_checkpoint/.metadata"; }
json_get() { "$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$1" "$2"; }
# WM serving the stage that starts at step $1.
wm_of_stage() { (($1 == 0)) && echo "$WM0" || echo "$WMS/wm_v$1"; }
wait_gpus_free() {
    local _
    for _ in $(seq 1 30); do
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
            | awk '$1 > 2048 {busy=1} END {exit busy}' && return 0
        sleep 10
    done
    echo "GPU memory was not released" >&2; return 1
}
# link_wm <dir> <DiT weights>: the released WM folder with the given DiT and the frozen reward model.
link_wm() {
    local tmp=$1.tmp f
    rm -rf "$tmp"; mkdir "$tmp"
    for f in "$WM0"/*; do
        case $(basename "$f") in
            model-00001.safetensors | "$RM") ;;
            *) ln -s "$f" "$tmp/" ;;
        esac
    done
    ln -s "$2" "$tmp/model-00001.safetensors"
    ln -s "$RM0" "$tmp/$RM"
    mv "$tmp" "$1"
}

# ----------------------------------------------------------------------------------------------------------
# Stage end, part 1: the WM serving the stage after step $1
# (fine-tuned on the new environment episodes, or the released one)
# ----------------------------------------------------------------------------------------------------------
refresh_wm() {
    local END=$1 CUR NEXT DS OUT
    CUR=$(wm_of_stage $((END - SEG))) NEXT=$WMS/wm_v$END DS=$WMS/data_v$END OUT=$WMS/train_v$END
    [[ -e $NEXT ]] && return 0
    if ((REFRESH == 0)) || ((RELEASED_FROM > 0 && END >= RELEASED_FROM)); then
        link_wm "$NEXT" "$WM0/model-00001.safetensors"
        log "WM released step=$END"
        return 0
    fi
    rm -rf "$DS" "$OUT"   # an interrupted refresh starts over
    [[ ${SMOKE:-0} == 1 ]] && for f in "$DUMP"/seg*; do ln -sfn w00 "$f/$HELD_OUT"; done
    "$PY" -m recal_vla.refresh_data \
        --dump "$DUMP" --wm-dir "$WMS" --step "$END" --out "$DS" --seed "$END" --held-out "$HELD_OUT" \
        | tee "$WMS/dataset_v$END.json"
    # Full DiT fine-tune of the current WM, 2 epochs (script and dataset names are the WM trainer's own).
    (
        cd "$WM_TRAINER_DIR" && "$BIN/accelerate" launch "${ACCEL[@]}" \
            --config_file examples/wanvideo/model_training/full/accelerate_config_14B.yaml \
            examples/wanvideo/model_training/train_rlinf.py \
            --height 256 --width 256 --num_frames 13 --dataset_repeat 1 \
            --model_paths "[[\"$CUR/model-00001.safetensors\"], \"$WM0/Wan2.2_VAE.pth\"]" \
            --learning_rate 1e-5 --num_epochs 2 --save_epochs 2 --val_interval 2 \
            --remove_prefix_in_ckpt pipe.dit. --output_path "$OUT" --trainable_models dit \
            --context_noise_sigma 0.0 --static_video_prob 0.05 --extra_inputs input_image,action \
            --dataset RLinfNpyDataset --dataset_base_path "$DS" --dataset_num_workers 8
    ) 2>&1 | tee "$WMS/wm_v$END.log"
    "$PY" - "$OUT/epoch-1.safetensors" "$WM0/model-00001.safetensors" <<'PY'
import sys
from safetensors import safe_open
with safe_open(sys.argv[1], "pt") as a, safe_open(sys.argv[2], "pt") as b:
    assert set(a.keys()) == set(b.keys()), "refreshed DiT does not match the released one"
PY
    link_wm "$NEXT" "$OUT/epoch-1.safetensors"
    rm -rf "$DS"
    log "WM refreshed step=$END path=$NEXT"
}

# ----------------------------------------------------------------------------------------------------------
# Stage end, part 2: replay the held-out groups of every stage so far through the WM serving the next stage
# ----------------------------------------------------------------------------------------------------------
replay_wm() {
    local END=$1 WORK=$WMS/replay_v$END g PIDS=()
    [[ -f $WORK/rows.jsonl ]] && return 0
    rm -rf "$WORK"; mkdir -p "$WORK"
    for ((g = 0; g < NGPU; g++)); do
        CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 "$PY" -u -m recal_vla.replay \
            --config "$RUN/rl/config/config.yaml" --dump "$DUMP" --wm "$WMS/wm_v$END" --name "v$END" \
            --part "$g" --parts "$NGPU" --held-out "$HELD_OUT" --minutes "$MINUTES" \
            --out "$WORK/rows_g$g.jsonl" > "$WORK/g$g.log" 2>&1 &
        PIDS+=($!)
    done
    for g in "${PIDS[@]}"; do wait "$g"; done
    cat "$WORK"/rows_g*.jsonl > "$WORK/rows.jsonl.tmp"
    mv "$WORK/rows.jsonl.tmp" "$WORK/rows.jsonl"
    log "replay through wm_v$END: $(wc -l < "$WORK/rows.jsonl") held-out groups"
}

# ----------------------------------------------------------------------------------------------------------
# Stage loop
# ----------------------------------------------------------------------------------------------------------
[[ -f $(route_file "$SEG") ]] \
    || "$PY" -m recal_vla.allocation init --out "$(route_file "$SEG")" --rollout-epoch "$EPOCHS"
for ((END = SEG; END <= TOTAL; END += SEG)); do
    START=$((END - SEG))

    # (a) The stage's route, from the stage before.
    if [[ ! -f $(route_file "$END") ]]; then
        ROWS=-
        if [[ $MODE != fixed ]]; then
            ROWS=$WMS/replay_v$START/rows.jsonl
            ((ONCE)) && ROWS=$WMS/replay_v$SEG/rows.jsonl
        fi
        "$PY" -m recal_vla.allocation next \
            --mode "$MODE" --dump "$DUMP/seg$START" --rows "$ROWS" --previous "$(route_file "$START")" \
            --stage-steps "$SEG" --rollout-epoch "$EPOCHS" --workers "$NGPU" --out "$(route_file "$END")" \
            | tee -a "$RUN/stages.log"
    fi

    # (b) GRPO steps START -> END with that route.
    if ! complete_ckpt "$END"; then
        RESUME=null
        ((START == 0)) || { RESUME=$CKPT/global_step_$START; complete_ckpt "$START"; }
        rm -rf "$DUMP/seg$END"   # an interrupted stage starts over from its first step
        WM=$(wm_of_stage "$START") W=$(json_get "$(route_file "$END")" wm_adv_weight)
        EVAL_FIRST=False; ((START == 0)) && EVAL_FIRST=True
        log "train $START->$END wm=$WM w=$W route=$(route_file "$END")"
        "$PY" -u "$EMBODIED_PATH/train_embodied_agent.py" --config-name "$CONFIG" \
            runner.logger.log_path="$RUN/rl" runner.logger.experiment_name="$(basename "$RUN")" \
            runner.max_steps="$END" runner.resume_dir="$RESUME" runner.val_check_interval="$EVAL" \
            runner.save_interval="$SEG" runner.eval_before_train="$EVAL_FIRST" \
            env.eval.total_num_envs=$EVAL_ENVS env.eval.rollout_epoch=$EVAL_EPOCHS \
            env.train.total_num_envs=$ENVS env.train.rollout_epoch=$EPOCHS actor.global_batch_size=$BATCH \
            "env.train.wm.wan_wm_hf_ckpt_path=$WM" "env.train.dump_sim_dir=$DUMP/seg$END" \
            "++env.train.route.file=$(route_file "$END")" ++env.train.route.segment="$END" \
            "algorithm.wm_adv_weight=$W" "${EXTRA[@]}" \
            hydra.run.dir="$RUN/rl" hydra.output_subdir=config 2>&1 | tee -a "$RUN/train.log"
        "$BIN/ray" stop --force >> "$RUN/ray_stop.log" 2>&1 || true
        complete_ckpt "$END"
    fi
    ((END < TOTAL)) || break

    # (c) Stage end: next WM, replay calibration, and the boundary marker of the next refresh.
    wait_gpus_free
    refresh_wm "$END"
    wait_gpus_free
    if [[ $MODE != fixed ]] && { ((ONCE == 0)) || ((END == SEG)); }; then
        replay_wm "$END"
    fi
    printf '{"done":true}\n' > "$WMS/decision_seg$END.json"   # the next refresh trains on later stages
done
log "DONE $(basename "$RUN")"
}
