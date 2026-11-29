#!/usr/bin/env bash
# Four-card P2 pretraining followed by a fixed-noise official NAVSIM v1 evaluation.
set -euo pipefail
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
main=${DRIVOR_MAIN_ROOT:-/mnt/workspace/roa7sgh/DrivoR}
root=${P2_OUTPUT:-$main/exp/ke/p2_pretrain_20261129}
index=${P2_GOAL_INDEX:-$root/navtrain_goals.npz}
mode=${1:-run}
case "$mode" in run|resume|eval|smoke|smoke-eval|status) ;; *) echo "Usage: $0 {run|resume|eval|smoke|smoke-eval|status}" >&2; exit 2 ;; esac

cd "$repo"
export NAVSIM_DEVKIT_ROOT="$repo" NAVSIM_EXP_ROOT="$main/exp" SUBSCORE_PATH="$main/exp"
export OPENSCENE_DATA_ROOT="${DATA_ROOT:-/mnt/workspace/hru4sgh/NAVSIM/dataset}"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0 NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NAVSIM_MAPS_ROOT="$NUPLAN_MAPS_ROOT" TRAIN_METRIC_CACHE_PATH="$main/dataset/train_metric_cache_navtrain"
export CUDA_VISIBLE_DEVICES="${GPU_IDS:-0,1,2,3}" HF_HUB_OFFLINE=1 HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$repo:$repo/nuplan-devkit:$main/nuplan-devkit${PYTHONPATH:+:$PYTHONPATH}"
IFS=',' read -ra gpu_array <<< "$CUDA_VISIBLE_DEVICES"
[[ ${#gpu_array[@]} == 4 ]] || { echo "P2 requires four visible GPU IDs" >&2; exit 2; }
output="$root/train"
eval_out="$root/navtest_v1"
if [[ $mode == smoke* ]]; then output="$root/smoke/train"; eval_out="$root/smoke/navtest_v1"; fi
if [[ $mode == status ]]; then
    printf '%s\n' "$root"
    if [[ -d $root/logs ]]; then ls -lt "$root/logs" | head -12 || true; fi
    if [[ -d $output ]]; then find "$output" -name 'last.ckpt' -printf '%TY-%Tm-%Td %TH:%TM %p\n'; fi
    if [[ -d $eval_out/scenes ]]; then find "$eval_out/scenes" -name '*.npz' | wc -l; fi
    exit 0
fi
mkdir -p "$root/logs" "$output"
exec 9>"$output/pipeline.lock"
flock -n 9 || { echo "P2 already active at $output" >&2; exit 3; }
log="$root/logs/${mode}_$(date +%Y%m%d_%H%M%S)_$$.log"
exec > >(tee -a "$log") 2>&1
echo "Starting $mode pid=$$ branch=$(git rev-parse --short HEAD) at $(date -Is)"
echo "$$" > "$output/pipeline.pid"
trap 'code=$?; printf "%s\n" "$code" > "$output/pipeline.status.tmp"; mv -f -- "$output/pipeline.status.tmp" "$output/pipeline.status"' EXIT

last_ckpt() {
    python3 "$repo/scripts/evaluation/goal_nft_scorer/evaluate_p2_pretrain.py" --last-in "$output"
}

if [[ $mode != eval && $mode != smoke-eval ]]; then
    test -r "$index"
    test -s "$main/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors"
    extra=()
    if [[ $mode == resume ]]; then
        extra+=("train_ckpt_path=$(last_ckpt)")
    elif compgen -G "$output/lightning_logs/version_*" >/dev/null; then
        echo "A run already exists at $output. Use resume for a partial run or eval for a finished run." >&2
        exit 2
    fi
    epochs=25
    if [[ $mode == smoke ]]; then
        epochs=1
        extra+=(trainer.params.limit_train_batches=1 trainer.params.limit_val_batches=1)
    fi
    python3 -u navsim/planning/script/run_training_full.py \
      agent=drivoR_fm experiment_name=p2_pretrain_20261129 "output_dir=$output" \
      train_test_split=navtrain cache_path=null use_cache_without_dataset=false "p2_goal_index=$index" \
      trainer.params.max_epochs="$epochs" +trainer.params.devices=4 trainer.params.strategy=ddp \
      dataloader.params.prefetch_factor=1 dataloader.params.batch_size=16 dataloader.params.num_workers="${DATALOADER_WORKERS:-16}" \
      agent.checkpoint_path='' agent.lr_args.name=AdamW agent.lr_args.base_lr=0.0002 agent.num_gpus=4 agent.progress_bar=false \
      agent.scheduler_args.dataset_size=103288 agent.scheduler_args.num_epochs=25 \
      agent.config.image_backbone.model_weights="$main/weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors" \
      agent.config.image_backbone.use_lora=true agent.config.image_backbone.finetune=false agent.config.image_backbone.lora_rank=32 \
      agent.config.image_backbone.focus_front_cam=false agent.config.one_token_per_traj=true agent.config.refiner_ls_values=0.0 \
      agent.config.tf_d_model=256 agent.config.tf_d_ffn=1024 agent.config.area_pred=false agent.config.agent_pred=false \
      agent.config.ref_num=4 agent.config.refiner_num_heads=8 agent.loss.prev_weight=0.0 agent.config.long_trajectory_additional_poses=-1 \
      agent.config.fm.inference_steps=4 agent.config.fm.traj_loss_weight=1 agent.config.fm.p2_multigoal=true \
      seed=2 "${extra[@]}"
fi
test -s "$output/code/hydra/config.yaml"
checkpoint=$(last_ckpt)
eval_args=(--checkpoint "$checkpoint" --config "$output/code/hydra/config.yaml" --out "$eval_out" --data-root "$OPENSCENE_DATA_ROOT")
if [[ $mode == smoke* ]]; then eval_args+=(--smoke); fi
python3 -u -m torch.distributed.run --standalone --nproc-per-node=4 \
    "$repo/scripts/evaluation/goal_nft_scorer/evaluate_p2_pretrain.py" "${eval_args[@]}"
python3 -u "$repo/scripts/evaluation/goal_nft_scorer/evaluate_p2_pretrain.py" "${eval_args[@]}" --summarize
echo "Completed $mode at $(date -Is): $eval_out/summary.json"
