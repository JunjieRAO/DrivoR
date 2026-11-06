#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CHECKPOINT_PATH="${CHECKPOINT_PATH:-/mnt/workspace/roa7sgh/DrivoR/exp/ke/training_drivoR_FM1_Nav1_25epochs/11.04_16.31/lightning_logs/version_0/checkpoints/last.ckpt}"
export AGENT=drivoR_fm

exec bash "$SCRIPT_DIR/nav1_eval.sh" "$@"