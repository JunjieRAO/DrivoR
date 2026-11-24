#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AGENT=drivoR_fm
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-training_drivoR_FM_Goal_Nav1_25epochs}"
export LONG_TRAJECTORY_ADDITIONAL_POSES=-1

exec bash "$SCRIPT_DIR/nav1_train_lora.sh" "$@"