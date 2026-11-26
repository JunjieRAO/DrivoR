#!/usr/bin/env bash
set -euo pipefail
bundle="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "$bundle/run_navtest.sh" --online-ema "$@"
