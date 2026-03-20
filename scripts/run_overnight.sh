#!/usr/bin/env bash
set -euo pipefail

# Wrapper for an overnight run on Colab free tier.
# Example:
#   PROJECT_DIR=/content/autoresearch DRIVE_ROOT=/content/drive/MyDrive/autoresearch_colab \
#   bash scripts/run_overnight.sh 96 300

LOOPS="${1:-96}"      # 96 * 5 min ~= 8h
SECONDS="${2:-300}"   # 5-minute slices

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

bash "$SCRIPT_DIR/colab_autoresearch.sh" check
bash "$SCRIPT_DIR/colab_autoresearch.sh" loop "$LOOPS" "$SECONDS"
