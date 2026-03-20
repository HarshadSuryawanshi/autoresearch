#!/usr/bin/env bash
set -euo pipefail

# Resume helper after Colab reconnect.
# Restores checkpoints/logs from Drive then runs one 5-minute slice.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

bash "$SCRIPT_DIR/colab_autoresearch.sh" restore
bash "$SCRIPT_DIR/colab_autoresearch.sh" train-once 300
