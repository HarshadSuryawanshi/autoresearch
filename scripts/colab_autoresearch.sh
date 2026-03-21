#!/usr/bin/env bash
set -euo pipefail

# Colab-friendly helper for autoresearch on free T4 runtime.
# Usage examples:
#   bash scripts/colab_autoresearch.sh setup
#   bash scripts/colab_autoresearch.sh check
#   bash scripts/colab_autoresearch.sh train-once 300
#   bash scripts/colab_autoresearch.sh loop 96 300
#   bash scripts/colab_autoresearch.sh sync

WORKROOT="${WORKROOT:-/content}"
PROJECT_DIR="${PROJECT_DIR:-$WORKROOT/autoresearch}"
DRIVE_ROOT="${DRIVE_ROOT:-/content/drive/MyDrive/autoresearch_colab}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$PROJECT_DIR/checkpoints}"
LOG_DIR="${LOG_DIR:-$PROJECT_DIR/logs}"
REPO_URL="${REPO_URL:-https://github.com/your-org/autoresearch.git}"
BRANCH="${BRANCH:-main}"

mkdir -p "$DRIVE_ROOT" "$LOG_DIR"

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

cmd_train() {
  # Best-effort command detection to avoid hard-coding paid/API-dependent flows.
  if [[ -f "$PROJECT_DIR/train.py" ]]; then
    echo "python train.py --config colab_config.yaml --checkpoint_dir checkpoints"
  elif [[ -f "$PROJECT_DIR/main.py" ]]; then
    echo "python main.py --config colab_config.yaml --checkpoint_dir checkpoints"
  elif [[ -f "$PROJECT_DIR/pyproject.toml" ]]; then
    echo "python -m autoresearch.train --config colab_config.yaml --checkpoint_dir checkpoints"
  else
    echo "python -m autoresearch.train --config colab_config.yaml --checkpoint_dir checkpoints"
  fi
}

setup() {
  log "Setting up repo + dependencies"
  if [[ ! -d "$PROJECT_DIR/.git" ]]; then
    rm -rf "$PROJECT_DIR"
    git clone --depth 1 --branch "$BRANCH" "$REPO_URL" "$PROJECT_DIR"
  else
    git -C "$PROJECT_DIR" fetch --depth 1 origin "$BRANCH" || true
    git -C "$PROJECT_DIR" checkout "$BRANCH" || true
    git -C "$PROJECT_DIR" pull --ff-only || true
  fi

  cd "$PROJECT_DIR"
  python -m pip install -U pip wheel setuptools

  # Ensure core deps needed at import-time are present.
  # rustbpe occasionally flakes on pip in ephemeral Colab runtimes; try a fallback source install.
  if ! python - <<'PY'
import importlib.util, sys
sys.exit(0 if importlib.util.find_spec("rustbpe") else 1)
PY
  then
    log "Installing rustbpe (pip wheel/source)"
    if ! python -m pip install rustbpe; then
      log "rustbpe pip install failed; trying GitHub source fallback"
      python -m pip install "git+https://github.com/karpathy/rustbpe.git" || true
    fi
  fi

  if [[ -f requirements.txt ]]; then
    # Prefer smaller installs first; free tier starts faster.
    python -m pip install -r requirements.txt
  fi

  # Optional extras commonly useful in research loops.
  python -m pip install -U pyyaml psutil tqdm

  # Final warning only; don't hard-fail setup for transient package index issues.
  python - <<'PY'
import importlib.util
print("rustbpe available:", bool(importlib.util.find_spec("rustbpe")))
PY

  mkdir -p checkpoints logs data

  # Default Colab-safe config (5-minute slices).
  cat > colab_config.yaml <<'YAML'
run_name: colab_t4_free
seed: 42
precision: fp16
max_minutes_per_slice: 5
batch_size: 2
grad_accum_steps: 4
num_workers: 2
save_every_steps: 50
eval_every_steps: 200
max_steps_per_slice: 400
device: cuda

# Keep model small enough for T4 16GB.
model:
  size: small

# Avoid paid assumptions; use local/free providers only.
data:
  source: local
  path: data

logging:
  to_wandb: false
  to_tensorboard: true
YAML

  log "Setup complete at $PROJECT_DIR"
}

check() {
  log "Runtime checks"
  python - <<'PY'
import os, shutil, subprocess, torch
print('CUDA available:', torch.cuda.is_available())
print('CUDA device count:', torch.cuda.device_count())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
print('nvidia-smi exists:', bool(shutil.which('nvidia-smi')))
if shutil.which('nvidia-smi'):
    out = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,driver_version', '--format=csv,noheader'], text=True)
    print('nvidia-smi:', out.strip())
print('PROJECT_DIR:', os.getenv('PROJECT_DIR', '/content/autoresearch'))
PY
}

sync_to_drive() {
  mkdir -p "$DRIVE_ROOT/checkpoints" "$DRIVE_ROOT/logs"
  rsync -a --delete "$CHECKPOINT_DIR/" "$DRIVE_ROOT/checkpoints/" || true
  rsync -a "$LOG_DIR/" "$DRIVE_ROOT/logs/" || true
  cp -f "$PROJECT_DIR/colab_config.yaml" "$DRIVE_ROOT/colab_config.yaml" 2>/dev/null || true
  log "Synced checkpoints/logs to Drive"
}

restore_from_drive() {
  mkdir -p "$CHECKPOINT_DIR" "$LOG_DIR"
  if [[ -d "$DRIVE_ROOT/checkpoints" ]]; then
    rsync -a "$DRIVE_ROOT/checkpoints/" "$CHECKPOINT_DIR/"
    log "Restored checkpoints from Drive"
  fi
  if [[ -d "$DRIVE_ROOT/logs" ]]; then
    rsync -a "$DRIVE_ROOT/logs/" "$LOG_DIR/"
    log "Restored logs from Drive"
  fi
}

train_once() {
  local seconds="${1:-300}"
  cd "$PROJECT_DIR"
  mkdir -p "$CHECKPOINT_DIR" "$LOG_DIR"

  local cmd
  cmd="$(cmd_train)"
  log "Running for ${seconds}s: $cmd"

  # timeout returns 124 on timeout (expected for slice end).
  set +e
  timeout --signal=INT --kill-after=20 "${seconds}" bash -lc "$cmd" \
    2>&1 | tee -a "$LOG_DIR/train.log"
  local rc=${PIPESTATUS[0]}
  set -e

  if [[ "$rc" -ne 0 && "$rc" -ne 124 ]]; then
    log "Training command failed with rc=$rc"
    return "$rc"
  fi

  sync_to_drive
  log "Slice finished (rc=$rc)"
}

loop_train() {
  local loops="${1:-96}"
  local seconds="${2:-300}"
  restore_from_drive

  for ((i=1; i<=loops; i++)); do
    log "===== Loop $i/$loops ====="
    train_once "$seconds" || true

    # Simple anti-disconnect keepalive hint in logs.
    python - <<'PY'
import time
print('heartbeat:', time.strftime('%Y-%m-%d %H:%M:%S'))
PY

    # Short cool-down to reduce OOM fragmentation.
    sleep 8
  done

  log "All loops completed"
}

case "${1:-}" in
  setup) setup ;;
  check) check ;;
  sync) sync_to_drive ;;
  restore) restore_from_drive ;;
  train-once) train_once "${2:-300}" ;;
  loop) loop_train "${2:-96}" "${3:-300}" ;;
  *)
    echo "Usage: $0 {setup|check|sync|restore|train-once [seconds]|loop [loops] [seconds]}"
    exit 1
    ;;
esac
