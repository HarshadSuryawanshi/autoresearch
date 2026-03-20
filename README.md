# autoresearch-colab (T4 Free Tier)

Run Karpathy-style autoresearch on **Google Colab Free** with a **T4 (16GB)** GPU.

## Files in this fork

- `prepare.py` — data + tokenizer prep (one-time)
- `train.py` — 5-minute training run
- `program.md` — autonomous experiment loop instructions
- `llm_providers.py` — provider abstraction for local/API LLMs
- `autoresearch_loop.py` — autonomous propose/train/eval/accept-revert loop
- `scripts/colab_autoresearch.sh` — optional Colab helper script
- `analysis.ipynb` — notebook artifact in this fork

## Run free on Colab T4

### 0) What is free (cost expectations)

- **Colab compute**: **$0** on free tier (quota and GPU availability apply).
- **This repo’s train flow (`prepare.py`/`train.py`)**: **$0** beyond Colab quota.
- **API-based coding agents/providers**: only free if your provider/free-tier covers usage.

### 1) Start Colab with GPU

1. Open a new notebook in Google Colab.
2. `Runtime -> Change runtime type -> GPU` (T4 if available).
3. Verify GPU:

```bash
!nvidia-smi
```

### 2) Minimal quickstart (manual training)

Run this in one Colab cell (replace repo URL):

```bash
%%bash
set -euo pipefail

REPO_URL="https://github.com/<you>/autoresearch-colab.git"
WORKDIR="/content/autoresearch-colab"

git clone "$REPO_URL" "$WORKDIR"
cd "$WORKDIR"

# install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# deps + one-time prep + single 5-min run
uv sync
uv run prepare.py
uv run train.py
```

### 3) Autonomous research loop (propose → train 5 min → eval → accept/revert)

Use the built-in loop with provider abstraction:

```bash
%%bash
set -euo pipefail
cd /content/autoresearch-colab
export PATH="$HOME/.local/bin:$PATH"

# Free/local default path on Colab GPU
export AUTORESEARCH_PROVIDER=local_hf
export AUTORESEARCH_MODEL=Qwen/Qwen2.5-Coder-1.5B-Instruct

uv run autoresearch_loop.py --iterations 12
```

What it does each iteration:
1. asks provider to propose a `train.py` change,
2. commits proposal,
3. runs `uv run train.py` (fixed 5-minute budget),
4. parses `val_bpb` + memory,
5. keeps the commit if improved, otherwise hard-resets to previous commit.

It appends experiment logs to `results.tsv` (left untracked by design).

## Required env vars and provider options

For `prepare.py` + `train.py`: **no env vars required**.

Provider env vars are only needed if you use `llm_providers.py` (or an external coding agent):

### Provider: `local_hf` (default, free/local inference)

- `AUTORESEARCH_PROVIDER=local_hf` (default)
- Optional:
  - `AUTORESEARCH_MODEL` (default: `Qwen/Qwen2.5-Coder-1.5B-Instruct`)
  - `AUTORESEARCH_MAX_NEW_TOKENS` (default: `4096`)
  - `AUTORESEARCH_TEMPERATURE` (default: `0.2`)

### Provider: `openai_compatible`

- `AUTORESEARCH_PROVIDER=openai_compatible`
- `AUTORESEARCH_MODEL=<model-id>`
- `AUTORESEARCH_API_KEY=<key>` **or** `OPENAI_API_KEY=<key>`
- Optional:
  - `AUTORESEARCH_BASE_URL` (default: `https://openrouter.ai/api/v1`)
  - `AUTORESEARCH_MAX_NEW_TOKENS`
  - `AUTORESEARCH_TEMPERATURE`

Example:

```python
import os
os.environ["AUTORESEARCH_PROVIDER"] = "openai_compatible"
os.environ["AUTORESEARCH_MODEL"] = "openai/gpt-4.1-mini"
os.environ["AUTORESEARCH_API_KEY"] = "<your-key>"
# os.environ["AUTORESEARCH_BASE_URL"] = "https://openrouter.ai/api/v1"
```

## Limitations on Colab Free T4

- Session/runtime can disconnect anytime.
- Free GPU availability is not guaranteed.
- Files under `/content` are ephemeral unless you sync to Drive/Git.
- T4 is much slower/smaller than H100; expect fewer experiments/hour.

## Troubleshooting

- **No GPU detected (`torch.cuda.is_available() == False`)**
  - Ensure GPU runtime is enabled, then restart runtime and rerun install.
- **`uv: command not found`**
  - Re-run: `export PATH="$HOME/.local/bin:$PATH"` in the same session.
- **CUDA OOM**
  - Reduce model/batch settings in `train.py` and retry.
- **Kernel/package weirdness after reconnect**
  - Restart runtime and rerun `uv sync`.
- **Lost progress after disconnect**
  - Commit/push frequently or sync logs/checkpoints to Drive.

## Optional helper script

This fork includes `scripts/colab_autoresearch.sh` with `setup`, `check`, `train-once`, `loop`, and Drive sync helpers. If you use it, review defaults (`REPO_URL`, paths, branch) before running.
