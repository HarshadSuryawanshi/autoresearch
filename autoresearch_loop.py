"""Autonomous experiment loop with provider abstraction.

Loop:
1) Ask provider for a train.py proposal
2) Run 5-minute train (fixed by prepare.py)
3) Parse val_bpb and peak_vram_mb
4) Keep commit if improved, otherwise revert
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

from llm_providers import build_provider, parse_json_response

REPO = Path(__file__).resolve().parent
TRAIN = REPO / "train.py"
PROGRAM = REPO / "program.md"
RESULTS = REPO / "results.tsv"
RUN_LOG = REPO / "run.log"


def sh(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=REPO, shell=True, text=True, capture_output=True, check=check)


def ensure_results_tsv() -> None:
    if not RESULTS.exists():
        RESULTS.write_text("commit\tval_bpb\tmemory_gb\tstatus\tdescription\n")


def parse_metrics(log_text: str) -> tuple[float | None, float | None]:
    m1 = re.search(r"^val_bpb:\s+([0-9.]+)", log_text, flags=re.M)
    m2 = re.search(r"^peak_vram_mb:\s+([0-9.]+)", log_text, flags=re.M)
    val = float(m1.group(1)) if m1 else None
    mb = float(m2.group(1)) if m2 else None
    return val, mb


def load_best_from_results() -> float | None:
    if not RESULTS.exists():
        return None
    lines = [ln for ln in RESULTS.read_text().splitlines()[1:] if ln.strip()]
    vals = []
    for ln in lines:
        cols = ln.split("\t")
        if len(cols) >= 4 and cols[3] == "keep":
            try:
                vals.append(float(cols[1]))
            except ValueError:
                pass
    return min(vals) if vals else None


def current_train_snapshot(max_chars: int = 12000) -> str:
    text = TRAIN.read_text()
    return text[:max_chars]


def append_result(commit: str, val_bpb: float, peak_mb: float, status: str, desc: str) -> None:
    mem_gb = peak_mb / 1024.0 if peak_mb else 0.0
    row = f"{commit}\t{val_bpb:.6f}\t{mem_gb:.1f}\t{status}\t{desc.strip()}\n"
    with RESULTS.open("a") as f:
        f.write(row)


def propose_change(provider, best_val: float | None) -> tuple[str, str]:
    prompt = f"""
You are improving train.py for lower validation bits-per-byte under fixed 5-minute training.
Constraints:
- Edit only train.py content.
- Keep code runnable on single CUDA GPU.
- Keep changes reasonably simple and coherent.
- Return STRICT JSON with keys:
  - description: short summary of hypothesis
  - train_py: full updated train.py file content

Current best val_bpb: {best_val if best_val is not None else 'none yet (baseline)'}

Program instructions:\n{PROGRAM.read_text()[:6000]}

Current train.py (possibly truncated):\n{current_train_snapshot()}
"""
    raw = provider.generate(prompt)
    data = parse_json_response(raw)
    desc = data["description"].strip()
    train_py = data["train_py"]
    if "val_bpb" not in train_py or "TIME_BUDGET" not in (REPO / "prepare.py").read_text():
        # weak sanity guard to avoid obvious malformed generations
        pass
    return desc, train_py


def run_experiment() -> tuple[float | None, float | None, str]:
    cmd = "uv run train.py > run.log 2>&1"
    proc = sh(cmd, check=False)
    log_text = RUN_LOG.read_text() if RUN_LOG.exists() else (proc.stdout + "\n" + proc.stderr)
    val, peak = parse_metrics(log_text)
    return val, peak, log_text


def git_commit(msg: str) -> str:
    sh("git add train.py")
    sh(f"git commit -m {msg!r}")
    commit = sh("git rev-parse --short HEAD").stdout.strip()
    return commit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--baseline-first", action="store_true", default=True)
    args = parser.parse_args()

    ensure_results_tsv()
    provider = build_provider()
    best = load_best_from_results()

    if best is None and args.baseline_first:
        print("Running baseline...")
        val, peak, _ = run_experiment()
        commit = sh("git rev-parse --short HEAD").stdout.strip()
        status = "keep" if val is not None else "crash"
        append_result(commit, val or 0.0, peak or 0.0, status, "baseline")
        if val is not None:
            best = val
        print(f"Baseline val_bpb={val}")

    for i in range(args.iterations):
        print(f"\n=== Iteration {i+1}/{args.iterations} | best={best} ===")
        base_commit = sh("git rev-parse --short HEAD").stdout.strip()
        desc, new_train = propose_change(provider, best)
        TRAIN.write_text(new_train)

        try:
            commit = git_commit(f"exp: {desc[:80]}")
        except subprocess.CalledProcessError:
            print("No valid diff produced; skipping.")
            sh(f"git reset --hard {base_commit}")
            continue

        val, peak, log = run_experiment()
        if val is None:
            append_result(commit, 0.0, 0.0, "crash", desc)
            print("Crash detected; reverting.")
            sh(f"git reset --hard {base_commit}")
            continue

        improved = (best is None) or (val < best)
        status = "keep" if improved else "discard"
        append_result(commit, val, peak or 0.0, status, desc)

        if improved:
            best = val
            print(f"KEEP {commit}: val_bpb={val:.6f}")
        else:
            print(f"DISCARD {commit}: val_bpb={val:.6f} >= {best:.6f}; reverting")
            sh(f"git reset --hard {base_commit}")

        if "CUDA out of memory" in log:
            print("Hint: model proposed too large for this GPU.")


if __name__ == "__main__":
    main()
