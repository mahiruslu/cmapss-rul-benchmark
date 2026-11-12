#!/usr/bin/env bash
# WP-4 unattended pipeline: wait for the HPO workers -> final training -> analysis -> report.
# Self-healing: keeps MPS_WORKERS GPU workers alive (a worker exits after a device out-of-memory
# error to free memory; its study claim is released and another worker resumes it).
# Run from the repository root:
#   nohup caffeinate -i bash tools/wp4_pipeline.sh > results/wp4_pipeline.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1
TEZ="$HOME/Library/Mobile Documents/com~apple~CloudDocs/Docs/YL/TEZ"

hpo_done() {
  uv run python - <<'EOF'
import json, sys
from pathlib import Path
models = ["cnn", "lstm", "bilstm", "gru", "tcn", "cnn_lstm", "transformer"]
ok = all(Path(f"results/hpo/best/{m}_{s}.json").exists()
         and json.loads(Path(f"results/hpo/best/{m}_{s}.json").read_text())["n_trials"] >= 50
         for m in models for s in ["FD001", "FD002", "FD003", "FD004"])
sys.exit(0 if ok else 1)
EOF
}

echo "[$(date)] waiting for HPO"
MPS_WORKERS=2   # 3 concurrent MPS workers exhausted the shared GPU memory on a 16 GB M4
until hpo_done; do
  # each worker is a uv parent + python child, so count python processes only
  alive=$(pgrep -f '^[^ ]*python[0-9.]* scripts/run_hpo.py --tag mps' | wc -l | tr -d ' ')
  while [ "$alive" -lt "$MPS_WORKERS" ]; do
    echo "[$(date)] starting MPS worker ($alive alive)"
    RULBENCH_DEVICE=mps nohup uv run python scripts/run_hpo.py --tag mps \
      > "results/hpo/logs/mps_$(date +%s).log" 2>&1 &
    sleep 5
    alive=$((alive + 1))
  done
  sleep 300
done
echo "[$(date)] HPO finished"

echo "[$(date)] final training (3 seeds)"
RULBENCH_DEVICE=mps uv run python scripts/run_final.py
echo "[$(date)] analysis"
uv run python scripts/analyze_wp4.py
echo "[$(date)] report"
uv run --with python-docx python tools/build_ip_report.py
if [ -f "$TEZ/IP1-3_Ilerleme_Raporu.docx" ]; then
  mkdir -p "$TEZ/eski_raporlar"
  mv -n "$TEZ/IP1-3_Ilerleme_Raporu.docx" "$TEZ/eski_raporlar/"
fi
echo "[$(date)] WP-4 pipeline done"
