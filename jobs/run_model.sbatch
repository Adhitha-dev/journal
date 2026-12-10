#!/bin/bash
#SBATCH --job-name=yc_eval
#SBATCH --account=proj-llm-panel-as-a-2026
#SBATCH --qos=t2_standard
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=9G
#SBATCH --time=24:00:00
#SBATCH --open-mode=append
#SBATCH --signal=B:TERM@120
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

MODEL_ID="${1:?Usage: sbatch jobs/run_model.sbatch <hf_model_id> [quant=4bit]}"
QUANT="${2:-4bit}"

# Read pre-downloaded weights from $HOME/hf_cache in offline mode (compute nodes lack direct HF HTTPS)
export HF_HOME="$HOME/hf_cache"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$HOME/journal/logs" "$HOME/journal/results"
cd "$HOME/journal"

source /srv/apps/envs/cosmos-ai/current/bin/activate

echo "=== Host: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) ==="
echo "=== Model: $MODEL_ID | Quant: $QUANT | HF_HOME: $HF_HOME | Restart: ${SLURM_RESTART_COUNT:-0} ==="

# 1. Main 6 conditions (200 cases each)
python -u src/run_eval.py \
  --model "$MODEL_ID" \
  --quant "$QUANT" \
  --conditions orig para hype sub_deg anon recall \
  --replicates 1

# 2. C1 within-model stability check (R=5 replicates on first 50 cases)
python -u src/run_eval.py \
  --model "$MODEL_ID" \
  --quant "$QUANT" \
  --conditions orig \
  --replicates 5 \
  --max-cases 50
