#!/usr/bin/env bash
# Teste pre-registrado de mudancas de modelo (GGUF, LoRA, atualizacoes): uma tarefa por modelo.
#   sbatch slurm/changes.sbatch
#SBATCH --job-name=glod-changes
#SBATCH --partition=h100n3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --array=0-2%2
#SBATCH --output=var/logs/slurm/%x_%A_%a.out
#SBATCH --error=var/logs/slurm/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
MODELS=(Qwen/Qwen3-4B allenai/OLMo-2-0425-1B-Instruct google/gemma-3-4b-it)
export CH_MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
export LOG=${LOG:-$PWD/var/logs/changes_${SLURM_ARRAY_TASK_ID}.txt}
echo "== $CH_MODEL | no $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-?}"
DEVICE=cuda:0 srun --unbuffered scripts/bg/run_changes.sh
