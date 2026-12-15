#!/usr/bin/env bash
# Teste multilingue pre-registrado: uma tarefa do array por modelo (QOS onejob: 2 rodando por vez).
#   sbatch slurm/multilingual.sbatch
#SBATCH --job-name=glod-multi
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
MODELS=(google/gemma-3-4b-it Qwen/Qwen3-8B NousResearch/Meta-Llama-3-8B-Instruct)
export MULTI_MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
export LOG=$PWD/var/logs/multi_${SLURM_ARRAY_TASK_ID}.txt
echo "== $MULTI_MODEL | no $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-?}"
DEVICE=cuda:0 srun --unbuffered scripts/bg/run_multi.sh
