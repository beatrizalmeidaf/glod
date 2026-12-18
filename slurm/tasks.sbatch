#!/usr/bin/env bash
# Teste pre-registrado: geracao livre em MMLU-en e MBPP; uma tarefa por modelo.
#   sbatch slurm/tasks.sbatch
#SBATCH --job-name=glod-tasks
#SBATCH --partition=h100n3
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --array=0-10%3
#SBATCH --output=var/logs/slurm/%x_%A_%a.out
#SBATCH --error=var/logs/slurm/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
MODELS=(Qwen/Qwen3-4B google/gemma-3-4b-it microsoft/Phi-3.5-mini-instruct mistralai/Mistral-7B-Instruct-v0.3
        NousResearch/Meta-Llama-3-8B-Instruct allenai/OLMo-2-0425-1B-Instruct google/gemma-3-1b-it
        allenai/OLMo-2-1124-7B-Instruct Qwen/Qwen3-8B google/gemma-3-12b-it Qwen/Qwen3-14B)
export CH_MODEL=${MODELS[$SLURM_ARRAY_TASK_ID]}
export LOG=${LOG:-$PWD/var/logs/tasks_${SLURM_ARRAY_TASK_ID}.txt}
echo "== $CH_MODEL | no $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-?}"
DEVICE=cuda:0 srun --unbuffered scripts/bg/run_tasks.sh
