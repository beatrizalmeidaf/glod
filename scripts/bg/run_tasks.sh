#!/usr/bin/env bash
# Teste PRE-REGISTRADO (results/task_stage3_predictions.json): geracao livre em MMLU-en e MBPP
# com as configuracoes publicadas, prompts fora dos corpora de referencia. Um modelo por chamada.
TAG=tasks
export GLOD_RESULTS_EXT=${GLOD_RESULTS_EXT:-/local/$USER/ews_results/fid_tasks}
source "$(dirname "$0")/_common.sh"
m=${CH_MODEL:?defina CH_MODEL}
short=${m##*/}
REG=results/task_stage3_predictions.json
CONFIGS=$($PY -c "import json;print(' '.join(['bf16']+json.load(open('$REG'))['configs']))")
log "=== inicio $m | registro $(grep -o '"sha256_of_body": "[0-9a-f]*' $REG | cut -c20-35) | saida $GLOD_RESULTS/closedloop"
gpu_check cuda:0
for task in mmlu mbpp; do
  read -r inlist tfroot tfc n <<<"$($PY -c "import json;t=json.load(open('$REG'))['tasks']['$task'];print(int('$m' in t['models']), t['tf_root'].replace('\$USER','$USER'), t['tf_corpus'], t['n'])")"
  [ "$inlist" = 1 ] || continue
  step "$PY -m glod closedloop $task --model $m --configs $CONFIGS --n $n --exclude $tfroot/corpora/${short}__${tfc}.json --device ${DEVICE:-cuda:0}"
done
finish
