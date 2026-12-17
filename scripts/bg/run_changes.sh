#!/usr/bin/env bash
# Teste PRE-REGISTRADO de mudancas de modelo alem da compressao simulada
# (results/model_changes_predictions.json): arquivos GGUF do llama.cpp, escada de LoRA e
# releases de atualizacao. Um modelo por chamada (CH_MODEL); slurm/changes.sbatch faz o array.
# Arvore separada (fid_changes) com links para os corpora e as referencias fp32 publicadas.
TAG=changes
export GLOD_RESULTS_EXT=${GLOD_RESULTS_EXT:-/local/$USER/ews_results/fid_changes}
source "$(dirname "$0")/_common.sh"
export PYTHONPATH=/local/$USER/pylib_extra${PYTHONPATH:+:$PYTHONPATH}   # gguf-py isolado
export GLOD_EXTRA_CACHE=${GLOD_EXTRA_CACHE:-/raid/$USER/hf_tmp}         # downloads de uso unico
DEVICE=${DEVICE:-cuda:0}
m=${CH_MODEL:?defina CH_MODEL}
REG=results/model_changes_predictions.json
CORPORA=$($PY -c "import json;print(' '.join(json.load(open('$REG'))['corpora']))")
GGUF=$($PY -c "import json;print(' '.join(json.load(open('$REG'))['configs']['gguf']['files']['$m']))")
UPD=$($PY -c "import json;print(' '.join(json.load(open('$REG'))['configs']['updates'].get('$m',[])))")
STEPS=$($PY -c "import json;print(' '.join(str(s) for s in json.load(open('$REG'))['configs']['lora']['steps']))")
SUB=256
PARTS=${PARTS:-"lora gguf upd"}   # subconjunto para refazer uma parte
log "=== inicio $m | registro $(grep -o '"sha256_of_body": "[0-9a-f]*' $REG | cut -c20-35) | saida $GLOD_RESULTS"
gpu_check "$DEVICE"
mkdir -p "$GLOD_EXTRA_CACHE"
short=${m##*/}
for c in $CORPORA; do   # links para o corpus e a referencia fp32 publicados (somente leitura)
  rs=${short}__${c}
  ln -sf "$FID/corpora/$rs.json" "$GLOD_RESULTS/corpora/$rs.json"
  mkdir -p "$GLOD_RESULTS/${rs}__fp32/${rs}__fp32"
  ln -sf "$FID/${rs}__fp32/${rs}__fp32/bf16.pt" "$GLOD_RESULTS/${rs}__fp32/${rs}__fp32/bf16.pt"
done
score() { step "$PY -m glod grid score --model $m --corpus $1 --device $DEVICE --logits-fp32 --subset $SUB --configs $2"; }
# 1) LoRA: treina a escada uma vez e pontua cada passo
[[ " $PARTS " == *" lora "* ]] && step "$PY -m glod lora-ladder --model $m --device $DEVICE" && \
  for s in $STEPS; do for c in $CORPORA; do score "$c" "lora@step$s"; done; done
# 2) GGUF: baixa um arquivo, pontua nos quatro corpora, apaga
[[ " $PARTS " == *" gguf "* ]] && for g in $GGUF; do
  for c in $CORPORA; do score "$c" "gguf@$g"; done
  rm -rf "$GLOD_EXTRA_CACHE/models--$(echo "${g%/*}" | sed 's|/|--|')"
done
# 3) atualizacoes: idem, um release por vez
[[ " $PARTS " == *" upd "* ]] && for u in $UPD; do
  for c in $CORPORA; do score "$c" "ckpt@$u"; done
  rm -rf "$GLOD_EXTRA_CACHE/models--$(echo "$u" | sed 's|/|--|')"
done
finish
