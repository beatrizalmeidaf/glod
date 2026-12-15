#!/usr/bin/env bash
# Teste multilingue PRE-REGISTRADO (results/multilingual_predictions.json): Wikipedia nativa em
# seis idiomas, tres modelos do estudo, as doze configuracoes simuladas, cabeca de saida fp32.
# Um modelo por chamada (MULTI_MODEL); o sbatch slurm/multilingual.sbatch faz o array.
TAG=multi
export GLOD_RESULTS_EXT=${GLOD_RESULTS_EXT:-/local/$USER/ews_results/fid_multi}
source "$(dirname "$0")/_common.sh"
DEVICE=${DEVICE:-cuda:0}
m=${MULTI_MODEL:?defina MULTI_MODEL}
CORPORA=${MULTI_CORPORA:-"wiki_pt wiki_de wiki_ru wiki_zh wiki_hi wiki_ar"}
CONF="u8 u6 u5 u4 g4 mag20 kv4 kv3 gptq4 awq4 sgpt50 wanda50"
# o subconjunto de vocabulario completo (checagem de truncamento) nao entra neste teste: 512
# posicoes em vez de 4096 mantem cada referencia abaixo de ~0,6 GB no disco local
SUB=512
log "=== inicio $m | registro $(grep -o '"sha256_of_body": "[0-9a-f]*' results/multilingual_predictions.json | cut -c20-35) | saida $GLOD_RESULTS"
gpu_check "$DEVICE"
prefetch "$m" || { finish; exit 1; }
for c in $CORPORA; do
  step "$PY -m glod grid gen --model $m --corpus $c --device $DEVICE" || continue
  for cfg in bf16 $CONF; do
    step "$PY -m glod grid score --model $m --corpus $c --device $DEVICE --logits-fp32 --subset $SUB --configs bf16 $cfg"
  done
done
finish
