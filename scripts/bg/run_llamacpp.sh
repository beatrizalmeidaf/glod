#!/usr/bin/env bash
# Teste PRE-REGISTRADO (results/gguf_kernels_predictions.json): os arquivos GGUF do teste de
# mudancas de modelo rodados pelos kernels CUDA do proprio llama.cpp (llama-cpp-python),
# mais o modelo denso convertido para BF16 GGUF (piso de kernel). Um modelo por chamada.
TAG=llamacpp
export GLOD_RESULTS_EXT=${GLOD_RESULTS_EXT:-/local/$USER/ews_results/fid_changes}
source "$(dirname "$0")/_common.sh"
module load cuda12.6/toolkit 2>/dev/null || true       # runtime CUDA/cuBLAS do llama.cpp
export PYTHONPATH=/local/$USER/pylib_llama:$ROOT${PYTHONPATH:+:$PYTHONPATH}
export GLOD_FID=$FID
EXTRA=${GLOD_EXTRA_CACHE:-/raid/$USER/hf_tmp}
DENSE=${DENSE_DIR:-/raid/$USER/hf_tmp/dense_gguf}
m=${CH_MODEL:?defina CH_MODEL}
short=${m##*/}
REG=results/gguf_kernels_predictions.json
CORPORA=$($PY -c "import json;print(' '.join(json.load(open('$REG'))['corpora']))")
GGUF=$($PY -c "import json;print(' '.join(json.load(open('$REG'))['files']['$m']))")
log "=== inicio $m | registro $(grep -o '"sha256_of_body": "[0-9a-f]*' $REG | cut -c20-35) | saida $GLOD_RESULTS/llamacpp"
gpu_check cuda:0
mkdir -p "$EXTRA"
sc() { step "$PY -m glod.pipelines.fidelity.llamacpp_score --model $m --corpus $1 --gguf $2 --label $3"; }
for c in $CORPORA; do sc "$c" "$DENSE/$short-BF16.gguf" dense-BF16; done
for g in $GGUF; do
  f=$($PY -c "from huggingface_hub import hf_hub_download as h; import os; print(h('${g%/*}', '${g##*/}', cache_dir='$EXTRA', token=os.environ.get('HF_TOKEN')))") || { log "FALHOU download $g"; continue; }
  lab=${g##*/}; lab=${lab%.gguf}
  for c in $CORPORA; do sc "$c" "$f" "$lab"; done
  rm -rf "$EXTRA/models--$(echo "${g%/*}" | sed 's|/|--|')"
done
finish
