"""Score a GGUF file through llama.cpp's own CUDA kernels against a published reference.

Each reference sequence (prompt + greedy continuation of the dense HF model) is evaluated
alone by llama-cpp-python with every layer on the GPU and llama.cpp's default kernels.
The logits at the generated positions are compared with the stored fp32-head reference
exactly as in ``glod.core.fidelity.score_fidelity``: arg-max flips against the reference
top-1, and KL and total variation on the reference top-64 plus an aggregated tail.

    python -m glod.pipelines.fidelity.llamacpp_score --model google/gemma-3-4b-it \
        --corpus gsm8k --gguf /path/file.gguf --label Q4_K_M [--limit 5]

Writes ``$GLOD_RESULTS/llamacpp/<model short>__<corpus>/<label>.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch

from glod.corpora.token_oracle import GeneratedCorpus


def _paths(model: str, corpus: str):
    fid = Path(os.environ.get("GLOD_FID", f"/local/{os.environ['USER']}/ews_results/fid"))
    rs = f"{model.split('/')[-1]}__{corpus}"
    return fid / "corpora" / f"{rs}.json", fid / f"{rs}__fp32" / f"{rs}__fp32" / "bf16.pt", rs


@torch.inference_mode()
def score(model: str, corpus: str, gguf: str, label: str, limit: int | None = None) -> dict:
    from llama_cpp import Llama, __version__ as lcp_version

    cpath, rpath, rs = _paths(model, corpus)
    corp = GeneratedCorpus.from_dict(json.loads(cpath.read_text()))
    ref = torch.load(rpath, map_location="cpu", mmap=True, weights_only=False)
    n_seq = len(corp.gen_ids) if limit is None else min(limit, len(corp.gen_ids))
    max_len = max(len(p) + len(g) for p, g in zip(corp.prompt_ids[:n_seq], corp.gen_ids[:n_seq]))
    t0 = time.time()
    llm = Llama(model_path=gguf, n_gpu_layers=-1, n_ctx=max_len + 8, n_batch=512, n_ubatch=512,
                logits_all=True, verbose=False, seed=0)
    vocab = llm.n_vocab()
    dev = torch.device("cuda")
    offsets = [0]
    for g in corp.gen_ids:
        offsets.append(offsets[-1] + len(g))
    flips, kls, tvs, nonfinite = [], [], [], 0
    for i in range(n_seq):
        p, g = corp.prompt_ids[i], corp.gen_ids[i]
        llm.reset()
        llm.eval(list(p) + list(g))
        logits = torch.from_numpy(llm.scores[len(p) - 1: len(p) - 1 + len(g)].copy()).to(dev)
        logp = logits.double().log_softmax(-1)
        if not torch.isfinite(logp).all():
            nonfinite += 1
            continue
        a, b = offsets[i], offsets[i] + len(g)
        top1 = logp.argmax(-1).cpu()
        rv = ref["topv"][a:b].to(dev).double()
        ri = ref["topi"][a:b].to(dev).long()
        qv = logp.gather(-1, ri.clamp(max=vocab - 1)).masked_fill(ri >= vocab, -1e4)
        P, Q = rv.exp(), qv.exp()
        tailP, tailQ = (1 - P.sum(-1)).clamp(min=1e-30), (1 - Q.sum(-1)).clamp(min=1e-30)
        kls.append(((P * (rv - qv)).sum(-1) + tailP * (tailP.log() - tailQ.log())).cpu())
        tvs.append((0.5 * ((P - Q).abs().sum(-1) + (tailP - tailQ).abs())).cpu())
        flips.append((top1 != ref["top1"][a:b].long()).double())
    F, K, T = torch.cat(flips), torch.cat(kls), torch.cat(tvs)
    out = {"model": model, "corpus": corpus, "label": label, "file": Path(gguf).name,
           "flip": F.mean().item(), "kl": K.mean().item(), "tv": T.mean().item(),
           "n_tokens": int(F.numel()), "n_seq": n_seq, "nonfinite_seqs": nonfinite,
           "finite": bool(math.isfinite(K.mean().item()) and math.isfinite(T.mean().item())),
           "n_vocab_gguf": vocab, "llama_cpp_python": lcp_version, "seconds": round(time.time() - t0, 1)}
    res = Path(os.environ["GLOD_RESULTS"]) / "llamacpp" / rs
    res.mkdir(parents=True, exist_ok=True)
    if limit is None:
        (res / f"{label}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N sequences, nothing written")
    a = ap.parse_args(argv)
    score(a.model, a.corpus, a.gguf, a.label, a.limit)


if __name__ == "__main__":
    main()
