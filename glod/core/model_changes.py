"""Model changes other than compression, written into the WeightBank like a compressor.

Three kinds, all applied to the dense model in place and undone by ``bank.restore()``:

* ``load_gguf``: a llama.cpp GGUF file (Q4_K_M, Q6_K, ...). Every quantized matrix
  (attention and MLP projections, token embedding, output head) is dequantized
  exactly with ``gguf-py``. RMSNorm weights are copied as stored, since files converted
  from an AWQ checkpoint fold channel scales into them; Gemma's are kept from the dense
  model, because GGUF stores them with a +1 offset that HF applies at run time.
* ``load_full_checkpoint``: another released checkpoint with the same architecture
  and tokenizer (a version update, a post-training stage): every decoder tensor.
* ``apply_lora``: a low-rank adapter trained by ``glod.pipelines.finetune.lora_ladder``,
  merged as W + (alpha/r) B A.

The output head is also replaced, so the fp32 head of ``use_fp32_logits`` sees the
changed weights; its original is kept in ``bank.extra`` like any other tensor.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)

GGUF_MAP = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
            "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
            "ffn_down": "mlp.down_proj"}
# RMSNorm weights ship unquantized; AWQ-derived files fold their channel scales into them,
# so they are copied too (except Gemma, whose GGUF norms carry a +1 offset).
GGUF_NORMS = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
              "attn_post_norm": "post_attention_layernorm", "ffn_post_norm": "post_feedforward_layernorm",
              "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm"}


def _norm_key(k: str) -> str:
    """'model.language_model.layers.0...' / 'model.layers.0...' -> 'layers.0...'."""
    return re.sub(r"^(?:model\.)?(?:language_model\.)?(?:model\.)?", "", k)


def _decoder_params(bank) -> dict[str, torch.nn.Parameter]:
    # the skip wrapper inserts '.layer.' (layers.N.layer.self_attn...)
    return {re.sub(r"(layers\.\d+)\.layer\.", r"\1.", n): p for n, p in bank.decoder.named_parameters()}


def _text_config(model):
    return getattr(model.config, "text_config", model.config)


@torch.no_grad()
def _write(bank, model, tensors: dict[str, torch.Tensor], allow_partial_rows: bool = False) -> dict:
    """Copy decoder-relative tensors (and 'lm_head.weight') into the live model.

    Target Linear weights are restored by the bank from their own originals; every
    other tensor is saved in ``bank.extra`` before it is overwritten.
    """
    params = _decoder_params(bank)
    target_ptr = {t.module.weight.data_ptr(): t for t in bank.targets}
    rel, n_targets, n_extra, partial = [], 0, 0, []
    head = model.get_output_embeddings()
    tied_head = "lm_head.weight" not in tensors and "embed_tokens.weight" in tensors
    items = list(tensors.items())
    if tied_head:
        items.append(("lm_head.weight", tensors["embed_tokens.weight"]))
    for name, v in items:
        live = head.weight if name == "lm_head.weight" else params.get(name)
        if live is None:
            continue
        v = v.to(torch.float32)
        if v.shape != live.shape:
            if v.dim() == 2 and v.shape[::-1] == live.shape:
                v = v.t()
            elif allow_partial_rows and v.dim() == 2 and v.shape[1] == live.shape[1]:
                partial.append(f"{name}: {v.shape[0]} of {live.shape[0]} rows")
                n = min(v.shape[0], live.shape[0])
                v = torch.cat([v[:n], live.data[n:].float().cpu()], 0)
            else:
                raise ValueError(f"{name}: shape {tuple(v.shape)} vs model {tuple(live.shape)}")
        t = target_ptr.get(live.data_ptr())
        if t is not None:
            w0 = t.original.float()
            rel.append(((v - w0).norm() / w0.norm()).item())
            n_targets += 1
        else:
            key = "__head__" if name == "lm_head.weight" else name
            if key not in bank.extra:
                bank.extra[key] = (live.data, live.data.detach().to("cpu", copy=True))
            n_extra += 1
        live.data.copy_(v.to(live.dtype).to(live.device))
    if n_targets != len(bank.targets):
        raise RuntimeError(f"only {n_targets} of {len(bank.targets)} decoder matrices were found")
    rel.sort()
    return {"targets_loaded": n_targets, "other_tensors_loaded": n_extra,
            "median_rel_change": rel[len(rel) // 2], "max_rel_change": rel[-1],
            "partial_rows": partial}


def _unpermute(w: torch.Tensor, n_head: int) -> torch.Tensor:
    """Inverse of convert_hf_to_gguf's q/k permutation for LLaMA-style rotary layouts."""
    rows = w.shape[0]
    return w.reshape(n_head, rows // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


@torch.no_grad()
def load_gguf(bank, model, path: str | Path) -> dict:
    from gguf import GGUFReader
    from gguf.quants import dequantize

    cfg = _text_config(model)
    n_head = cfg.num_attention_heads
    n_kv = getattr(cfg, "num_key_value_heads", None) or n_head
    originals = {t.name + ".weight": t.original for t in bank.targets}
    reader = GGUFReader(str(path))
    tensors: dict[str, torch.Tensor] = {}
    types: dict[str, int] = {}
    permuted = 0
    def field(key):
        f = reader.fields.get(key)
        return bytes(f.parts[f.data[0]]).decode() if f is not None else ""

    arch = field("general.architecture")
    copy_norms = not arch.startswith("gemma")
    for t in reader.tensors:
        m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", t.name)
        if copy_norms and m and m.group(2) in GGUF_NORMS:
            tensors[f"layers.{m.group(1)}.{GGUF_NORMS[m.group(2)]}.weight"] = \
                torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type))).float()
            continue
        if copy_norms and t.name == "output_norm.weight":
            tensors["norm.weight"] = torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type))).float()
            continue
        if m and m.group(2) in GGUF_MAP:
            name = f"layers.{m.group(1)}.{GGUF_MAP[m.group(2)]}.weight"
        elif t.name == "token_embd.weight":
            name = "embed_tokens.weight"
        elif t.name == "output.weight":
            name = "lm_head.weight"
        else:
            continue  # rope tables (and Gemma norms): kept from the dense model
        w = torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type))).float()
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
        w0 = originals.get(name)
        if w0 is not None and w.shape[::-1] == w0.shape and w.shape != w0.shape:
            w = w.t().contiguous()
        if w0 is not None and m and m.group(2) in ("attn_q", "attn_k"):
            # llama.cpp permutes q/k rows for LLaMA-style rotary layouts; keep whichever layout matches
            heads = n_head if m.group(2) == "attn_q" else n_kv
            alt = _unpermute(w, heads)
            w0f = w0.float()
            if (alt - w0f).norm() < (w - w0f).norm():
                w, permuted = alt, permuted + 1
        tensors[name] = w
    meta = _write(bank, model, tensors, allow_partial_rows=True)
    meta.update({"gguf_types": types, "qk_unpermuted": permuted, "file": Path(path).name,
                 "source_name": field("general.name"), "norms_copied": copy_norms})
    if meta["median_rel_change"] > 0.5:
        raise RuntimeError(f"GGUF layout looks wrong: median relative change {meta['median_rel_change']:.3f}")
    return meta


@torch.no_grad()
def load_full_checkpoint(bank, model, repo: str, cache_dir: str | None) -> dict:
    from transformers import AutoModelForCausalLM

    other = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, cache_dir=cache_dir,
                                                 low_cpu_mem_usage=True)
    sd = {_norm_key(k): v for k, v in other.state_dict().items()}
    tied = bool(getattr(_text_config(other), "tie_word_embeddings", False) or
                getattr(other.config, "tie_word_embeddings", False))
    if tied:
        sd.pop("lm_head.weight", None)
    del other
    meta = _write(bank, model, sd)
    meta.update({"checkpoint": repo, "tied_head": tied})
    return meta


@torch.no_grad()
def apply_lora(bank, path: str | Path) -> dict:
    from safetensors.torch import load_file

    path = Path(path)
    cfg = json.loads((path / "adapter.json").read_text())
    sd = load_file(str(path / "adapter.safetensors"))
    scale = cfg["alpha"] / cfg["rank"]
    n, rel = 0, []
    for t in bank.targets:
        a, b = sd.get(f"{t.name}.lora_A"), sd.get(f"{t.name}.lora_B")
        if a is None:
            continue
        w0 = t.original.float()
        delta = scale * (b.float() @ a.float())
        rel.append((delta.norm() / w0.norm()).item())
        t.module.weight.copy_((w0 + delta).to(t.module.weight.dtype).to(t.module.weight.device))
        n += 1
    if n == 0:
        raise RuntimeError(f"no adapter matrix of {path} matches the model")
    rel.sort()
    return {"adapter": str(path), "matrices": n, "step": cfg.get("step"),
            "median_rel_change": rel[len(rel) // 2], "max_rel_change": rel[-1]}
