#!/usr/bin/env python3
"""A ladder of LoRA fine-tunes of a dense model, saved as adapters (no merged weights on disk).

Instruction tuning on Dolly-15k (databricks, CC BY-SA 3.0), disjoint from every evaluation
corpus: chat template of the model, loss on the response tokens only, rank-16 adapters on
every attention and MLP projection of the decoder (the matrices the compressors touch),
AdamW, 10-step linear warm-up then constant learning rate. Adapters are saved at each step
of --save-at; `grid score --configs lora@step<k>` merges one into the dense weights.

    python -m glod lora-ladder --model Qwen/Qwen3-4B --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from pathlib import Path

import torch

from glod.core import compressors as C
from glod.core.model_loader import load_model
from glod.paths import CACHE_DIR, OUT

LOGGER = logging.getLogger("glod.lora")
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def dolly(cache_dir: str, seed: int) -> list[dict]:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl",
                        repo_type="dataset", cache_dir=cache_dir)
    rows = [json.loads(line) for line in open(p)]
    g = torch.Generator().manual_seed(seed)
    return [rows[i] for i in torch.randperm(len(rows), generator=g).tolist()]


def encode(tok, row: dict, max_len: int) -> tuple[list[int], list[int]] | None:
    user = row["instruction"] + (f"\n\n{row['context']}" if row.get("context") else "")
    msgs = [{"role": "user", "content": user}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": row["response"]}], tokenize=True)
    if full[:len(prompt)] != prompt or len(full) <= len(prompt):
        return None
    full = full[:max_len]
    labels = [-100] * len(prompt) + full[len(prompt):]
    return full, labels[:len(full)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-dir", default=CACHE_DIR)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--save-at", type=int, nargs="+", default=[10, 25, 50, 100, 200, 400])
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s | %(message)s",
                        datefmt="%H:%M:%S")
    out = OUT / "lora" / args.model.split("/")[-1]
    if all((out / f"step{s}" / "adapter.safetensors").exists() for s in args.save_at):
        LOGGER.info("adapters exist: %s", out)
        return 0
    torch.manual_seed(args.seed)
    loaded = load_model(args.model, role="ft", device=args.device, dtype="bfloat16", cache_dir=args.cache_dir)
    model, tok, dev = loaded.model, loaded.tokenizer, loaded.device
    for prm in model.parameters():
        prm.requires_grad_(False)
    bank = C.WeightBank(loaded.decoder)
    scale = args.alpha / args.rank
    lora: dict[str, tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    for t in bank.targets:
        if not t.name.endswith(PROJ):
            continue
        out_f, in_f = t.module.weight.shape
        a = torch.nn.Parameter(torch.empty(args.rank, in_f, device=dev, dtype=torch.float32))
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        b = torch.nn.Parameter(torch.zeros(out_f, args.rank, device=dev, dtype=torch.float32))
        lora[t.name] = (a, b)

        def hook(_m, inp, out, a=a, b=b):
            return out + (scale * (inp[0].float() @ a.t() @ b.t())).to(out.dtype)
        t.module.register_forward_hook(hook)
    params = [x for ab in lora.values() for x in ab]
    LOGGER.info("LoRA rank %d on %d matrices (%.1fM parameters)", args.rank, len(lora),
                sum(x.numel() for x in params) / 1e6)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10))
    data = (e for e in (encode(tok, r, args.max_len) for r in dolly(f"{args.cache_dir}/datasets", args.seed)) if e)
    pad = tok.pad_token_id
    t0 = time.time()
    with torch.enable_grad():
        for step in range(1, max(args.save_at) + 1):
            batch = [next(data) for _ in range(args.batch_size)]
            L = max(len(x) for x, _ in batch)
            ids = torch.tensor([x + [pad] * (L - len(x)) for x, _ in batch], device=dev)
            lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in batch], device=dev)
            att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in batch], device=dev)
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                     lab[:, 1:].reshape(-1), ignore_index=-100)
            if not torch.isfinite(loss):
                raise SystemExit(f"loss not finite at step {step}: nothing saved beyond the last checkpoint")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step % 10 == 0 or step == 1:
                LOGGER.info("step %d | loss %.4f | %.0fs", step, loss.item(), time.time() - t0)
            if step in args.save_at:
                from safetensors.torch import save_file
                d = out / f"step{step}"
                d.mkdir(parents=True, exist_ok=True)
                save_file({f"{n}.lora_{k}": x.detach().cpu().contiguous()
                           for n, (a, b) in lora.items() for k, x in (("A", a), ("B", b))},
                          str(d / "adapter.safetensors"))
                (d / "adapter.json").write_text(json.dumps({
                    "model": args.model, "rank": args.rank, "alpha": args.alpha, "lr": args.lr,
                    "batch_size": args.batch_size, "max_len": args.max_len, "step": step,
                    "data": "databricks/databricks-dolly-15k", "seed": args.seed, "loss": loss.item()}))
                LOGGER.info("saved %s", d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
