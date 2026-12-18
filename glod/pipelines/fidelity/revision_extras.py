#!/usr/bin/env python3
"""Analises adicionadas na revisao para a ACL (todas em CPU, sobre artefatos ja gravados).

    python -m glod revision-extras kappa       # dispersao de kappa so com referencias bem amostradas
    python -m glod revision-extras efficiency  # quantas sequencias TV e a contagem de flips precisam
    python -m glod revision-extras stage3      # flips/TV/KL teacher-forced vs respostas finais alteradas (GSM8K)
    python -m glod revision-extras ppl         # mudanca de perplexidade no mesmo protocolo de KL e TV
    GLOD_RESULTS=/local/$USER/ews_results/fid_multi python -m glod revision-extras multi   # criterios L1-L5
    python -m glod revision-extras lookup      # ler um KL/TV publicado: erro com constantes por corpus, modelo nao visto
    GLOD_RESULTS=/local/$USER/ews_results/fid_wild python -m glod revision-extras fp8
    GLOD_RESULTS=/local/$USER/ews_results/fid_changes python -m glod revision-extras changes  # G1-G3, F1-F3, U1-U3
    GLOD_RESULTS=/local/$USER/ews_results/fid_tasks python -m glod revision-extras tasks      # T1-T4, MMLU-en e MBPP

Cada subcomando grava analysis/revision_<nome>.json na arvore GLOD_RESULTS.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from glod.paths import OUT as ROOT

AN = ROOT / "analysis"
KAPPA_WIN = (1e-3, 0.05)


def _load(p: Path) -> dict:
    return torch.load(p, map_location="cpu", mmap=True, weights_only=False)


def _write(name: str, obj: dict) -> None:
    AN.mkdir(parents=True, exist_ok=True)
    (AN / f"revision_{name}.json").write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"-> {AN / f'revision_{name}.json'}")


# ---------------------------------------------------------------- kappa
def cmd_kappa(args) -> None:
    """kappa (Eq. 4) por referencia, e a dispersao entre referencias por numero minimo de configuracoes."""
    rows = list(csv.DictReader(open(args.csv)))
    by_ref: dict[tuple, list] = defaultdict(list)
    for r in rows:
        kl, fl = float(r["kl"]), float(r["flip"])
        if KAPPA_WIN[0] < kl < KAPPA_WIN[1]:
            by_ref[(r["model"], r["corpus"])].append(fl / math.sqrt(kl))
    out = {"n_refs_total": len(by_ref), "by_min_configs": {}}
    for nmin in (1, 2, 3, 4, 6):
        ks = {k: float(np.median(v)) for k, v in by_ref.items() if len(v) >= nmin}
        if not ks:
            continue
        vals = np.array(list(ks.values()))
        # dentro de um modelo: razao max/min entre corpora gerados (mix, gsm8k, mmlu_en, wikitext)
        per_model = defaultdict(dict)
        for (m, c), k in ks.items():
            per_model[m][c] = k
        gen = ("mix", "gsm8k", "mmlu_en", "wikitext")
        within = [max(d[c] for c in gen) / min(d[c] for c in gen) for d in per_model.values()
                  if all(c in d for c in gen)]
        order_ok = [d["gsm8k"] < d["mix"] < d["mmlu_en"] < d["wikitext"] for d in per_model.values()
                    if all(c in d for c in gen)]
        out["by_min_configs"][nmin] = {
            "n_refs": len(ks), "min": float(vals.min()), "max": float(vals.max()),
            "spread": float(vals.max() / vals.min()),
            "p5_p95_spread": float(np.percentile(vals, 95) / np.percentile(vals, 5)),
            "n_models_all_gen": len(within),
            "within_model_spread": [float(min(within)), float(max(within))] if within else None,
            "order_holds": f"{sum(order_ok)}/{len(order_ok)}",
        }
        print(f"n>={nmin}: {len(ks)} refs, kappa {vals.min():.3f}-{vals.max():.3f} ({vals.max()/vals.min():.2f}x); "
              f"within model {min(within) if within else float('nan'):.2f}-{max(within) if within else float('nan'):.2f}x "
              f"over {len(within)} models; order {sum(order_ok)}/{len(order_ok)}")
    # dispersao do kappa de UMA referencia: bootstrap sobre as suas configuracoes na janela
    rng = np.random.default_rng(0)
    rel = []
    for v in by_ref.values():
        if len(v) >= 2:
            b = [np.median(rng.choice(v, len(v))) for _ in range(500)]
            rel.append(float(np.std(b) / np.median(v)))
    out["bootstrap_rel_sd_kappa_median"] = float(np.median(rel))
    print(f"bootstrap relative s.d. of a reference's kappa (refs with >=2 configs): median {np.median(rel):.3f}")
    _write("kappa", out)


# --------------------------------------------------------------- lookup
def cmd_lookup(args) -> None:
    """Ler um numero publicado: prever os flips de um modelo NAO visto a partir de KL ou TV num corpus conhecido,
    com constantes por corpus estimadas nos outros modelos (deixa-um-modelo-de-fora)."""
    rows = list(csv.DictReader(open(args.csv)))
    for r in rows:
        for k in ("kl", "flip", "tv"):
            r[k] = float(r[k])
    W = [r for r in rows if 1e-3 < r["kl"] < 0.25 and r["flip"] > 0]
    models = sorted({r["model"] for r in W})
    err = defaultdict(list)
    for m in models:
        tr = [r for r in W if r["model"] != m]
        te = [r for r in W if r["model"] == m]
        corp = {r["corpus"] for r in tr}
        kc = {c: np.median([r["flip"] / math.sqrt(r["kl"]) for r in tr if r["corpus"] == c]) for c in corp}
        tc = {c: np.median([r["flip"] / r["tv"] for r in tr if r["corpus"] == c]) for c in corp}
        kg = np.median([r["flip"] / math.sqrt(r["kl"]) for r in tr])
        for r in te:
            if r["corpus"] not in kc:
                continue
            e = lambda pred: abs(pred - r["flip"]) / r["flip"]
            err["kl_global"].append(e(kg * math.sqrt(r["kl"])))
            err["kl_corpus"].append(e(kc[r["corpus"]] * math.sqrt(r["kl"])))
            err["tv_no_constant"].append(e(r["tv"]))
            err["tv_corpus"].append(e(tc[r["corpus"]] * r["tv"]))
    out = {"n": len(err["tv_corpus"]), "n_models": len(models), "errors": {}, "table": {}}
    for k, v in err.items():
        out["errors"][k] = {"median": float(np.median(v)), "p90": float(np.percentile(v, 90))}
        print(f"{k:15s} median {100*np.median(v):5.1f}%  p90 {100*np.percentile(v, 90):5.1f}%")
    for c in sorted({r["corpus"] for r in W}):
        s = [r for r in W if r["corpus"] == c]
        out["table"][c] = {"kappa": float(np.median([r["flip"] / math.sqrt(r["kl"]) for r in s])),
                           "flips_over_tv": float(np.median([r["flip"] / r["tv"] for r in s])), "n": len(s)}
        print(f"  {c:14s} kappa {out['table'][c]['kappa']:.3f}  flips/TV {out['table'][c]['flips_over_tv']:.3f}  n={len(s)}")
    ex = {(r["config"], r["corpus"]): r for r in rows if r["model"] == "gemma-3-4b-it"}
    out["example"] = {k: ex[k] for k in (("u6", "wikitext_nat"), ("awq4", "gsm8k")) if k in ex}
    out["example"] = {f"{a}@{b}": v for (a, b), v in out["example"].items()}
    print("example:", out["example"])
    _write("lookup", out)


# ------------------------------------------------------------------ ppl
def cmd_ppl(args) -> None:
    """Mudanca de perplexidade (delta NLL no texto de referencia) como leitura de decisoes, no mesmo
    protocolo de KL e TV: dispersao da conversao, inversoes entre relatorios, modelo nao visto."""
    from glod.pipelines.fidelity.kl_reversals import rates

    rows = list(csv.DictReader(open(args.csv)))
    want = {(r["model"], r["corpus"], r["config"]): r for r in rows}
    found = {}
    for (m, c) in {(r["model"], r["corpus"]) for r in rows}:
        rs = m if c == "mix" else f"{m}__{c}"
        d = ROOT / rs / rs
        if not (d / "bf16.pt").exists():
            continue
        ref_lp = _load(d / "bf16.pt")["logprob"].double()
        for key, r in want.items():
            if key[0] != m or key[1] != c:
                continue
            f = d / f"{key[2].replace('/', '--')}.pt"
            if not f.exists():
                continue
            lp = _load(f)["logprob"].double()
            found[key] = float((ref_lp - lp).mean())
    keys = [k for k in want if k in found]
    print(f"delta NLL for {len(keys)} of {len(want)} configurations; {sum(found[k] <= 0 for k in keys)} not positive")
    R = [{**want[k], "dnll": found[k]} for k in keys]
    for r in R:
        for k in ("kl", "flip", "tv"):
            r[k] = float(r[k])
    out = {"n": len(R), "n_nonpositive": int(sum(r["dnll"] <= 0 for r in R))}
    P = [r for r in R if r["dnll"] > 0 and r["flip"] > 0]
    # forma: expoente de flips em delta NLL por referencia
    exps = []
    for ref in {(r["model"], r["corpus"]) for r in P}:
        s = [r for r in P if (r["model"], r["corpus"]) == ref and 1e-3 < r["kl"] < 2]
        if len(s) >= 8:
            exps.append(np.polyfit(np.log([r["dnll"] for r in s]), np.log([r["flip"] for r in s]), 1)[0])
    out["exponent_median"] = float(np.median(exps)); out["exponent_range"] = [float(min(exps)), float(max(exps))]
    print(f"exponent of flips on dNLL: median {np.median(exps):.3f} ({min(exps):.3f}-{max(exps):.3f}), {len(exps)} refs")
    # dispersao entre referencias da conversao (mediana por referencia na janela do kappa)
    def spread(fn):
        per = defaultdict(list)
        for r in P:
            if 1e-3 < r["kl"] < 0.05:
                per[(r["model"], r["corpus"])].append(fn(r))
        med = np.array([np.median(v) for v in per.values()])
        return float(med.max() / med.min()), float(np.percentile(med, 95) / np.percentile(med, 5))
    sp = {"tv": spread(lambda r: r["flip"] / r["tv"]), "sqrt_kl": spread(lambda r: r["flip"] / math.sqrt(r["kl"])),
          "sqrt_dnll": spread(lambda r: r["flip"] / math.sqrt(r["dnll"])), "dnll": spread(lambda r: r["flip"] / r["dnll"])}
    out["spread_across_refs"] = {k: {"max_min": v[0], "p95_p5": v[1]} for k, v in sp.items()}
    for k, v in sp.items():
        print(f"  per-reference conversion spread {k:10s} max/min {v[0]:5.2f}x  p95/p5 {v[1]:5.2f}x")
    # inversoes entre relatorios (mesmo protocolo de kl_reversals), dNLL no lugar da TV
    Q = [r for r in R if r["kl"] > 0 and r["flip"] > 0 and r["tv"] > 0]
    model = np.array([r["model"] for r in Q]); corpus = np.array([r["corpus"] for r in Q])
    lf = np.log([r["flip"] for r in Q]); lk = np.log([r["kl"] for r in Q])
    lt = np.log([r["tv"] for r in Q]); ld = np.array([r["dnll"] for r in Q])   # ordem: valor cru (pode ser <= 0)
    models = sorted(set(model))
    a = rates(model, corpus, lf, lk, lt, models, 0.10)
    b = rates(model, corpus, lf, ld, lt, models, 0.10)    # coluna "kl" de b = dNLL
    rng = np.random.default_rng(0)
    boot = defaultdict(list)
    for _ in range(args.boot):
        pick = list(rng.choice(models, len(models)))
        bb = rates(model, corpus, lf, ld, lt, pick, 0.10)
        for c_ in bb:
            if bb[c_]["n_pairs"]:
                boot[c_].append(bb[c_]["kl"])
    out["reversals"] = {}
    for c_ in a:
        out["reversals"][c_] = {"n_pairs": a[c_]["n_pairs"], "kl": a[c_]["kl"], "tv": a[c_]["tv"], "dnll": b[c_]["kl"],
                                "dnll_ci": [float(np.percentile(boot[c_], 2.5)), float(np.percentile(boot[c_], 97.5))]}
        print(f"  reversals {c_:22s} KL {100*a[c_]['kl']:5.1f}%  dNLL {100*b[c_]['kl']:5.1f}% "
              f"[{100*out['reversals'][c_]['dnll_ci'][0]:.1f}, {100*out['reversals'][c_]['dnll_ci'][1]:.1f}]  TV {100*a[c_]['tv']:5.1f}%")
    # modelo nao visto, constante por corpus (como cmd_lookup)
    W = [r for r in P if 1e-3 < r["kl"] < 0.25]
    err = defaultdict(list)
    for m in sorted({r["model"] for r in W}):
        tr = [r for r in W if r["model"] != m]; te = [r for r in W if r["model"] == m]
        kc = {c: np.median([r["flip"] / math.sqrt(r["dnll"]) for r in tr if r["corpus"] == c]) for c in {r["corpus"] for r in tr}}
        lc = {c: np.median([r["flip"] / r["dnll"] for r in tr if r["corpus"] == c]) for c in kc}
        for r in te:
            if r["corpus"] in kc:
                err["sqrt_dnll_corpus"].append(abs(kc[r["corpus"]] * math.sqrt(r["dnll"]) - r["flip"]) / r["flip"])
                err["dnll_corpus"].append(abs(lc[r["corpus"]] * r["dnll"] - r["flip"]) / r["flip"])
    out["unseen_model"] = {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "n": len(v)} for k, v in err.items()}
    for k, v in out["unseen_model"].items():
        print(f"  unseen model, per-corpus constant, {k:17s} median {100*v['median']:5.1f}%  p90 {100*v['p90']:5.1f}%")
    _write("ppl", out)


# ---------------------------------------------------------------- multi
def cmd_multi(args) -> None:
    """Aplica os criterios L1-L5 do teste multilingue (results/multilingual_predictions.json), como registrados."""
    reg = json.loads(Path(args.registration).read_text())
    body = {k: v for k, v in reg.items() if k not in ("sha256_of_body", "sha256_method", "registered_at")}
    import hashlib
    ok_hash = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest() == reg["sha256_of_body"]
    print(f"registration hash {'OK' if ok_hash else 'MISMATCH'} ({reg['sha256_of_body'][:16]}, {reg['registered_at']})")
    from glod.paths import ref_slug
    pts: dict = {}
    excluded = []
    for m in reg["models"]:
        for c in reg["corpora"]:
            rs = ref_slug(m, corpus=c, fp32=True)
            d = ROOT / rs / rs
            if not (d / "bf16.pt").exists():
                excluded.append(f"{rs}: no reference"); continue
            ref = _load(d / "bf16.pt")
            for cfg in reg["configs_simulated"]:
                f = d / f"{cfg}.pt"
                if not f.exists():
                    excluded.append(f"{rs}/{cfg}: missing"); continue
                r = _load(f)
                kl, tv = r["kl"].double().mean().item(), r["tv"].double().mean().item()
                if not (math.isfinite(kl) and math.isfinite(tv)):
                    excluded.append(f"{rs}/{cfg}: non-finite"); continue
                fl = (r["top1"] != ref["top1"]).double().mean().item()
                pts.setdefault((m, c), {})[cfg] = {"flip": fl, "kl": kl, "tv": tv}
    res = {"hash_ok": ok_hash, "excluded": excluded, "refs": {}, "models": {}}
    for (m, c), P in sorted(pts.items()):
        s = [v for v in P.values() if 1e-3 < v["kl"] < 2 and v["flip"] > 0]
        expo = float(np.polyfit(np.log([v["kl"] for v in s]), np.log([v["flip"] for v in s]), 1)[0]) if len(s) >= 8 else None
        ratios = [v["flip"] / v["tv"] for v in P.values() if v["tv"] > 0]
        win = [v["flip"] / math.sqrt(v["kl"]) for v in P.values() if KAPPA_WIN[0] < v["kl"] < KAPPA_WIN[1]]
        rr = {"n": len(P), "exponent": expo, "median_flips_over_tv": float(np.median(ratios)),
              "frac_in_band": float(np.mean([0.89 <= x <= 1.29 for x in ratios])),
              "kappa": float(np.median(win)) if win else None,
              "L1": (expo is not None and 0.459 <= expo <= 0.578) if expo is not None else None,
              "L2": 0.99 <= float(np.median(ratios)) <= 1.25,
              "L3": float(np.mean([0.89 <= x <= 1.29 for x in ratios])) >= 0.90}
        res["refs"][f"{m}|{c}"] = rr
        print(f"{m.split('/')[-1][:22]:22s} {c:8s} n={rr['n']:2d} exp {expo if expo is None else round(expo,3)} "
              f"flips/TV {rr['median_flips_over_tv']:.3f} in-band {100*rr['frac_in_band']:3.0f}% kappa "
              f"{rr['kappa'] if rr['kappa'] is None else round(rr['kappa'],3)} | L1 {rr['L1']} L2 {rr['L2']} L3 {rr['L3']}")
    for m in reg["models"]:
        langs = [c for c in reg["corpora"] if (m, c) in pts]
        e = {"KL": [], "TV": []}
        for A in langs:
            for B in langs:
                if A == B:
                    continue
                PA, PB = pts[(m, A)], pts[(m, B)]
                kA = np.median([v["flip"] / math.sqrt(v["kl"]) for v in PA.values() if v["kl"] > 0])
                tA = np.median([v["flip"] / v["tv"] for v in PA.values() if v["tv"] > 0])
                for v in PB.values():
                    if v["flip"] > 0:
                        e["KL"].append(abs(kA * math.sqrt(v["kl"]) - v["flip"]) / v["flip"])
                        e["TV"].append(abs(tA * v["tv"] - v["flip"]) / v["flip"])
        if not e["TV"]:
            continue
        mk, mt = float(np.median(e["KL"])), float(np.median(e["TV"]))
        rat = [res["refs"][f"{m}|{c}"]["median_flips_over_tv"] for c in langs]
        kap = [res["refs"][f"{m}|{c}"]["kappa"] for c in langs if res["refs"][f"{m}|{c}"]["kappa"]]
        sp_t = max(rat) / min(rat); sp_k = max(kap) / min(kap) if len(kap) > 1 else float("nan")
        res["models"][m] = {"languages": langs, "L4_err_tv": mt, "L4_err_kl": mk, "L4": mt < mk and mt <= 0.10,
                            "spread_flips_over_tv": sp_t, "spread_kappa": sp_k, "L5": sp_t < sp_k}
        print(f"{m}: L4 TV {100*mt:.1f}% vs KL {100*mk:.1f}% -> {res['models'][m]['L4']}; "
              f"L5 spread TV {sp_t:.2f}x vs kappa {sp_k:.2f}x -> {res['models'][m]['L5']}")
    for crit in ("L1", "L2", "L3"):
        v = [r[crit] for r in res["refs"].values() if r[crit] is not None]
        print(f"{crit}: {sum(v)}/{len(v)} references")
    for crit in ("L4", "L5"):
        v = [r[crit] for r in res["models"].values()]
        print(f"{crit}: {sum(v)}/{len(v)} models")
    print(f"excluded: {len(excluded)}", excluded[:10])
    _write("multi", res)


# ------------------------------------------------------------ efficiency
def _seq_index(corpus_path: Path, n: int) -> torch.Tensor | None:
    c = json.loads(corpus_path.read_text())
    L = torch.tensor([len(g) for g in c["gen_ids"]])
    if int(L.sum()) != n:
        return None
    return torch.repeat_interleave(torch.arange(len(L)), L)


def cmd_efficiency(args) -> None:
    """Estimar a taxa de flips de uma referencia inteira a partir de um subconjunto de sequencias:
    contando flips no subconjunto, ou tomando a TV media do subconjunto (sem constante ajustada)."""
    rng = np.random.default_rng(0)
    ns = [2, 4, 8, 16, 32, 64, 128]
    acc = {n: {"flip": [], "tv": []} for n in ns}
    n_cfg = 0
    refs = sorted(d.name for d in ROOT.iterdir() if d.name.endswith("__fp32") and (d / d.name / "bf16.pt").exists())
    for rs in refs:
        base = rs[: -len("__fp32")]
        cp = ROOT / "corpora" / f"{base}.json"
        if not cp.exists():
            continue
        ref = _load(ROOT / rs / rs / "bf16.pt")
        seq = _seq_index(cp, len(ref["top1"]))
        if seq is None:
            continue
        S = int(seq.max()) + 1
        lens = torch.bincount(seq, minlength=S).double().numpy()
        for f in sorted((ROOT / rs / rs).glob("*.pt")):
            if f.stem == "bf16":
                continue
            c = _load(f)
            kl = c["kl"].double()
            if not (1e-3 < kl.mean().item() < 0.25):
                continue
            fl = (c["top1"] != ref["top1"]).double()
            tv = c["tv"].double()
            fs = torch.zeros(S, dtype=torch.double).index_add_(0, seq, fl).numpy()
            ts = torch.zeros(S, dtype=torch.double).index_add_(0, seq, tv).numpy()
            F = fs.sum() / lens.sum()
            if F <= 0:
                continue
            n_cfg += 1
            for n in ns:
                if n >= S:
                    continue
                idx = np.stack([rng.choice(S, n, replace=False) for _ in range(args.draws)])
                Lsum = lens[idx].sum(1)
                e_f = fs[idx].sum(1) / Lsum
                e_t = ts[idx].sum(1) / Lsum
                acc[n]["flip"].append(float(np.median(np.abs(e_f - F)) / F))
                acc[n]["tv"].append(float(np.median(np.abs(e_t - F)) / F))
    out = {"n_configs": n_cfg, "n_refs": len(refs), "draws": args.draws, "by_n_seq": {}}
    print(f"{n_cfg} configuracoes (1e-3 < KL < 0.25), {len(refs)} referencias fp32")
    for n in ns:
        if not acc[n]["flip"]:
            continue
        f_, t_ = np.median(acc[n]["flip"]), np.median(acc[n]["tv"])
        out["by_n_seq"][n] = {"flip_count_med_rel_err": float(f_), "tv_med_rel_err": float(t_)}
        print(f"  {n:4d} seqs: erro relativo mediano  contagem {100*f_:5.1f}%   TV {100*t_:5.1f}%")
    _write("efficiency", out)


# ---------------------------------------------------------------- stage 3
def cmd_stage3(args) -> None:
    """Respostas finais alteradas em geracao livre (GSM8K, closedloop.json) contra estatisticas teacher-forced."""
    from scipy.optimize import minimize_scalar
    from scipy.stats import spearmanr

    cl = json.loads((AN / "closedloop.json").read_text())["gsm8k"]
    rows = []
    for r in cl:
        rs = r["model"]
        corpus = json.loads((ROOT / "corpora" / f"{rs}.json").read_text())
        mask = torch.tensor([rec["source"] == "gsm8k" for rec, g in zip(corpus["records"], corpus["gen_ids"]) for _ in g])
        c = _load(ROOT / rs / rs / f"{r['config']}.pt")
        rows.append({**r, "tv_gsm": c["tv"][mask].double().mean().item()})
    models = sorted({r["model"] for r in rows})
    y = np.array([r["answer_changed"] for r in rows])
    out = {"n_pairs": len(rows), "n_models": len(models),
           "answer_changed_range": [float(y.min()), float(y.max())]}
    # quanto de mudanca de resposta a taxas pequenas de flips
    small = [r for r in rows if r["flip_gsm"] < 0.02]
    out["small_flip"] = {"n": len(small),
                         "flip_median": float(np.median([r["flip_gsm"] for r in small])) if small else None,
                         "answer_changed_median": float(np.median([r["answer_changed"] for r in small])) if small else None}
    preds = {}
    for name, x_of in (("flip", lambda r: r["flip_gsm"]), ("tv", lambda r: r["tv_gsm"]),
                       ("sqrt_kl", lambda r: math.sqrt(r["kl_gsm"]))):
        rho = spearmanr([x_of(r) for r in rows], y).statistic
        within = [spearmanr([x_of(r) for r in rows if r["model"] == m],
                            [r["answer_changed"] for r in rows if r["model"] == m]).statistic for m in models]
        # 1 - exp(-lambda * L * x), lambda ajustado deixando um modelo de fora
        err = []
        for m in models:
            tr = [r for r in rows if r["model"] != m]
            f = lambda lam: sum((1 - math.exp(-lam * r["L"] * x_of(r)) - r["answer_changed"]) ** 2 for r in tr)
            lam = minimize_scalar(f, bounds=(1e-5, 10), method="bounded").x
            err += [abs(1 - math.exp(-lam * r["L"] * x_of(r)) - r["answer_changed"]) for r in rows if r["model"] == m]
        # uma calibracao por modelo: lambda ajustado nas outras configuracoes do mesmo modelo
        err_w = []
        for m in models:
            rm = [r for r in rows if r["model"] == m]
            for i, r0 in enumerate(rm):
                tr = rm[:i] + rm[i + 1:]
                f = lambda lam: sum((1 - math.exp(-lam * r["L"] * x_of(r)) - r["answer_changed"]) ** 2 for r in tr)
                lam = minimize_scalar(f, bounds=(1e-5, 10), method="bounded").x
                err_w.append(abs(1 - math.exp(-lam * r0["L"] * x_of(r0)) - r0["answer_changed"]))
        preds[name] = {"spearman_pooled": float(rho), "spearman_within_model_median": float(np.median(within)),
                       "lomo_mae_points": float(100 * np.mean(err)),
                       "within_model_loco_mae_points": float(100 * np.mean(err_w))}
        print(f"          within-model leave-one-config-out MAE {100*np.mean(err_w):.1f} pts")
        print(f"{name:8s}: Spearman pooled {rho:.3f}, within-model median {np.median(within):.3f}; "
              f"LOMO MAE {100*np.mean(err):.1f} pts")
    out["predictors"] = preds
    dacc = np.array([r["d_acc"] for r in rows])
    out["d_acc_vs_answer_changed_spearman"] = float(spearmanr(y, dacc).statistic)
    print(f"small flips (<2%): n={len(small)}, median flip {100*out['small_flip']['flip_median']:.2f}%, "
          f"median answers changed {100*out['small_flip']['answer_changed_median']:.1f}%")
    print(f"answers changed vs accuracy change: Spearman {out['d_acc_vs_answer_changed_spearman']:.3f}")
    _write("stage3", out)


# ------------------------------------------------------------------- fp8
def _padded_rows(corpus_path: Path, batch_size: int) -> tuple[list[int], list[bool]]:
    """Replica a ordem e o padding a esquerda de score_fidelity: quais linhas receberam padding."""
    c = json.loads(corpus_path.read_text())
    P = [len(p) for p in c["prompt_ids"]]
    L = [len(g) for g in c["gen_ids"]]
    order = sorted(range(len(L)), key=lambda i: P[i] + L[i])
    padded = [False] * len(L)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        w = max(P[i] + L[i] - 1 for i in idx)
        for i in idx:
            padded[i] = (P[i] + L[i] - 1) < w
    return L, padded


def cmd_fp8(args) -> None:
    """Diagnostico do FP8 (teste in the wild): os valores nao finitos coincidem com as linhas com padding?
    E, post hoc, flips/TV nas sequencias sem padding."""
    out = {"refs": {}}
    tot = {"pad": 0, "pad_bad": 0, "nopad": 0, "nopad_bad": 0}
    ratios = []
    for d in sorted(ROOT.iterdir()):
        f = d / d.name / "fp8.pt"
        if not f.exists():
            continue
        base = d.name[: -len("__fp32")] if d.name.endswith("__fp32") else d.name
        L, padded = _padded_rows(ROOT / "corpora" / f"{base}.json", args.batch_size)
        r = _load(f)
        ref = _load(d / d.name / "bf16.pt")
        off = np.concatenate([[0], np.cumsum(L)])
        bad_rows = [not bool(torch.isfinite(r["kl"][off[i]:off[i + 1]]).all()) for i in range(len(L))]
        for p_, b_ in zip(padded, bad_rows):
            tot["pad" if p_ else "nopad"] += 1
            tot["pad_bad" if p_ else "nopad_bad"] += int(b_)
        ok = torch.isfinite(r["kl"]) & torch.isfinite(r["tv"])
        fl = (r["top1"] != ref["top1"])[ok].double().mean().item()
        tv = r["tv"][ok].double().mean().item()
        out["refs"][d.name] = {"n_ok_tokens": int(ok.sum()), "flip": fl, "tv": tv, "flips_over_tv": fl / tv,
                               "kl": r["kl"][ok].double().mean().item()}
        ratios.append(fl / tv)
        print(f"{d.name:48s} ok {int(ok.sum()):6d} flips/TV {fl/tv:.3f}")
    out["rows"] = tot
    out["ratio_range"] = [float(min(ratios)), float(max(ratios))]
    out["in_band_0.89_1.29"] = int(sum(0.89 <= x <= 1.29 for x in ratios))
    print(f"padded rows non-finite {tot['pad_bad']}/{tot['pad']}; unpadded {tot['nopad_bad']}/{tot['nopad']}; "
          f"flips/TV {min(ratios):.3f}-{max(ratios):.3f}, in band {out['in_band_0.89_1.29']}/{len(ratios)}")
    _write("fp8", out)


# ---------------------------------------------------------------- changes
SIM = ["u8", "u6", "u5", "u4", "kv4", "kv3", "mag20", "g4", "gptq4", "awq4", "sgpt50", "wanda50"]


def cmd_changes(args) -> None:
    """Aplica os criterios G1-G3, F1-F3, U1-U3 (results/model_changes_predictions.json), como registrados."""
    import hashlib
    import os
    from glod.paths import ref_slug
    reg = json.loads(Path(args.registration).read_text())
    body = {k: v for k, v in reg.items() if k not in ("sha256_of_body", "sha256_method", "registered_at")}
    ok_hash = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest() == reg["sha256_of_body"]
    print(f"registration hash {'OK' if ok_hash else 'MISMATCH'} ({reg['sha256_of_body'][:16]}, {reg['registered_at']})")
    fid = Path(os.environ.get("FID", f"/local/{os.environ.get('USER')}/ews_results/fid"))
    kinds = {"lora@": "lora", "gguf@": "gguf", "ckpt@": "update"}
    pts, refinfo, excluded = [], {}, []
    for m in reg["models"]:
        for c in reg["corpora"]:
            rs = ref_slug(m, corpus=c, fp32=True)
            ref = _load(fid / rs / rs / "bf16.pt")
            sim = []
            for cfg in SIM:
                r = _load(fid / rs / rs / f"{cfg}.pt")
                sim.append({"flip": (r["top1"] != ref["top1"]).double().mean().item(),
                            "kl": r["kl"].double().mean().item(), "tv": r["tv"].double().mean().item()})
            s = [v for v in sim if 1e-3 < v["kl"] < 2 and v["flip"] > 0]
            a, b = np.polyfit(np.log([v["kl"] for v in s]), np.log([v["flip"] for v in s]), 1)
            win = [v["flip"] / v["tv"] for v in sim if KAPPA_WIN[0] < v["kl"] < KAPPA_WIN[1]]
            refinfo[(m, c)] = {"a": float(a), "b": float(b), "win_ratio": float(np.median(win)) if win else float(np.median([v["flip"] / v["tv"] for v in sim]))}
            d = ROOT / rs / rs
            for f in sorted(d.glob("*@*.pt")):
                cfg = f.stem.replace("--", "/")
                kind = next((k for p_, k in kinds.items() if cfg.startswith(p_)), None)
                if kind is None:
                    continue
                r = _load(f)
                kl, tv = r["kl"].double().mean().item(), r["tv"].double().mean().item()
                fl = (r["top1"] != ref["top1"]).double().mean().item()
                if not (math.isfinite(kl) and math.isfinite(tv)):
                    excluded.append(f"{rs}/{cfg}: non-finite"); continue
                if kl == 0 and fl == 0:
                    excluded.append(f"{rs}/{cfg}: identical to the reference"); continue
                pts.append({"model": m, "corpus": c, "kind": kind, "config": cfg, "flip": fl, "kl": kl, "tv": tv,
                            "ratio": fl / tv if tv > 0 else float("nan"),
                            "dev_kl_curve": fl / math.exp(b + a * math.log(kl)) if kl > 0 else float("nan")})
    res = {"hash_ok": ok_hash, "excluded": excluded, "points": pts, "refs": {}, "criteria": {}}
    band = lambda x: 0.89 <= x <= 1.29
    for (m, c), info in refinfo.items():
        rr = {}
        for kind, (c1, c2, c3) in {"gguf": ("G1", "G2", "G3"), "lora": ("F1", "F2", "F3")}.items():
            P = [p_ for p_ in pts if p_["model"] == m and p_["corpus"] == c and p_["kind"] == kind and p_["kl"] <= 2]
            if not P:
                continue
            inb = float(np.mean([band(p_["ratio"]) for p_ in P if p_["kl"] > 1e-3] or [float("nan")]))
            med = float(np.median([p_["ratio"] for p_ in P]))
            dev = [p_["dev_kl_curve"] for p_ in P if 1e-3 < p_["kl"] < 2]
            mdev = float(np.median(dev)) if dev else None
            rr[kind] = {"n": len(P), "frac_in_band": inb, "median_ratio": med, "median_dev_kl_curve": mdev,
                        c1: inb >= 0.90, c2: 0.99 <= med <= 1.25, c3: (mdev is not None and 0.90 <= mdev <= 1.10)}
        res["refs"][f"{m}|{c}"] = rr
        print(f"{m.split('/')[-1][:24]:24s} {c:12s} " + " | ".join(
            f"{k}: n={v['n']} in-band {100*v['frac_in_band']:.0f}% med {v['median_ratio']:.3f} dev {v['median_dev_kl_curve'] if v['median_dev_kl_curve'] is None else round(v['median_dev_kl_curve'],3)}"
            for k, v in rr.items()))
    for kind, crits in {"gguf": ("G1", "G2", "G3"), "lora": ("F1", "F2", "F3")}.items():
        for cr in crits:
            v = [r[kind][cr] for r in res["refs"].values() if kind in r]
            res["criteria"][cr] = {"passed": int(sum(v)), "of": len(v)}
    cells = []
    for p_ in pts:
        if p_["kind"] != "update":
            continue
        w = refinfo[(p_["model"], p_["corpus"])]["win_ratio"]
        ok = band(p_["ratio"]) if p_["kl"] <= 0.25 else abs(p_["ratio"] / w - 1) <= 0.25
        cells.append(ok)
        print(f"update {p_['config']:42s} {p_['corpus']:12s} KL {p_['kl']:.3f} TV {p_['tv']:.3f} flips {p_['flip']:.3f} ratio {p_['ratio']:.3f} -> {ok}")
    res["criteria"]["U1"] = {"passed": int(sum(cells)), "of": len(cells), "pass": bool(cells) and float(np.mean(cells)) >= 0.90}
    Q = [p_ for p_ in pts if p_["flip"] > 0]
    wrong = {"tv": 0, "kl": 0}; n = 0
    for i in range(len(Q)):
        for j in range(i + 1, len(Q)):
            A, B = Q[i], Q[j]
            if max(A["flip"], B["flip"]) / min(A["flip"], B["flip"]) < 1.10:
                continue
            n += 1
            s_ = np.sign(A["flip"] - B["flip"])
            wrong["tv"] += np.sign(A["tv"] - B["tv"]) != s_
            wrong["kl"] += np.sign(A["kl"] - B["kl"]) != s_
    res["criteria"]["U2"] = {"pairs": n, "tv_misordered": wrong["tv"] / max(n, 1), "kl_misordered": wrong["kl"] / max(n, 1),
                             "pass": wrong["tv"] < wrong["kl"]}
    e = [abs(p_["tv"] - p_["flip"]) / p_["flip"] for p_ in pts if p_["kl"] <= 2 and p_["flip"] > 0]
    res["criteria"]["U3"] = {"median_abs_err": float(np.median(e)) if e else None, "n": len(e),
                             "pass": bool(e) and float(np.median(e)) <= 0.10}
    for kind in ("gguf", "lora", "update"):
        P = [p_ for p_ in pts if p_["kind"] == kind]
        if P:
            res[f"summary_{kind}"] = {"n": len(P), "median_ratio": float(np.median([p_["ratio"] for p_ in P])),
                                      "ratio_range": [float(min(p_["ratio"] for p_ in P)), float(max(p_["ratio"] for p_ in P))],
                                      "kl_range": [float(min(p_["kl"] for p_ in P)), float(max(p_["kl"] for p_ in P))],
                                      "median_dev_kl_curve": float(np.nanmedian([p_["dev_kl_curve"] for p_ in P]))}
    print(json.dumps(res["criteria"], indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    for kind in ("gguf", "lora", "update"):
        if f"summary_{kind}" in res:
            print(kind, json.dumps(res[f"summary_{kind}"], default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    if excluded:
        print("excluded:", excluded)
    _write("changes", res)



# ---------------------------------------------------------------- GGUF under llama.cpp kernels
def cmd_tasks(args) -> None:
    """Aplica T1-T4 (results/task_stage3_predictions.json): geracao livre em MMLU-en e MBPP contra
    flips/TV/KL teacher-forced das referencias publicadas do mesmo modelo e corpus."""
    import hashlib
    from scipy.optimize import minimize_scalar
    from scipy.stats import spearmanr
    reg = json.loads(Path(args.registration).read_text())
    body = {k: v for k, v in reg.items() if k not in ("sha256_of_body", "sha256_method", "registered_at")}
    ok_hash = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest() == reg["sha256_of_body"]
    print(f"registration hash {'OK' if ok_hash else 'MISMATCH'} ({reg['sha256_of_body'][:16]}, {reg['registered_at']})")
    out = {"hash_ok": ok_hash, "tasks": {}}
    for task, spec in reg["tasks"].items():
        tf_root = Path(spec["tf_root"].replace("$USER", Path.home().name))
        rows, excluded = [], []
        for m in spec["models"]:
            short = m.split("/")[-1]
            ref_name = f"{short}__{spec['tf_corpus']}"
            gdir = ROOT / "closedloop" / short
            base_f = gdir / f"{task}_bf16.json"
            ref_f = tf_root / ref_name / ref_name / "bf16.pt"
            corpus_f = tf_root / "corpora" / f"{ref_name}.json"
            if not (base_f.exists() and ref_f.exists() and corpus_f.exists()):
                excluded.append({"model": m, "why": "missing dense generation or reference"}); continue
            base = json.loads(base_f.read_text())
            ref = _load(ref_f)
            L = float(np.mean([len(g) for g in json.loads(corpus_f.read_text())["gen_ids"]]))
            for cfg in reg["configs"]:
                f, tf = gdir / f"{task}_{cfg}.json", tf_root / ref_name / ref_name / f"{cfg}.pt"
                if not (f.exists() and tf.exists()):
                    excluded.append({"model": m, "config": cfg, "why": "missing generation or teacher-forced score"}); continue
                j, c = json.loads(f.read_text()), _load(tf)
                changed = float(np.mean([a["answer"] != b["answer"] for a, b in zip(j["rows"], base["rows"])]))
                outcome = float(np.mean([a["correct"] != b["correct"] for a, b in zip(j["rows"], base["rows"])]))
                rows.append({"model": short, "config": cfg, "L": L,
                             "flip": (c["top1"] != ref["top1"]).double().mean().item(),
                             "tv": c["tv"].double().mean().item(), "kl": c["kl"].double().mean().item(),
                             "acc": j["acc"], "acc_dense": base["acc"], "d_acc": j["acc"] - base["acc"],
                             "answer_changed": changed, "outcome_changed": outcome})
        res = {"n_pairs": len(rows), "n_models": len({r["model"] for r in rows}), "excluded": excluded, "rows": rows}
        if len(rows) < 10:
            out["tasks"][task] = res; continue
        models = sorted({r["model"] for r in rows})
        y = np.array([r["answer_changed"] for r in rows])
        X = {"flip": lambda r: r["flip"], "tv": lambda r: r["tv"], "sqrt_kl": lambda r: math.sqrt(r["kl"])}
        pred = {}
        for name, x_of in X.items():
            rho = float(spearmanr([x_of(r) for r in rows], y).statistic)
            err_w = []
            for m in models:
                rm = [r for r in rows if r["model"] == m]
                for i, r0 in enumerate(rm):
                    tr = rm[:i] + rm[i + 1:]
                    fobj = lambda lam: sum((1 - math.exp(-lam * r["L"] * x_of(r)) - r["answer_changed"]) ** 2 for r in tr)
                    lam = minimize_scalar(fobj, bounds=(1e-5, 10), method="bounded").x
                    err_w.append(abs(1 - math.exp(-lam * r0["L"] * x_of(r0)) - r0["answer_changed"]))
            pred[name] = {"spearman_pooled": rho, "within_model_loco_mae_points": float(100 * np.mean(err_w))}
        small = [r["answer_changed"] for r in rows if r["flip"] < reg["small_flip_threshold"]]
        rho_acc = float(spearmanr(y, [r["d_acc"] for r in rows]).statistic)
        crit = {
            "T1": pred["flip"]["spearman_pooled"] > pred["sqrt_kl"]["spearman_pooled"]
                  and pred["tv"]["spearman_pooled"] > pred["sqrt_kl"]["spearman_pooled"],
            "T2": pred["flip"]["within_model_loco_mae_points"] < pred["sqrt_kl"]["within_model_loco_mae_points"]
                  and pred["tv"]["within_model_loco_mae_points"] < pred["sqrt_kl"]["within_model_loco_mae_points"],
            "T3": (float(np.median(small)) >= reg["small_flip_min_changed"]) if len(small) >= reg["small_flip_min_pairs"] else None,
            "T4": rho_acc < 0,
        }
        res.update({"predictors": pred, "small_flip": {"n": len(small), "answer_changed_median": float(np.median(small)) if small else None},
                    "spearman_changed_vs_d_acc": rho_acc, "criteria": crit})
        out["tasks"][task] = res
        print(f"[{task}] n={len(rows)} ({res['n_models']} models) excluded={len(excluded)}")
        for k_, v in pred.items():
            print(f"   {k_:8s} Spearman {v['spearman_pooled']:.3f}  within-model MAE {v['within_model_loco_mae_points']:.1f} pts")
        print(f"   small flips: n={len(small)} median changed {100*res['small_flip']['answer_changed_median'] if small else float('nan'):.1f}% | "
              f"changed vs d_acc Spearman {rho_acc:.3f} | criteria {crit}")
    _write("tasks", out)


def cmd_kernels(args) -> None:
    """Aplica K1-K4 (results/gguf_kernels_predictions.json), como registrados."""
    import hashlib
    reg = json.loads(Path(args.registration).read_text())
    body = {k: v for k, v in reg.items() if k not in ("sha256_of_body", "sha256_method", "registered_at")}
    ok_hash = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest() == reg["sha256_of_body"]
    print(f"registration hash {'OK' if ok_hash else 'MISMATCH'} ({reg['sha256_of_body'][:16]}, {reg['registered_at']})")
    deq = {}
    for q in json.loads(Path(args.dequantized).read_text())["points"]:
        if q["kind"] == "gguf":
            deq[(q["model"], q["corpus"], q["config"].rsplit("/", 1)[1])] = q
    band, med_band, rel = (0.89, 1.29), (0.99, 1.25), (0.90, 1.10)
    inside = lambda x, b: b[0] <= x <= b[1]
    rows, floor, excluded, crit = [], [], [], {k: {"passed": 0, "of": 0} for k in ("K1", "K2", "K3", "K4")}
    per_ref = {}
    for m, files in reg["files"].items():
        short = m.split("/")[-1]
        for c in reg["corpora"]:
            d = ROOT / "llamacpp" / f"{short}__{c}"
            fl = d / "dense-BF16.json"
            if fl.exists():
                floor.append(json.loads(fl.read_text()))
            pts = []
            for g in files:
                fn_ = g.rsplit("/", 1)[1]
                f = d / f"{fn_[:-5]}.json"
                if not f.exists():
                    excluded.append({"model": m, "corpus": c, "file": fn_, "why": "missing (failed to load or run)"})
                    continue
                r = json.loads(f.read_text())
                if not r["finite"]:
                    excluded.append({"model": m, "corpus": c, "file": fn_, "why": "non-finite"})
                    continue
                q = deq.get((m, c, fn_))
                r.update(ratio=r["flip"] / r["tv"],
                         deq_flip=q["flip"] if q else None, deq_ratio=q["ratio"] if q else None,
                         deq_kl=q["kl"] if q else None)
                rows.append(r)
                pts.append(r)
            win = [r for r in pts if 1e-3 < r["kl"] <= 2]
            if not win:
                continue
            k1 = np.mean([inside(r["ratio"], band) for r in win]) >= 0.9
            k2 = inside(float(np.median([r["ratio"] for r in win])), med_band)
            pair = [r for r in win if r["deq_flip"]]
            k3 = inside(float(np.median([r["flip"] / r["deq_flip"] for r in pair])), rel) if pair else None
            k4 = inside(float(np.median([r["ratio"] / r["deq_ratio"] for r in pair])), rel) if pair else None
            per_ref[f"{short}|{c}"] = {
                "n": len(win), "median_ratio": float(np.median([r["ratio"] for r in win])),
                "in_band": f"{sum(inside(r['ratio'], band) for r in win)}/{len(win)}",
                "median_flip_kernel_over_deq": float(np.median([r["flip"] / r["deq_flip"] for r in pair])) if pair else None,
                "median_ratio_kernel_over_deq": float(np.median([r["ratio"] / r["deq_ratio"] for r in pair])) if pair else None,
                "K1": bool(k1), "K2": bool(k2), "K3": k3, "K4": k4}
            for k, v in (("K1", k1), ("K2", k2), ("K3", k3), ("K4", k4)):
                if v is not None:
                    crit[k]["of"] += 1
                    crit[k]["passed"] += int(bool(v))
            print(f"{short:26s} {c:13s} n={len(win)} med ratio {per_ref[f'{short}|{c}']['median_ratio']:.3f} "
                  f"band {per_ref[f'{short}|{c}']['in_band']} flips k/deq {per_ref[f'{short}|{c}']['median_flip_kernel_over_deq']} "
                  f"ratio k/deq {per_ref[f'{short}|{c}']['median_ratio_kernel_over_deq']}")
    allw = [r for r in rows if 1e-3 < r["kl"] <= 2]
    summary = {"n": len(allw), "median_ratio": float(np.median([r["ratio"] for r in allw])) if allw else None,
               "median_flip_kernel_over_deq": float(np.median([r["flip"] / r["deq_flip"] for r in allw if r["deq_flip"]])) if allw else None,
               "median_ratio_kernel_over_deq": float(np.median([r["ratio"] / r["deq_ratio"] for r in allw if r["deq_ratio"]])) if allw else None,
               "floor_flip_range": [min(f["flip"] for f in floor), max(f["flip"] for f in floor)] if floor else None,
               "floor_kl_range": [min(f["kl"] for f in floor), max(f["kl"] for f in floor)] if floor else None}
    print(json.dumps(crit)); print(json.dumps(summary))
    _write("kernels", {"hash_ok": ok_hash, "criteria": crit, "summary": summary, "per_reference": per_ref,
                       "rows": rows, "dense_floor": floor, "excluded": excluded})

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    k = sp.add_parser("kappa"); k.add_argument("--csv", default="data/measurements.csv"); k.set_defaults(fn=cmd_kappa)
    e = sp.add_parser("efficiency"); e.add_argument("--draws", type=int, default=400); e.set_defaults(fn=cmd_efficiency)
    s = sp.add_parser("stage3"); s.set_defaults(fn=cmd_stage3)
    pp = sp.add_parser("ppl"); pp.add_argument("--csv", default="data/measurements.csv"); pp.add_argument("--boot", type=int, default=300); pp.set_defaults(fn=cmd_ppl)
    mu = sp.add_parser("multi"); mu.add_argument("--registration", default="results/multilingual_predictions.json"); mu.set_defaults(fn=cmd_multi)
    lk = sp.add_parser("lookup"); lk.add_argument("--csv", default="data/measurements.csv"); lk.set_defaults(fn=cmd_lookup)
    tk = sp.add_parser("tasks"); tk.add_argument("--registration", default="results/task_stage3_predictions.json"); tk.set_defaults(fn=cmd_tasks)
    kn = sp.add_parser("kernels"); kn.add_argument("--registration", default="results/gguf_kernels_predictions.json"); kn.add_argument("--dequantized", default="results/model_changes_outcomes.json"); kn.set_defaults(fn=cmd_kernels)
    ch = sp.add_parser("changes"); ch.add_argument("--registration", default="results/model_changes_predictions.json"); ch.set_defaults(fn=cmd_changes)
    f = sp.add_parser("fp8"); f.add_argument("--batch-size", type=int, default=8); f.set_defaults(fn=cmd_fp8)
    a = p.parse_args(argv)
    a.fn(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
