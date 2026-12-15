#!/usr/bin/env python3
"""Figura 1 do paper (teaser), so a partir de data/measurements.csv (802 configuracoes).

    python3 scripts/make_teaser.py --out ../paper_acl/figs/fig_teaser

(a) flips x TV, linha y = x sem constante; (b) flips x sqrt(KL), cor por corpus;
(c) as duas razoes divididas pela sua mediana global, em eixo linear: a dispersao que o
log-log de (a) e (b) esconde (CV 9,4% para TV, 34% para sqrt(KL)).
"""
from __future__ import annotations

import argparse
import csv
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CORPORA = [("gsm8k", "GSM8K", "#ff9f40"), ("mix", "GSM8K+MMLU-PT", "#3a8fc7"),
           ("mmlu_en", "MMLU-en", "#b07cd8"), ("wikitext", "WikiText (generated)", "#33c3d6"),
           ("wikitext_nat", "WikiText (natural)", "#d9363e")]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/measurements.csv")
    p.add_argument("--out", default="results/figs/fig_teaser")
    a = p.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv))]
    for r in rows:
        for k in ("kl", "flip", "tv"):
            r[k] = float(r[k])
    rows = [r for r in rows if r["flip"] > 0 and r["kl"] > 0 and r["tv"] > 0]
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5})
    fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.05), gridspec_kw={"width_ratios": [1, 1, 0.95]})
    rng = np.random.default_rng(0)
    order = rng.permutation(len(rows))          # sem um corpus cobrindo os outros
    for i in order:
        r = rows[i]
        col = dict((c, k) for c, _, k in CORPORA)[r["corpus"]]
        ax[0].scatter(r["tv"], r["flip"], s=3, color=col, alpha=0.75, lw=0)
        ax[1].scatter(math.sqrt(r["kl"]), r["flip"], s=3, color=col, alpha=0.75, lw=0)
    lo, hi = 2e-3, 0.6
    ax[0].plot([lo, hi], [lo, hi], color="black", lw=1)
    for k in (0, 1):
        ax[k].set_xscale("log"); ax[k].set_yscale("log"); ax[k].grid(alpha=0.3)
    ax[0].set_xlabel("per-token total variation"); ax[0].set_ylabel("flip rate")
    ax[0].set_title(r"(a) flips vs. total variation: $y=x$")
    ax[1].set_xlabel(r"$\sqrt{\mathrm{KL}}$ (per-token KL averaged, then rooted)")
    ax[1].set_title(r"(b) flips vs. $\sqrt{\mathrm{KL}}$: the corpus shifts the line")
    ax[1].sharey(ax[0]); ax[1].tick_params(labelleft=False)
    r_tv = np.array([r["flip"] / r["tv"] for r in rows])
    r_kl = np.array([r["flip"] / math.sqrt(r["kl"]) for r in rows])
    bins = np.linspace(0, 2.6, 53)
    ax[2].hist(r_kl / np.median(r_kl), bins=bins, color="#3a8fc7", alpha=0.55,
               label=r"flips$/\sqrt{\mathrm{KL}}$" + f"  (CV {100*r_kl.std()/r_kl.mean():.0f}%)")
    ax[2].hist(r_tv / np.median(r_tv), bins=bins, color="#d9363e", alpha=0.65,
               label=r"flips$/$TV" + f"  (CV {100*r_tv.std()/r_tv.mean():.1f}%)")
    ax[2].axvline(1, color="black", lw=0.8)
    ax[2].set_xlabel("ratio / its median over all configurations")
    ax[2].set_ylabel("configurations")
    ax[2].set_title("(c) the spread the log axes hide")
    ax[2].legend(frameon=False, fontsize=7, loc="upper right")
    handles = [plt.Line2D([], [], ls="", marker="o", ms=3, color=c, label=l) for _, l, c in CORPORA]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.36, 0.0))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(a.out + ".pdf", bbox_inches="tight")
    fig.savefig(a.out + ".png", bbox_inches="tight", dpi=200)
    print(f"median flips/TV {np.median(r_tv):.3f}; CV TV {100*r_tv.std()/r_tv.mean():.1f}%, "
          f"CV sqrtKL {100*r_kl.std()/r_kl.mean():.1f}%; n={len(rows)}")


if __name__ == "__main__":
    main()
