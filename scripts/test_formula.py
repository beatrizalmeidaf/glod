#!/usr/bin/env python3
"""Check the paper's two conversions against the measured data, without a GPU.

No value is synthetic. The script reads `data/measurements.csv`, the 802 measured
configurations of the paper (model, corpus, family, configuration, KL, flips, TV),
and compares each prediction with what was observed. Standard library only.

    # total variation as a flip rate, over all 802 configurations (Sec. 4)
    python3 scripts/test_formula.py --ratio

    # one reference: flips predicted by TV (no constant) and by kappa*sqrt(KL)
    python3 scripts/test_formula.py --model gemma-3-4b-it --corpus gsm8k

    # at matched KL, how much does the compressor family still matter? (Sec. 5)
    python3 scripts/test_formula.py --families

    # the 54 available references
    python3 scripts/test_formula.py --list

    # the KL-based prediction for a kappa and a KL you supply
    python3 scripts/test_formula.py --kappa 0.35 --kl 0.10
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

CSV = Path(__file__).resolve().parent.parent / "data" / "measurements.csv"
# window in which kappa is defined in the paper (Eq. 4)
KAPPA_LO, KAPPA_HI = 1e-3, 0.05
RULE = "=" * 72


def load() -> list[dict]:
    if not CSV.exists():
        raise SystemExit(f"cannot find {CSV}")
    with CSV.open() as f:
        return [{**r, "kl": float(r["kl"]), "flip": float(r["flip"]), "tv": float(r["tv"])}
                for r in csv.DictReader(f)]


def kappa_of(rows: list[dict]) -> float | None:
    """Eq. (4): median of flips/sqrt(KL) in the low-divergence window."""
    ks = [r["flip"] / math.sqrt(r["kl"]) for r in rows if KAPPA_LO < r["kl"] < KAPPA_HI]
    return st.median(ks) if ks else None


def fit_loglog(rows: list[dict]) -> tuple[float, float]:
    """Slope and R^2 of the log-log fit, without numpy."""
    xs = [math.log(r["kl"]) for r in rows]
    ys = [math.log(r["flip"]) for r in rows]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    inter = my - slope * mx
    ss_res = sum((y - (inter + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    return slope, 1 - ss_res / ss_tot


def quantile(v: list[float], q: float) -> float:
    s = sorted(v)
    i = q * (len(s) - 1)
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def cv(v: list[float]) -> float:
    return st.pstdev(v) / st.mean(v)


def cmd_ratio(rows) -> int:
    r_tv = [r["flip"] / r["tv"] for r in rows]
    r_kl = [r["flip"] / math.sqrt(r["kl"]) for r in rows]
    print(f"\n{RULE}\n  Total variation as a flip rate ({len(rows)} configurations)\n{RULE}\n")
    print(f"median flips/TV                    : {st.median(r_tv):.3f}")
    print(f"central 95% of configurations      : {quantile(r_tv, 0.025):.2f} -- {quantile(r_tv, 0.975):.2f}")
    print(f"coefficient of variation, flips/TV : {cv(r_tv):.1%}")
    print(f"coefficient of variation, flips/sqrt(KL) : {cv(r_kl):.1%}\n")
    by = defaultdict(list)
    for r in rows:
        by[r["corpus"]].append(r)
    print(f"{'corpus':<14} {'configs':>7} {'flips/TV':>9} {'flips/sqrt(KL)':>15}")
    print("-" * 49)
    for c, rs in sorted(by.items(), key=lambda kv: st.median(r["flip"] / r["tv"] for r in kv[1])):
        print(f"{c:<14} {len(rs):>7} {st.median(r['flip'] / r['tv'] for r in rs):>9.3f} "
              f"{st.median(r['flip'] / math.sqrt(r['kl']) for r in rs):>15.3f}")
    print("\nflips/TV needs no fitted constant and moves little across corpora;")
    print("flips/sqrt(KL) needs a constant that depends on the corpus.\n")
    return 0


def cmd_list(rows) -> None:
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["corpus"])].append(r)
    print(f"\n{len(by)} measured references (model x corpus):\n")
    print(f"{'model':<34} {'corpus':<14} {'configs':>7} {'kappa':>7}")
    print("-" * 66)
    for (m, c), rs in sorted(by.items()):
        k = kappa_of(rs)
        print(f"{m:<34} {c:<14} {len(rs):>7} {k if k is None else round(k, 3):>7}")
    print("\nUse --model <model> --corpus <corpus> to check one of them.\n")


def cmd_reference(rows, model: str, corpus: str) -> int:
    sel = [r for r in rows if r["model"] == model and r["corpus"] == corpus]
    if not sel:
        print(f"\nno measurements for ({model}, {corpus}). Run --list to see what exists.\n")
        return 1
    kappa = kappa_of(sel)
    slope, r2 = fit_loglog(sel)
    print(f"\n{RULE}\n  {model} | corpus {corpus}\n{RULE}")
    print(f"\nmeasured kappa (Eq. 4, window {KAPPA_LO:g} < KL < {KAPPA_HI:g}) : {kappa:.4f}")
    print(f"fitted exponent in log-log                       : {slope:.4f}  (R2 {r2:.4f})")
    print("\nTwo predictions of each configuration's flip rate: TV itself (no constant),")
    print("and kappa*sqrt(KL) (kappa fitted on this reference). Error = (pred - meas) / meas.\n")
    print(f"{'config':<10} {'family':<10} {'KL':>9} {'TV':>8} {'flips':>8} "
          f"{'err TV':>8} {'err KL':>8}")
    print("-" * 66)
    e_tv, e_kl = [], []
    for r in sorted(sel, key=lambda r: r["kl"]):
        etv = (r["tv"] - r["flip"]) / r["flip"]
        ekl = (kappa * math.sqrt(r["kl"]) - r["flip"]) / r["flip"]
        e_tv.append(abs(etv))
        e_kl.append(abs(ekl))
        print(f"{r['config']:<10} {r['family']:<10} {r['kl']:>9.5f} {r['tv']:>8.5f} "
              f"{r['flip']:>8.5f} {etv:>+8.1%} {ekl:>+8.1%}")
    print("-" * 66)
    print(f"median absolute error, all {len(sel)} configurations : "
          f"TV {st.median(e_tv):.1%}, kappa*sqrt(KL) {st.median(e_kl):.1%}")
    print("\nkappa*sqrt(KL) is accurate here because kappa was fitted on this reference;")
    print("it does not transfer to another corpus (try --ratio). TV needs no fit.\n")
    return 0


def cmd_families(rows) -> int:
    """At matched KL, does the compressor family still matter?

    Each reference gets its own power-law fit, and each family's mean deviation
    from it is one observation per reference (the independent unit), as in the paper.
    """
    per_fam = defaultdict(list)
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["corpus"])].append(r)
    for rs in by.values():
        if len(rs) < 8:
            continue
        slope, _ = fit_loglog(rs)
        inter = (sum(math.log(r["flip"]) for r in rs) / len(rs)
                 - slope * sum(math.log(r["kl"]) for r in rs) / len(rs))
        d = defaultdict(list)
        for r in rs:
            d[r["family"]].append(math.log10(r["flip"]) - (inter + slope * math.log(r["kl"])) / math.log(10))
        for f, v in d.items():
            per_fam[f].append(st.mean(v))
    print(f"\n{RULE}\n  At matched KL, how much does the family still matter?\n{RULE}\n")
    print("Multiplicative deviation of the flip rate from the reference's own curve")
    print("(in sample). One observation per reference; Student 95% CI across references.\n")
    print(f"{'family':<14} {'refs':>5} {'flips x':>9} {'95% CI':>18} {'signif.':>8}")
    print("-" * 60)
    worst = 0.0
    nsig = 0
    for f, v in sorted(per_fam.items(), key=lambda kv: st.mean(kv[1])):
        n = len(v)
        if n < 3:
            continue
        m = st.mean(v)
        se = st.stdev(v) / math.sqrt(n)
        # approximate Student t at 97.5%, enough for a demo
        t = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}.get(n, 2.0 + 6.0 / n)
        lo, hi = 10 ** (m - t * se), 10 ** (m + t * se)
        sig = lo > 1 or hi < 1
        nsig += sig
        worst = max(worst, abs(10 ** m - 1))
        print(f"{f:<14} {n:>5} {10 ** m:>9.3f} {f'[{lo:.3f}, {hi:.3f}]':>18} "
              f"{'yes' if sig else '':>8}")
    print("-" * 60)
    print(f"\nLargest deviation: {worst:.1%}. {nsig} families have an interval excluding 1:")
    print("interchangeable within about 5%, not equal. The paper additionally refits each")
    print("curve without the family and clusters by model (its family table).\n")
    return 0


def cmd_predict(kappa: float, kl: float) -> int:
    print(f"\n{RULE}\n  KL-based prediction (no measured data)\n{RULE}\n")
    print(f"kappa : {kappa:.4f}")
    print(f"KL    : {kl:.5f} nats")
    print(f"\nflips = {kappa:.4f} * sqrt({kl:.5f}) = {kappa * math.sqrt(kl):.5f} "
          f"({100 * kappa * math.sqrt(kl):.2f}%)\n")
    if not (KAPPA_LO < kl < KAPPA_HI):
        print(f"WARNING: KL={kl:g} is outside the window {KAPPA_LO:g}-{KAPPA_HI:g} in which kappa")
        print("is defined. The square root holds up to about 0.25 nats and breaks at 2-bit")
        print("weights (Sec. 4, App. B).\n")
    print("kappa is not a constant of the model: it depends on the (model, corpus) pair and")
    print("moves 1.6-2.6x across corpora of one model. Use --list for the measured values.\n")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ratio", action="store_true", help="flips/TV over all configurations")
    p.add_argument("--model", help="measured model (see --list)")
    p.add_argument("--corpus", help="measured corpus (see --list)")
    p.add_argument("--list", action="store_true", help="list the available references")
    p.add_argument("--families", action="store_true",
                   help="deviation of each compressor family at matched KL")
    p.add_argument("--kappa", type=float, help="standalone prediction: kappa")
    p.add_argument("--kl", type=float, help="standalone prediction: KL in nats")
    a = p.parse_args()

    if a.kappa is not None and a.kl is not None:
        return cmd_predict(a.kappa, a.kl)
    rows = load()
    if a.list:
        cmd_list(rows)
        return 0
    if a.families:
        return cmd_families(rows)
    if a.model and a.corpus:
        return cmd_reference(rows, a.model, a.corpus)
    return cmd_ratio(rows)


if __name__ == "__main__":
    raise SystemExit(main())
