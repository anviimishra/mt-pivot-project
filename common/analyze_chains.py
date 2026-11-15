"""Analyse one or more results.json files written by common/pivot_eval.evaluate().

    python common/analyze_chains.py outputs/rq1_opus                    # RQ1 only
    python common/analyze_chains.py outputs/rq1_opus outputs/rq3_llm    # + RQ3 comparison

Per system (all CIs: 1000 paired bootstrap resamples of the sentences):
  1. mean final score per pivot count, + relative to direct, + slope per pivot
  2. is each extra pivot significant? (1 vs 0 pivots, 2 vs 1)
  3. per chain vs its own direct chain
  4. input penalty: hop on machine-translated input vs the same model on clean input
With two systems (same sentence ids required):
  5. relative degradation of system B minus system A per pivot count (RQ3)
  6. plot: relative score vs pivots for each system (BLEU / chrF / COMET)
"""
import json, sys
from pathlib import Path

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

B = 1000
METRICS = ("bleu", "chrf", "comet")
LABEL = {"bleu": "BLEU", "chrf": "chrF", "comet": "COMET"}


def load(path):
    p = Path(path)
    return json.load(open(p / "results.json" if p.is_dir() else p, encoding="utf-8"))


def ci(a):
    lo, hi = np.percentile(a, [2.5, 97.5])
    return f"[{lo:+.3f}, {hi:+.3f}]" if abs(hi) < 2 else f"[{lo:.2f}, {hi:.2f}]"


def pval(a):
    # two-sided bootstrap p for "difference = 0"
    a = np.asarray(a)
    return min(1.0, 2 * min((a <= 0).mean(), (a >= 0).mean()))


def resample_scores(R, samples):
    """-> {metric: array (B, n_chains)} of final-hop corpus scores on each resample."""
    chains = list(R["chains"])
    refs = R["references"]["en"]
    out = {}
    for m, metric in (("bleu", BLEU()), ("chrf", CHRF())):
        mat = np.zeros((len(samples), len(chains)))
        for j, c in enumerate(chains):
            st = np.array(metric._extract_corpus_statistics(R["chains"][c]["steps"][-1], [refs]))
            for b, s in enumerate(samples):
                mat[b, j] = metric._compute_score_from_stats(list(st[s].sum(0))).score
        out[m] = mat
    com = [R["chains"][c]["segment"][str(len(R["chains"][c]["path"]) - 1)].get("comet") for c in chains]
    if all(x is not None and x[0] is not None for x in com):
        arr = np.array(com)                                        # (chains, N)
        out["comet"] = np.stack([arr[:, s].mean(1) for s in samples])   # (B, chains)
    return out


def summarise(R, samples):
    chains = list(R["chains"])
    path = {c: R["chains"][c]["path"] for c in chains}
    piv = np.array([len(path[c]) - 2 for c in chains])
    direct_of = [chains.index(next(d for d in chains if path[d] == [path[c][0], "en"])) for c in chains]
    S = resample_scores(R, samples)
    out = {"pivots": sorted(set(piv)), "abs": {}, "rel": {}, "slope": {}, "chain": {}}
    for m, mat in S.items():
        rel = mat / mat[:, direct_of]
        out["abs"][m] = {p: mat[:, piv == p].mean(1) for p in out["pivots"]}
        out["rel"][m] = {p: rel[:, piv == p].mean(1) for p in out["pivots"]}
        xs = np.array(out["pivots"], float)
        ys = np.stack([out["abs"][m][p] for p in out["pivots"]], 1)
        out["slope"][m] = ((ys - ys.mean(1, keepdims=True)) * (xs - xs.mean())).sum(1) / ((xs - xs.mean()) ** 2).sum()
        out["chain"][m] = {c: mat[:, j] - mat[:, direct_of[j]] for j, c in enumerate(chains) if piv[j] > 0}
    return out


def report(R, Sm):
    print("=" * 80 + f"\n{R['system']}   (N={R['meta']['n_eval']}, {R['meta']['date']})\n" + "=" * 80)
    print("\n1. Final score per pivot count (mean over chains; 95% CI)")
    for m in Sm["abs"]:
        print(f"  {LABEL[m]}")
        for p in Sm["pivots"]:
            a, r = Sm["abs"][m][p], Sm["rel"][m][p]
            print(f"    {p} pivots: {a.mean():8.3f} {ci(a)}   relative to direct: {r.mean():.3f} {ci(r)}")
        print(f"    slope per extra pivot: {Sm['slope'][m].mean():+.3f} {ci(Sm['slope'][m])}  p={pval(Sm['slope'][m]):.3f}")

    print("\n2. Does each extra pivot matter? (difference in mean score, paired bootstrap)")
    for m in Sm["abs"]:
        for p in Sm["pivots"][1:]:
            d = Sm["abs"][m][p] - Sm["abs"][m][p - 1]
            print(f"  {LABEL[m]:5s} {p} vs {p - 1} pivots: {d.mean():+.3f} {ci(d)}  p={pval(d):.3f}")

    print("\n3. Each chain vs the direct chain from the same source")
    for c in Sm["chain"]["bleu"]:
        parts = [f"{LABEL[m]} {Sm['chain'][m][c].mean():+.2f} (p={pval(Sm['chain'][m][c]):.3f})"
                 if m != "comet" else f"COMET {Sm['chain'][m][c].mean():+.4f} (p={pval(Sm['chain'][m][c]):.3f})"
                 for m in Sm["chain"]]
        print(f"  {c:24s} " + "   ".join(parts))

    print("\n4. Input penalty: same model on clean FLORES+ input minus on the previous hop's output")
    hops = [h for h in R["hop_scores"] if h["hop"] >= 2]
    for k in sorted({h["hop"] for h in hops}):
        hk = [h for h in hops if h["hop"] == k]
        for m in ("bleu", "chrf"):
            v = [h[f"input_penalty_{m}"] for h in hk]
            print(f"  hop {k} ({len(hk)} hops): {LABEL[m]} penalty mean {np.mean(v):+.2f}  "
                  f"(min {min(v):+.2f}, max {max(v):+.2f})")
    worst = sorted(hops, key=lambda h: -h["input_penalty_bleu"])[:3]
    for h in worst:
        print(f"    largest: hop {h['hop']} {h['direction']} in [{h['chain']}]: clean {h['clean_bleu']} -> "
              f"in-chain {h['bleu']} BLEU")


def compare(RA, A, RB, B_):
    print("\n" + "=" * 80 + f"\n5. RQ3: relative degradation, {RB['system']} minus {RA['system']}\n"
          "   (positive = B keeps more of its own direct quality)\n" + "=" * 80)
    for m in A["rel"]:
        if m not in B_["rel"]:
            continue
        for p in A["pivots"][1:]:
            d = B_["rel"][m][p] - A["rel"][m][p]
            print(f"  {LABEL[m]:5s} {p} pivots: A {A['rel'][m][p].mean():.3f}  B {B_['rel'][m][p].mean():.3f}  "
                  f"diff {d.mean():+.3f} {ci(d)}  p={pval(d):.3f}")


def plot(systems, out_png):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print("plot skipped:", e); return
    ms = [m for m in METRICS if all(m in S["rel"] for _, S in systems)]
    fig, axes = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 3.8), dpi=200, sharey=True)
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
    for ax, m in zip(np.atleast_1d(axes), ms):
        for k, (R, S) in enumerate(systems):
            xs = S["pivots"]
            mean = [S["rel"][m][p].mean() for p in xs]
            lo = [np.percentile(S["rel"][m][p], 2.5) for p in xs]
            hi = [np.percentile(S["rel"][m][p], 97.5) for p in xs]
            ax.plot(xs, mean, color=colors[k], lw=2, marker="o", label=R["system"])
            ax.fill_between(xs, lo, hi, color=colors[k], alpha=0.15, lw=0)
        ax.set_title(LABEL[m], loc="left", fontsize=10)
        ax.set_xticks(xs); ax.set_xlabel("Number of pivot languages", fontsize=8)
        ax.axhline(1, color="#aaa", lw=0.8, ls=":")
        ax.grid(axis="y", color="#e4e3de", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Score relative to direct translation", fontsize=8)
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Relative degradation vs. number of pivots (shaded: 95% bootstrap CI)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png)
    print("\nsaved", out_png)


def main(paths):
    Rs = [load(p) for p in paths]
    N = len(Rs[0]["flores_ids"])
    for R in Rs[1:]:
        if R["flores_ids"] != Rs[0]["flores_ids"]:
            raise SystemExit("Systems were scored on different FLORES+ sentences; comparison is invalid.")
    samples = np.random.default_rng(0).integers(0, N, size=(B, N))   # shared -> paired across systems
    systems = []
    for R in Rs:
        S = summarise(R, samples)
        report(R, S)
        systems.append((R, S))
    if len(systems) == 2:
        compare(systems[0][0], systems[0][1], systems[1][0], systems[1][1])
    out = Path(paths[0]).resolve()
    out = (out if out.is_dir() else out.parent).parent / "comparison"
    out.mkdir(exist_ok=True)
    plot(systems, out / ("relative_degradation.png" if len(systems) > 1 else f"relative_{Path(paths[0]).name}.png"))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
