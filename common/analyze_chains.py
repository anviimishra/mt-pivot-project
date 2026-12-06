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

Everything goes to outputs/comparison/ (see write_tables() and the plot_* functions):
  report.txt                 this printout
  summary_by_pivots.csv      mean / relative score per pivot count, CIs, step significance, slope
  final_scores_all.csv       final BLEU/chrF/COMET of every chain, every system (+ relative to direct)
  hop_scores_all.csv         every hop of every chain, in-chain vs clean-input score
  system_comparison.csv      (2 systems) B minus A, absolute and relative, per metric and pivot count
  overview.png               absolute + relative score vs pivots, all systems, BLEU/chrF/COMET
  per_chain.png              final score of every chain, all systems side by side
  input_penalty.png          clean-input minus in-chain score by hop position
  by_source_<system>.png     per-source-language lines for each system
"""
import csv, json, re, sys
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

    print("\n4. Input penalty: same model on clean FLORES+ input minus on the previous hop's output\n"
          "   (COMET penalty also includes drift from the original source; see pivot_eval.py)")
    hops = [h for h in R["hop_scores"] if h["hop"] >= 2]
    for k in sorted({h["hop"] for h in hops}):
        hk = [h for h in hops if h["hop"] == k]
        for m in METRICS:
            v = [h[f"input_penalty_{m}"] for h in hk if h.get(f"input_penalty_{m}") is not None]
            if v:
                f = ".4f" if m == "comet" else ".2f"
                print(f"  hop {k} ({len(hk)} hops): {LABEL[m]:5s} penalty mean {np.mean(v):+{f}}  "
                      f"(min {min(v):+{f}}, max {max(v):+{f}})")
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




# ---------------------------------------------------------------- tables
def _q(a):
    return round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)


def _write(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def write_tables(systems, out):
    summ = []
    for R, S in systems:
        for m in S["abs"]:
            for p in S["pivots"]:
                a, r = S["abs"][m][p], S["rel"][m][p]
                row = {"system": R["system"], "metric": LABEL[m], "pivots": p,
                       "mean": round(a.mean(), 4), "ci_lo": _q(a)[0], "ci_hi": _q(a)[1],
                       "rel_to_direct": round(r.mean(), 4), "rel_ci_lo": _q(r)[0], "rel_ci_hi": _q(r)[1],
                       "diff_vs_prev": "", "diff_ci_lo": "", "diff_ci_hi": "", "diff_p": ""}
                if p - 1 in S["abs"][m]:
                    d = a - S["abs"][m][p - 1]
                    row.update(diff_vs_prev=round(d.mean(), 4), diff_ci_lo=_q(d)[0], diff_ci_hi=_q(d)[1],
                               diff_p=round(pval(d), 4))
                summ.append(row)
            sl = S["slope"][m]
            summ.append({"system": R["system"], "metric": LABEL[m], "pivots": "slope/pivot",
                         "mean": round(sl.mean(), 4), "ci_lo": _q(sl)[0], "ci_hi": _q(sl)[1],
                         "rel_to_direct": "", "rel_ci_lo": "", "rel_ci_hi": "",
                         "diff_vs_prev": "", "diff_ci_lo": "", "diff_ci_hi": "", "diff_p": round(pval(sl), 4)})
    _write(out / "summary_by_pivots.csv", summ)
    _write(out / "final_scores_all.csv", [{"system": R["system"], **r} for R, _ in systems for r in R["final_scores"]])
    _write(out / "hop_scores_all.csv", [{"system": R["system"], **r} for R, _ in systems for r in R["hop_scores"]])
    if len(systems) == 2:
        (RA, A), (RB, B_) = systems
        rows = []
        for m in A["abs"]:
            if m not in B_["abs"]:
                continue
            for p in A["pivots"]:
                da, dr = B_["abs"][m][p] - A["abs"][m][p], B_["rel"][m][p] - A["rel"][m][p]
                rows.append({"metric": LABEL[m], "pivots": p, "A": RA["system"], "B": RB["system"],
                             "A_mean": round(A["abs"][m][p].mean(), 4), "B_mean": round(B_["abs"][m][p].mean(), 4),
                             "abs_diff_B_minus_A": round(da.mean(), 4), "abs_ci_lo": _q(da)[0],
                             "abs_ci_hi": _q(da)[1], "abs_p": round(pval(da), 4),
                             "A_rel": round(A["rel"][m][p].mean(), 4), "B_rel": round(B_["rel"][m][p].mean(), 4),
                             "rel_diff_B_minus_A": round(dr.mean(), 4) if p else "",
                             "rel_ci_lo": _q(dr)[0] if p else "", "rel_ci_hi": _q(dr)[1] if p else "",
                             "rel_p": round(pval(dr), 4) if p else ""})
        _write(out / "system_comparison.csv", rows)


# ---------------------------------------------------------------- plots
SYS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # categorical slots 1-4, fixed order
SRC_COLORS = {"fr": "#2a78d6", "es": "#eb6834", "de": "#1baf7a"}
SRC_MARKERS = {"fr": "o", "es": "s", "de": "^"}
SRC_NAMES = {"fr": "French", "es": "Spanish", "de": "German"}
SYS_MARKERS = ["o", "s", "^", "D"]
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3de"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                         "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb"})
    return plt


def _style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def plot_overview(systems, out_png):
    """Row 1: absolute score; row 2: relative to direct. One column per metric. 95% CI bands."""
    plt = _plt()
    ms = [m for m in METRICS if all(m in S["abs"] for _, S in systems)]
    fig, axes = plt.subplots(2, len(ms), figsize=(4.2 * len(ms), 6.6), dpi=200, squeeze=False)
    for col, m in enumerate(ms):
        for row, kind in enumerate(("abs", "rel")):
            ax = axes[row, col]
            for k, (R, S) in enumerate(systems):
                xs = S["pivots"]
                mean = [S[kind][m][p].mean() for p in xs]
                lo = [np.percentile(S[kind][m][p], 2.5) for p in xs]
                hi = [np.percentile(S[kind][m][p], 97.5) for p in xs]
                ax.fill_between(xs, lo, hi, color=SYS_COLORS[k], alpha=0.15, lw=0)
                ax.plot(xs, mean, color=SYS_COLORS[k], lw=2, marker=SYS_MARKERS[k], ms=7,
                        markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=R["system"])
                f = "{:.3f}" if (m == "comet" or kind == "rel") else "{:.1f}"
                for x, y in ((xs[0], mean[0]), (xs[-1], mean[-1])):     # label ends only
                    if kind == "rel" and x == 0:
                        continue
                    ax.annotate(f.format(y), (x, y), xytext=(6, 0), textcoords="offset points",
                                va="center", fontsize=7, color=INK)
            if kind == "rel":
                ax.axhline(1, color=MUTED, lw=0.8, ls=":")
            ax.set_xticks(xs)
            ax.set_xticklabels([f"{x}\n({'direct' if x == 0 else f'{x + 1} hops'})" for x in xs])
            ax.set_xlim(xs[0] - 0.2, xs[-1] + 0.45)
            ax.set_title(f"{LABEL[m]} — {'mean final score' if kind == 'abs' else 'relative to direct'}",
                         loc="left", fontsize=9)
            if col == 0:
                ax.set_ylabel("Score vs. English reference" if kind == "abs" else "Chain score / direct score")
            if row == 1:
                ax.set_xlabel("Number of pivot languages")
            _style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.suptitle("Pivot chains to English, FLORES+ devtest — mean over chains, shaded: 95% bootstrap CI",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig)
    print("saved", out_png)


def plot_per_chain(systems, out_png):
    """Dot plot: every chain's final score, one dot per system, chains grouped by pivot count."""
    plt = _plt()
    ms = [m for m in METRICS if all(r.get(m) is not None for R, _ in systems for r in R["final_scores"])]
    chains = [r["chain"] for r in systems[0][0]["final_scores"]]
    piv = {r["chain"]: r["pivots"] for r in systems[0][0]["final_scores"]}
    ypos, y = {}, 0
    for c in chains:
        if ypos and piv[c] != piv[prev]:
            y += 0.8                                         # gap between pivot groups
        ypos[c], prev = y, c
        y += 1
    fig, axes = plt.subplots(1, len(ms), figsize=(4.0 * len(ms), 0.32 * y + 1.4), dpi=200, sharey=True)
    for ax, m in zip(np.atleast_1d(axes), ms):
        off = np.linspace(-0.15, 0.15, len(systems)) if len(systems) > 1 else [0]
        for k, (R, _) in enumerate(systems):
            sc = {r["chain"]: r[m] for r in R["final_scores"]}
            ax.scatter([sc[c] for c in chains], [ypos[c] + off[k] for c in chains], s=30,
                       color=SYS_COLORS[k], marker=SYS_MARKERS[k], edgecolors="#fcfcfb", linewidths=1,
                       label=R["system"], zorder=3)
        ax.set_title(f"{LABEL[m]} (final English output)", loc="left", fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0)
    a0 = np.atleast_1d(axes)[0]
    a0.set_yticks([ypos[c] for c in chains]); a0.set_yticklabels(chains, fontfamily="monospace")
    a0.invert_yaxis()
    a0.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=len(systems))
    fig.suptitle("Final score of every chain (groups: 0, 1, 2 pivots)", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig)
    print("saved", out_png)


def plot_input_penalty(systems, out_png):
    """Mean (clean-input score − in-chain score) per hop position >= 2, per system and metric."""
    plt = _plt()
    ms = [m for m in METRICS if all(h.get(f"input_penalty_{m}") is not None
                                    for R, _ in systems for h in R["hop_scores"])]
    hops = sorted({h["hop"] for R, _ in systems for h in R["hop_scores"] if h["hop"] >= 2})
    fig, axes = plt.subplots(1, len(ms), figsize=(4.0 * len(ms), 3.6), dpi=200)
    w = 0.8 / len(systems)
    for ax, m in zip(np.atleast_1d(axes), ms):
        for k, (R, _) in enumerate(systems):
            vals = [np.mean([h[f"input_penalty_{m}"] for h in R["hop_scores"] if h["hop"] == hp]) for hp in hops]
            xs = np.arange(len(hops)) + (k - (len(systems) - 1) / 2) * w
            ax.bar(xs, vals, width=w - 0.04, color=SYS_COLORS[k], label=R["system"], zorder=3)
            for x, v in zip(xs, vals):
                ax.annotate(f"{v:.3f}" if m == "comet" else f"{v:.1f}", (x, v), xytext=(0, 3 if v >= 0 else -9),
                            textcoords="offset points", ha="center", fontsize=7, color=INK)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(range(len(hops))); ax.set_xticklabels([f"hop {h}" for h in hops])
        ax.set_title(f"{LABEL[m]} lost to noisy input", loc="left", fontsize=9)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Clean-input score − in-chain score")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Input penalty: same direction on FLORES+ text vs. on the previous hop's output "
                 "(COMET also includes drift from the source)", x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout(); fig.savefig(out_png); plt.close(fig)
    print("saved", out_png)


def plot_by_source(R, out_png):
    """One line per source language (mean over its chains) + faint dots for individual chains."""
    plt = _plt()
    rows = R["final_scores"]
    ms = [m for m in METRICS if all(r.get(m) is not None for r in rows)]
    xs = sorted({r["pivots"] for r in rows})
    fig, axes = plt.subplots(1, len(ms), figsize=(4.4 * len(ms), 4.0), dpi=200)
    for ax, m in zip(np.atleast_1d(axes), ms):
        ends = []
        for src in SRC_COLORS:
            pts = [r for r in rows if r["source"] == src]
            ax.scatter([r["pivots"] + {"fr": -0.08, "es": 0, "de": 0.08}[src] for r in pts], [r[m] for r in pts],
                       s=22, color=SRC_COLORS[src], alpha=0.35, marker=SRC_MARKERS[src], linewidths=0, zorder=2)
            means = [np.mean([r[m] for r in pts if r["pivots"] == x]) for x in xs]
            ax.plot(xs, means, color=SRC_COLORS[src], lw=2, marker=SRC_MARKERS[src], ms=7,
                    markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=SRC_NAMES[src], zorder=3)
            ends.append([means[-1], SRC_NAMES[src], "normal"])
        overall = [np.mean([r[m] for r in rows if r["pivots"] == x]) for x in xs]
        ax.plot(xs, overall, color=INK, lw=2, ls="--", label="Mean of all chains", zorder=4)
        ends.append([overall[-1], "Mean", "bold"])
        lo, hi = ax.get_ylim(); gap = 0.06 * (hi - lo)
        ends.sort(); c0 = np.mean([e[0] for e in ends])
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        sh = c0 - np.mean([e[0] for e in ends])
        for yv, t, wgt in ends:
            ax.text(xs[-1] + 0.14, yv + sh, t, va="center", fontsize=8, color=INK, fontweight=wgt)
        ax.set_xticks(xs); ax.set_xticklabels([f"{x}\n({'direct' if x == 0 else f'{x + 1} hops'})" for x in xs])
        ax.set_xlim(xs[0] - 0.3, xs[-1] + 0.7)
        ax.set_xlabel("Number of pivot languages"); ax.set_title(LABEL[m], loc="left", fontsize=9)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel("Score vs. English reference")
    np.atleast_1d(axes)[0].legend(title="Source language", frameon=False, fontsize=7, title_fontsize=7,
                                  loc="lower left")
    fig.suptitle(f"Quality vs. number of pivots by source language — {R['system']}",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.text(0.01, 0.01, "Faint points: individual chains. Lines: mean per pivot count.", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(out_png); plt.close(fig)
    print("saved", out_png)


class _Tee:
    def __init__(self, *fs): self.fs = fs
    def write(self, s): [f.write(s) for f in self.fs]
    def flush(self): [f.flush() for f in self.fs]


def main(paths):
    Rs = [load(p) for p in paths]
    N = len(Rs[0]["flores_ids"])
    for R in Rs[1:]:
        if R["flores_ids"] != Rs[0]["flores_ids"]:
            raise SystemExit("Systems were scored on different FLORES+ sentences; comparison is invalid.")
    out = Path(paths[0]).resolve()
    out = (out if out.is_dir() else out.parent).parent / "comparison"
    out.mkdir(exist_ok=True)
    log = open(out / "report.txt", "w", encoding="utf-8")
    stdout, sys.stdout = sys.stdout, _Tee(sys.stdout, log)
    try:
        samples = np.random.default_rng(0).integers(0, N, size=(B, N))   # shared -> paired across systems
        systems = []
        for R in Rs:
            S = summarise(R, samples)
            report(R, S)
            systems.append((R, S))
        if len(systems) == 2:
            compare(systems[0][0], systems[0][1], systems[1][0], systems[1][1])
        print()
        write_tables(systems, out)
        plot_overview(systems, out / "overview.png")
        plot_per_chain(systems, out / "per_chain.png")
        plot_input_penalty(systems, out / "input_penalty.png")
        for R, _ in systems:
            plot_by_source(R, out / f"by_source_{_slug(R['system'])}.png")
        print(f"tables + report.txt in {out}")
    finally:
        sys.stdout = stdout; log.close()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
