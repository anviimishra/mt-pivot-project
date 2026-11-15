# Analysis of outputs/llm/llm_chain_outputs.json (produced by llm_pivot_chaining.py).
# No API calls: everything is computed from the saved translations and segment scores.
import json, re, statistics as st
from pathlib import Path

import sacrebleu
from sacrebleu.metrics import BLEU, CHRF

ROOT = Path(__file__).resolve().parents[1]
D = json.load(open(ROOT / "outputs" / "llm" / "llm_chain_outputs.json", encoding="utf-8"))
CH = D["chains"]
names = list(CH)
direct, A, B = names[0], names[1], names[2]
final = lambda c: CH[c]["path"][-1]
src = CH[direct]["steps"][CH[direct]["path"][0]]
ref_final = CH[direct]["references"][final(direct)]
N = len(src)
print(f"model={D['model']}  N={N}  temperature_0={D['temperature_0']}\n")


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# 1. Paired bootstrap: are the chains really different from direct? ----------------
section("1. Paired bootstrap resampling vs. direct (1000 samples)")
import random
import numpy as np
hyps = {c: CH[c]["steps"][final(c)] for c in names}
rng = np.random.default_rng(0)
samples = rng.integers(0, N, size=(1000, N))
for mname, metric in (("BLEU", BLEU()), ("chrF", CHRF())):
    # per-sentence sufficient statistics, computed once; resamples just sum rows
    stats = {c: np.array(metric._extract_corpus_statistics(hyps[c], [ref_final])) for c in names}
    score = lambda st_: metric._compute_score_from_stats(list(st_)).score
    base = [score(stats[direct][s].sum(0)) for s in samples]
    for c in names[1:]:
        sys_ = [score(stats[c][s].sum(0)) for s in samples]
        diffs = sorted(x - y for x, y in zip(sys_, base))
        obs = score(stats[c].sum(0)) - score(stats[direct].sum(0))
        p = sum(d >= 0 for d in diffs) / len(diffs) if obs < 0 else sum(d <= 0 for d in diffs) / len(diffs)
        print(f"  {mname:5s} {c:18s} diff vs direct {obs:+6.2f}  95% CI [{diffs[25]:+.2f}, {diffs[974]:+.2f}]  p={p:.3f}")

def paired_bootstrap_mean(a, b, n=1000, seed=0):
    import random
    rng = random.Random(seed); diffs = [x - y for x, y in zip(a, b)]; wins = 0
    for _ in range(n):
        s = [diffs[rng.randrange(len(diffs))] for _ in diffs]
        wins += sum(s) <= 0
    mean = sum(diffs) / len(diffs)
    # one-sided p: share of resamples whose mean diff falls on the other side of zero
    return mean, (1 - wins / n) if mean < 0 else wins / n

com = {c: CH[c]["segment_scores"][final(c)]["comet"] for c in names}
for c in names[1:]:
    d, p = paired_bootstrap_mean(com[c], com[direct])
    print(f"  COMET {c:18s} mean diff vs direct {d:+.4f}  p={p:.3f}")


# 2. Where does the drift happen? Per-hop COMET vs. the ORIGINAL source ------------
section("2. Per-hop COMET (each hop vs original Hindi source + that language's reference)")
for c in names:
    path = CH[c]["path"]
    vals = [st.mean(CH[c]["segment_scores"][l]["comet"]) for l in path[1:]]
    print(f"  {c:18s} " + "  ->  ".join(f"{l} {v:.4f}" for l, v in zip(path[1:], vals)))
bE = CH[B]["segment_scores"]["English"]["comet"]; aE = CH[A]["segment_scores"]["English"]["comet"]
d, p = paired_bootstrap_mean(bE, aE)
print(f"\n  English via French (B) vs English direct from Hindi (A): mean COMET diff {d:+.4f}, p={p:.3f}")
worse = sum(x < y - 0.02 for x, y in zip(bE, aE)); better = sum(x > y + 0.02 for x, y in zip(bE, aE))
print(f"  sentences where B's English is clearly worse (>0.02): {worse}/{N}, clearly better: {better}/{N}")


# 3. How often do sentences actually break? -----------------------------------------
section("3. Distribution of per-sentence change vs direct (final German)")
for c in names[1:]:
    dc = [x - y for x, y in zip(com[c], com[direct])]
    dch = [x - y for x, y in zip(CH[c]["segment_scores"][final(c)]["chrf"], CH[direct]["segment_scores"][final(direct)]["chrf"])]
    print(f"  {c}")
    print(f"    COMET diff: median {st.median(dc):+.4f} | drops >0.05: {sum(x < -0.05 for x in dc)} | "
          f"drops >0.10: {sum(x < -0.10 for x in dc)} | gains >0.05: {sum(x > 0.05 for x in dc)}")
    print(f"    chrF  diff: median {st.median(dch):+.2f} | drops >10: {sum(x < -10 for x in dch)} | gains >10: {sum(x > 10 for x in dch)}")
    print(f"    absolute final COMET < 0.75 (likely broken): {sum(x < 0.75 for x in com[c])}  (direct: {sum(x < 0.75 for x in com[direct])})")


# 4. "Fluent but drifted" vs "reworded but faithful" ---------------------------------
section("4. Surface drift vs meaning drift (chain B vs direct)")
chB = CH[B]["segment_scores"]["German"]["chrf"]; chD = CH[direct]["segment_scores"]["German"]["chrf"]
reworded = [i for i in range(N) if chB[i] - chD[i] < -10 and com[B][i] - com[direct][i] > -0.02]
meaning = [i for i in range(N) if com[B][i] - com[direct][i] < -0.05]
print(f"  reworded but meaning kept (chrF -10 or worse, COMET within 0.02): {len(reworded)}/{N}")
print(f"  meaning drift (COMET drop > 0.05):                                {len(meaning)}/{N}")
try:
    from scipy.stats import spearmanr
    print(f"  Spearman(chrF diff, COMET diff) = {spearmanr([chB[i]-chD[i] for i in range(N)], [com[B][i]-com[direct][i] for i in range(N)]).correlation:.2f}")
except ImportError:
    pass


# 5. Numbers / entities surviving the chain ------------------------------------------
section("5. Number preservation (digits in the Hindi source that survive each hop)")
DEV = str.maketrans("०१२३४५६७८९", "0123456789")
nums = lambda s: re.findall(r"\d+(?:[.,]\d+)*", s.translate(DEV))
norm = lambda x: x.replace(",", "").replace(".", "")
has = [i for i in range(N) if nums(src[i])]
for c in names:
    path = CH[c]["path"]; line = []
    for l in path[1:]:
        out = CH[c]["steps"][l]
        kept = sum(all(norm(n) in {norm(m) for m in nums(out[i])} for n in nums(src[i])) for i in has)
        line.append(f"{l} {kept}/{len(has)}")
    print(f"  {c:18s} " + "  ->  ".join(line))


# 6. Length (omission/addition proxy) and untranslated output ------------------------
section("6. Length ratio vs reference (omissions <1, additions >1) and leftover source script")
for c in names:
    path = CH[c]["path"]; line = []
    for l in path[1:]:
        out, ref = CH[c]["steps"][l], CH[c]["references"][l]
        r = sum(len(o.split()) for o in out) / sum(len(x.split()) for x in ref)
        dev = sum(bool(re.search(r"[ऀ-ॿ]", o)) for o in out)
        line.append(f"{l} {r:.3f}" + (f" ({dev} w/ Devanagari)" if dev else ""))
    print(f"  {c:18s} " + "  ->  ".join(line))


# 7. Worst cases, traced hop by hop ---------------------------------------------------
section("7. The 5 sentences that lost the most COMET in chain B vs direct (traced)")
worst = sorted(range(N), key=lambda i: com[B][i] - com[direct][i])[:5]
for i in worst:
    print(f"\n  [sent {i}]  direct COMET {com[direct][i]:.3f}  ->  B COMET {com[B][i]:.3f}  ({com[B][i]-com[direct][i]:+.3f})")
    print(f"    REF de : {ref_final[i]}")
    print(f"    direct : {CH[direct]['steps']['German'][i]}")
    for l in CH[B]["path"][1:]:
        print(f"    B {l[:2]}   : {CH[B]['steps'][l][i]}")
