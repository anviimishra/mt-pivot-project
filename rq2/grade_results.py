"""
auto-grade the tense with Stanza, then results per chain.
"""
import csv, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path

from generate_test_sentences import pipeline, parse, past_verbs

OUT = Path(__file__).resolve().parents[1] / "outputs" / "rq2"
CHAINS = ["fr > es", "fr > it > es", "fr > pl > es", "fr > el > es", "fr > de > es", "fr > en > es"]
GROUPS = {"imperfect, no context": lambda r: r["aspect"] == "imp" and r["context"] == "n",
          "imperfect, context": lambda r: r["aspect"] == "imp" and r["context"] == "y",
          "imperfect, all": lambda r: r["aspect"] == "imp",
          "preterite, all": lambda r: r["aspect"] == "pfv"}


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def auto_grade(aspect, src_aspects, out_aspects):
    if not out_aspects:
        return "?"
    if len(src_aspects) == 1:
        return "?" if len(set(out_aspects)) > 1 else ("kept" if out_aspects[0] == aspect else "changed")
    if out_aspects.count(aspect) >= src_aspects.count(aspect):
        return "kept"
    return "changed" if aspect not in out_aspects else "?"


def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion k/n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar(b, c):
    """Exact two-sided p-value for b verbs lost vs c gained relative to direct."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def table(rows, field, title):
    print(f"\n=== {title} ===")
    out = []
    for gname, f in GROUPS.items():
        sub = [r for r in rows if f(r) and r[field] in ("kept", "changed", "?")]
        if not sub:
            continue
        print(f"\n  {gname}\n    {'chain':14s} {'kept':>4} {'chg':>4} {'?':>3}  rate  95% CI        vs direct")
        direct = {r["uid"]: r[field] for r in sub if r["chain"] == "fr > es"}
        for ch in CHAINS:
            gs = [r for r in sub if r["chain"] == ch]
            k, c = sum(r[field] == "kept" for r in gs), sum(r[field] == "changed" for r in gs)
            if not k + c:
                continue
            lo, hi = wilson(k, k + c)
            pairs = [(direct.get(r["uid"]), r[field]) for r in gs]
            lost = sum(d == "kept" and x == "changed" for d, x in pairs)
            gained = sum(d == "changed" and x == "kept" for d, x in pairs)
            vs = "" if ch == "fr > es" else f"lost {lost}, gained {gained}, p={mcnemar(lost, gained):.3f}"
            print(f"    {ch:14s} {k:4d} {c:4d} {len(gs) - k - c:3d}  {k / (k + c):.2f}  [{lo:.2f}, {hi:.2f}]  {vs}")
            out.append({"grader": field, "group": gname, "chain": ch, "kept": k, "changed": c,
                        "rate": round(k / (k + c), 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    return out


def chart(res, who):
    import matplotlib.pyplot as plt
    groups = ["imperfect, no context", "imperfect, context", "preterite, all"]
    colors = ["#2a78d6", "#9ec5ef", "#eb6834"]
    chains = [ch for ch in CHAINS if any(r["chain"] == ch for r in res)]     # only chains that ran
    fig, ax = plt.subplots(figsize=(9, 4), dpi=200)
    for j, (g, col) in enumerate(zip(groups, colors)):
        pts = [(i, r) for i, ch in enumerate(chains) for r in res if r["group"] == g and r["chain"] == ch]
        if pts:
            ax.bar([i + (j - 1) * 0.27 for i, _ in pts], [r["rate"] for _, r in pts], 0.27, color=col, label=g,
                   yerr=[[r["rate"] - r["ci_low"] for _, r in pts], [r["ci_high"] - r["rate"] for _, r in pts]],
                   capsize=2, error_kw={"lw": 0.8, "ecolor": "#6b6a64"})
    ax.set_xticks(range(len(chains)))
    ax.set_xticklabels(chains, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Kept rate (95% CI)", fontsize=8)
    ax.set_title(f"Is the French past-tense aspect kept? ({who})", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "kept_rate_by_chain.png")


# Auto-grade the fixed translations from fix_aspect.py the same way as the originals
def grade_fixed(rows, src_aspects, path):
    fixed = json.load(open(path, encoding="utf-8"))
    todo = [r for r in rows if r["uid"].rsplit(":", 2)[0] in fixed.get(r["chain"], {})]
    if not todo:
        print(f"\nNo grading items found in {path}")
        return []
    text = {id(r): fixed[r["chain"]][r["uid"].rsplit(":", 2)[0]] for r in todo}
    uniq = list(dict.fromkeys(text.values()))
    docs = dict(zip(uniq, parse(pipeline("es"), uniq, label="es fixed")))
    for r in todo:
        out = [a for s in docs[text[id(r)]].sentences for _, _, a in past_verbs(s)]
        r["auto_fixed"] = auto_grade(r["aspect"], src_aspects[r["uid"].rsplit(":", 2)[0]], out)
    res = table(todo, "auto_fixed", "AUTO-GRADE AFTER FIX (fix_aspect.py)")
    print("\n  Grade changes (before -> after fix):")
    for ch in CHAINS:
        moves = Counter(f"{r['auto']}->{r['auto_fixed']}" for r in todo
                        if r["chain"] == ch and r["auto"] != r["auto_fixed"])
        if moves:
            print(f"    {ch:14s} {dict(moves)}")
    write_csv(OUT / "auto_grades_fixed.csv",
              [{f: r[f] for f in ("item", "chain", "uid", "aspect", "context", "auto", "auto_fixed")} for r in todo])
    return res


def main():
    key = {k["item"]: k for k in read_csv(OUT / "grading_key.csv")}
    sheet = read_csv(OUT / "grading_sheet.csv")
    if (OUT / "grading_sheet_extra.csv").exists():   # chains added later with add_chain.py
        key.update({k["item"]: k for k in read_csv(OUT / "grading_key_extra.csv")})
        sheet += read_csv(OUT / "grading_sheet_extra.csv")
    src_aspects = defaultdict(list)              # every French past verb per source sentence
    for v in read_csv(OUT / "aspect_verbs.csv"):
        src_aspects[f"{v['split']}:{v['id']}"].append(v["aspect"])

    auto_path = OUT / "auto_grades.csv"          # tagged once per row, then reused
    auto = read_csv(auto_path) if auto_path.exists() else []
    done = {a["item"] for a in auto}
    todo = [r for r in sheet if r["item"] not in done]
    if todo:
        print(f"Auto-grading {len(todo)} new rows with Stanza")
        docs = parse(pipeline("es"), [r["translation_es"] for r in todo], label="es")
        for r, d in zip(todo, docs):
            k = key[r["item"]]
            out = [a for s in d.sentences for _, _, a in past_verbs(s)]
            sent = k["uid"].rsplit(":", 2)[0]
            auto.append({"item": r["item"], "auto_tense": auto_grade(k["aspect"], src_aspects[sent], out),
                         "auto_fr_aspects": "|".join(out)})
        write_csv(auto_path, auto)
    auto = {a["item"]: a["auto_tense"] for a in auto}

    you_map = {"kept": "kept", "k": "kept", "changed": "changed", "c": "changed", "?": "?"}
    rows = [{**key[r["item"]], "you": you_map.get(r["tense"].strip().lower(), ""), "auto": auto[r["item"]],
             "became": r["became"].strip().lower()} for r in sheet]
    repeats = [r for r in rows if r.get("repeat_of")]          # already-graded rows shown again (blinding)
    rows = [r for r in rows if not r.get("repeat_of")]
    graded = sum(r["you"] != "" for r in rows)
    print(f"rows: {len(rows)}   graded by you: {graded}   auto-grade: {dict(Counter(auto[r['item']] for r in rows))}")
    first = {r["item"]: r["you"] for r in rows}
    pairs = [(first.get(r["repeat_of"], ""), r["you"]) for r in repeats]
    pairs = [(a, b) for a, b in pairs if a and b]
    if pairs:
        same = sum(a == b for a, b in pairs)
        print(f"Your consistency on {len(pairs)} rows graded twice: same grade {same}/{len(pairs)} "
              f"({same / len(pairs):.0%})")

    res = []
    if graded:
        res += table(rows, "you", "YOUR GRADES")
        print("\n  What changed imperfects became:")
        for ch in CHAINS:
            b = Counter(r["became"] or "blank" for r in rows if r["chain"] == ch and r["aspect"] == "imp"
                        and r["you"] == "changed")
            if b:
                print(f"    {ch:14s} {dict(b)}")
    res += table(rows, "auto", "AUTO-GRADE (Stanza)")
    if len(sys.argv) > 1:
        res += grade_fixed(rows, src_aspects, Path(sys.argv[1]))

    both = [r for r in rows if r["you"] in ("kept", "changed") and r["auto"] in ("kept", "changed")]
    if both:
        n = len(both)
        po = sum(r["you"] == r["auto"] for r in both) / n
        pa, pb = sum(r["you"] == "kept" for r in both) / n, sum(r["auto"] == "kept" for r in both) / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
        print(f"\nYou vs auto-grade on {n} rows: agreement {po:.2f}, Cohen's kappa {kappa:.2f}  "
              f"(disagreements: {dict(Counter((r['you'], r['auto']) for r in both if r['you'] != r['auto']))})")

    write_csv(OUT / "results.csv", res)
    chart([r for r in res if r["grader"] == ("you" if graded else "auto")],
          "your grades" if graded else "Stanza auto-grade")
    print("\nGeneral quality (from translate_chains.py):")
    for q in read_csv(OUT / "chain_quality.csv"):
        print(f"  {q['chain']:14s} BLEU {q['bleu']:>6}  chrF {q['chrf']:>6}")
    print(f"\nSaved results.csv, auto_grades.csv{', auto_grades_fixed.csv' if len(sys.argv) > 1 else ''} "
          f"and kept_rate_by_chain.png to {OUT}")


if __name__ == "__main__":
    main()