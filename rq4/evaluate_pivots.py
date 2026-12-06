"""RQ4: can a plain-English rewrite carry German gender / formality across an English pivot?

Reads rq4/test_sentences.csv (make it with make_test_sentences.py) and, for each MT system,
runs the same 200 sentences two ways:
  1. plain pivot     De -> En -> Hi
  2. rewrite pivot   De -> En -> (rewrite En using features read from the German) -> Hi
and, for NLLB only, a reference row with no English bottleneck:
  0. direct          De -> Hi  (OPUS-MT has no German->Hindi model)

Systems (both used only as cascades through English):
  opus   Helsinki-NLP/opus-mt-de-en, then Helsinki-NLP/opus-mt-en-hi  (one bilingual model per hop)
  nllb   facebook/nllb-200-distilled-600M for both hops               (one multilingual model)

Rewrites, identical for both systems (checked by hand first):
  gender     Fem       "The teacher ..." -> "The female teacher ..."   (Masc is the default in both)
  formality  informal  "Where do you live?" -> "Hey buddy, where do you live?"
             formal    "Where do you live?" -> "Sir, where do you live?"
             (bare "you": NLLB almost always gives आप, OPUS mixes तुम and आप, so both classes get a cue)
The German features come from rq4/morphology.py (spaCy / regex), not from the gold labels, so
extractor mistakes count against the rewrite. The CSV keeps both so you can see which is which.

Writes outputs/rq4/:
  translations.csv   one row per sentence per system: German, English pivot, rewrite, both Hindi
                     outputs, the label detected in each, and whether it matches the gold label
  summary.csv        accuracy and chrF++ per system / phenomenon / gold class / condition,
                     plus the rewrite-vs-plain McNemar test per system and phenomenon

    python rq4/evaluate_pivots.py                 # both systems
    python rq4/evaluate_pivots.py --systems opus  # just one
"""
import argparse, csv, re, sys
from pathlib import Path

import torch
from sacrebleu.metrics import CHRF
from scipy.stats import binomtest
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, MarianMTModel, MarianTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from morphology import extract_de_formality, extract_de_gender, hi_formality, hi_gender  # noqa: E402

TEST_CSV = HERE / "test_sentences.csv"
OUT_DIR = HERE.parent / "outputs" / "rq4"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
CONDITIONS = ("direct", "plain", "rewrite")      # "direct" only for systems that can do De->Hi
NLLB = "facebook/nllb-200-distilled-600M"
NLLB_CODES = {"de": "deu_Latn", "en": "eng_Latn", "hi": "hin_Deva"}

CUES = {"informal": "Hey buddy, ", "formal": "Sir, "}
# The cue comes out as a leading vocative (दोस्त, / महोदय, / सर, ...). It is stripped before chrF only,
# so the rewrite isn't penalised for words the reference doesn't have; labels use the raw output.
VOCATIVE = re.compile(r"^\s*((हे|है|अरे|ए|हाय)\s*,?\s*)?(दोस्त|यार|भाई|मित्र|महोदय|सर|साहब|श्रीमान)\s*[,!।]\s*")


# ---------------------------------------------------------------- systems
def _generate(model, tok, texts, bs=16, **kw):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=128, num_beams=4, **kw)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def opus_system():
    models = {}
    for pair, name in {("de", "en"): "Helsinki-NLP/opus-mt-de-en", ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi"}.items():
        models[pair] = (MarianMTModel.from_pretrained(name).to(DEVICE).eval(), MarianTokenizer.from_pretrained(name))

    def translate(texts, src, tgt):
        model, tok = models[(src, tgt)]
        return _generate(model, tok, texts)
    return translate


def nllb_system():
    tok = AutoTokenizer.from_pretrained(NLLB)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB).to(DEVICE).eval()

    def translate(texts, src, tgt):
        tok.src_lang = NLLB_CODES[src]
        return _generate(model, tok, texts, forced_bos_token_id=tok.convert_tokens_to_ids(NLLB_CODES[tgt]))
    return translate


SYSTEMS = {"opus": (opus_system, False), "nllb": (nllb_system, True)}   # (factory, can translate De->Hi)


# ---------------------------------------------------------------- rewrite + scoring
def rewrite(en, phenomenon, feature):
    """-> (rewritten English, whether anything was changed)."""
    if phenomenon == "gender" and feature == "Fem":
        new = re.sub(r"\b(The|the|A|a|An|an|My|my)\s+", lambda m: f"{m.group(1)} female ", en, count=1)
        return new, new != en
    if phenomenon == "formality" and feature in CUES:
        keep_case = re.match(r"I\b", en)                      # don't turn "I'll" into "i'll"
        return CUES[feature] + (en if keep_case else en[:1].lower() + en[1:]), True
    return en, False


def label(hi, phenomenon):
    return hi_gender(hi)["label"] if phenomenon == "gender" else hi_formality(hi)


def run_system(system, translate, rows, feats, direct):
    de = [r["de"] for r in rows]
    hyps = {}
    if direct:
        print(f"[{system}] translating direct De->Hi"); hyps["direct"] = translate(de, "de", "hi")
    print(f"[{system}] translating De->En");        en = translate(de, "de", "en")
    print(f"[{system}] translating plain En->Hi");  hyps["plain"] = translate(en, "en", "hi")
    rw = [rewrite(e, r["phenomenon"], f) for e, r, f in zip(en, rows, feats)]
    print(f"[{system}] translating rewrite En->Hi"); hyps["rewrite"] = translate([x for x, _ in rw], "en", "hi")
    conds = [c for c in CONDITIONS if c in hyps]

    print(f"[{system}] scoring outputs (Stanza)")
    out = []
    for i, r in enumerate(rows):
        o = {"system": system, "id": r["id"], "phenomenon": r["phenomenon"], "gold": r["gold"],
             "pair_id": r["pair_id"], "de": r["de"], "hi_ref": r["hi_ref"], "de_feature": feats[i] or "none",
             "en_pivot": en[i], "en_rewrite": rw[i][0], "rewrite_applied": rw[i][1]}
        for c in conds:
            o[f"hi_{c}"] = hyps[c][i]
        for c in conds:
            o[f"label_{c}"] = label(hyps[c][i], r["phenomenon"])
            o[f"ok_{c}"] = o[f"label_{c}"] == r["gold"]
        out.append(o)
    return out


def summarise(system, out_rows):
    chrf = CHRF(word_order=2)
    summary = []
    conds = [c for c in CONDITIONS if f"hi_{c}" in out_rows[0]]
    print(f"\n=== {system} ===")
    print(f"{'phenomenon':10s} {'gold':9s} {'n':>4s}  {'condition':8s} {'accuracy':>9s} {'no label':>9s} {'chrF++':>7s}")
    for ph in ("gender", "formality"):
        golds = sorted({o["gold"] for o in out_rows if o["phenomenon"] == ph}) + ["all"]
        for g in golds:
            sub = [o for o in out_rows if o["phenomenon"] == ph and (g == "all" or o["gold"] == g)]
            for c in conds:
                hyps = [VOCATIVE.sub("", o[f"hi_{c}"]) if c == "rewrite" else o[f"hi_{c}"] for o in sub]
                acc = sum(o[f"ok_{c}"] for o in sub) / len(sub)
                none = sum(o[f"label_{c}"] in ("none", "mixed") for o in sub) / len(sub)
                score = chrf.corpus_score(hyps, [[o["hi_ref"] for o in sub]]).score
                summary.append({"system": system, "phenomenon": ph, "gold": g, "n": len(sub), "condition": c,
                                "accuracy": round(acc, 4), "no_clear_label": round(none, 4),
                                "chrf++": round(score, 2)})
                print(f"{ph:10s} {g:9s} {len(sub):>4d}  {c:8s} {acc:>9.1%} {none:>9.1%} {score:>7.2f}")
            print()

    print("rewrite vs plain pivot (same sentences; McNemar exact test on the flips):")
    for ph in ("gender", "formality"):
        sub = [o for o in out_rows if o["phenomenon"] == ph]
        fixed = sum(o["ok_rewrite"] and not o["ok_plain"] for o in sub)
        broke = sum(o["ok_plain"] and not o["ok_rewrite"] for o in sub)
        p = binomtest(fixed, fixed + broke, 0.5).pvalue if fixed + broke else 1.0
        extractor = sum(o["de_feature"] == o["gold"] for o in sub) / len(sub)
        print(f"  {ph:10s} fixed {fixed:3d}  broke {broke:3d}  p={p:.4f}   "
              f"(German feature extractor right on {extractor:.0%} of sentences)")
        summary.append({"system": system, "phenomenon": ph, "gold": "rewrite_vs_plain", "n": len(sub),
                        "condition": "mcnemar", "accuracy": f"fixed={fixed};broke={broke};p={p:.4g}",
                        "no_clear_label": "", "chrf++": f"extractor_acc={extractor:.4f}"})
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", choices=list(SYSTEMS), default=list(SYSTEMS))
    args = ap.parse_args()
    if not TEST_CSV.exists():
        raise SystemExit(f"{TEST_CSV} not found: run python rq4/make_test_sentences.py first")
    rows = list(csv.DictReader(open(TEST_CSV, encoding="utf-8")))
    print(f"{len(rows)} test sentences from {TEST_CSV.name}  (device: {DEVICE})")
    # German features don't depend on the MT system: extract once.
    feats = [extract_de_gender(r["de"]) if r["phenomenon"] == "gender" else extract_de_formality(r["de"])
             for r in rows]

    all_rows, summary = [], []
    for s in args.systems:
        factory, direct = SYSTEMS[s]
        out = run_system(s, factory(), rows, feats, direct)
        all_rows += out
        summary += summarise(s, out)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Union of columns in a stable order; OPUS rows leave the direct columns empty.
    fields = list(dict.fromkeys(k for r in sorted(all_rows, key=lambda r: -len(r)) for k in r))
    with open(OUT_DIR / "translations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, restval=""); w.writeheader(); w.writerows(all_rows)
    with open(OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print(f"\nwrote {OUT_DIR / 'translations.csv'} and {OUT_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
