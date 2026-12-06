"""Does a pivot language that has a formal "you" keep formality, and one without it lose it?

Source German (du / Sie) -> target French (tu / vous). Both always write the pronoun, so the French
output can be checked by pronoun alone. Pivots:

  keep formality:   Spanish (tú / usted), Dutch (jij / u), Polish (ty / Pan)
  lose formality:   English (you), Danish (formal "De" is obsolete), Finnish (formal "Te" is rare)

OPUS-MT bilingual models, greedy decoding on CPU (same settings as translate_chains.py).
Input: rq2/formality_sentences.csv, a pool of 198 du / Sie minimal pairs (no sentence starts with
"Sie"). N_PAIRS pairs are drawn from it with a fixed seed, and the same sentences go through every
chain: 33 pairs = 66 sentences x 6 pivots = 396 pivot translations, plus the direct baseline.

Writes outputs/rq2_formality/:
  translations.csv   one row per sentence per chain: German, pivot text, French, label, correct?
  summary.csv        accuracy per chain (formal / informal / all)

    python rq2/formality_pivots.py
"""
import csv, random, re
from pathlib import Path

import torch
from transformers import MarianMTModel, MarianTokenizer

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "rq2_formality"
N_PAIRS = 33          # 66 sentences per chain
SEED = 13
CHAINS = [["de", "fr"],                                    # direct
          ["de", "es", "fr"], ["de", "nl", "fr"], ["de", "pl", "fr"],    # keep formality
          ["de", "en", "fr"], ["de", "da", "fr"], ["de", "fi", "fr"]]    # lose formality

INFORMAL = re.compile(r"\b(tu|te|toi|ton|ta|tes)\b|\bt'", re.IGNORECASE)
FORMAL = re.compile(r"\b(vous|votre|vos)\b", re.IGNORECASE)


def label(fr):
    i, f = bool(INFORMAL.search(fr)), bool(FORMAL.search(fr))
    return "mixed" if i and f else "informal" if i else "formal" if f else "none"


def translate(sents, src, tgt, bs=16):
    name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
    tok = MarianTokenizer.from_pretrained(name)
    model = MarianMTModel.from_pretrained(name).eval()
    out = []
    for i in range(0, len(sents), bs):
        enc = tok(sents[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, num_beams=1)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def main():
    pool = list(csv.DictReader(open(HERE / "formality_sentences.csv", encoding="utf-8")))
    pairs = sorted(random.Random(SEED).sample(sorted({r["pair_id"] for r in pool}), N_PAIRS))
    rows = [r for r in pool if r["pair_id"] in pairs]
    de = [r["de"] for r in rows]
    print(f"{len(rows)} sentences ({N_PAIRS} du/Sie pairs) per chain")
    results, summary = [], []
    for chain in CHAINS:
        name = " > ".join(chain)
        print("translating", name)
        texts = de
        steps = []
        for src, tgt in zip(chain, chain[1:]):
            texts = translate(texts, src, tgt)
            steps.append(texts)
        pivot = steps[0] if len(chain) == 3 else [""] * len(rows)
        for r, p, fr in zip(rows, pivot, steps[-1]):
            lab = label(fr)
            results.append({"chain": name, "id": r["id"], "pair_id": r["pair_id"], "gold": r["gold"],
                            "de": r["de"], "pivot": p, "fr": fr, "label": lab, "correct": lab == r["gold"]})
        sub = [x for x in results if x["chain"] == name]
        acc = lambda g: sum(x["correct"] for x in sub if g in (None, x["gold"])) / sum(g in (None, x["gold"]) for x in sub)
        summary.append({"chain": name, "formal": round(acc("formal"), 3), "informal": round(acc("informal"), 3),
                        "all": round(acc(None), 3),
                        "no_pronoun": round(sum(x["label"] in ("none", "mixed") for x in sub) / len(sub), 3)})

    OUT.mkdir(parents=True, exist_ok=True)
    for fname, data in (("translations.csv", results), ("summary.csv", summary)):
        with open(OUT / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

    print(f"\n{'chain':14s} {'formal':>7s} {'informal':>9s} {'all':>6s} {'no pronoun':>11s}")
    for s in summary:
        print(f"{s['chain']:14s} {s['formal']:>7.0%} {s['informal']:>9.0%} {s['all']:>6.0%} {s['no_pronoun']:>11.0%}")
    print(f"\nwrote {OUT / 'translations.csv'} and {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
