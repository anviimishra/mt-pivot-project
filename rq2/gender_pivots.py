"""Does a pivot language with grammatical gender keep a person's gender, and one without it lose it?

Source German (Der Lehrer / Die Lehrerin ...) -> target French, where the noun, article and the
predicate agree (L'enseignante est arrivée / L'enseignant est arrivé). Pivots:

  keep gender:   Spanish (la profesora ... cansada), Italian (la maestra ... stanca),
                 Polish (nauczycielka ... zmęczona)
  lose gender:   English (the teacher), Danish (gender-neutral job titles, no agreement),
                 Finnish (no grammatical gender at all)

OPUS-MT bilingual models, greedy decoding on CPU (same settings as translate_chains.py).
Input: rq2/gender_sentences.csv, a pool of 100 masculine / feminine minimal pairs. N_PAIRS pairs are
drawn with a fixed seed and the same sentences go through every chain:
33 pairs = 66 sentences x 6 pivots = 396 pivot translations, plus the direct baseline.

The French output is labelled with Stanza: gender of the subject noun, its article and the
predicate (adjective / participle) that agrees with it; majority wins. It is also scored with
BLEU, chrF and COMET against fr_ref, a French reference built from the same template
(L'enseignante est arrivée hier.).

Writes outputs/rq2_gender/:
  translations.csv   one row per sentence per chain: German, pivot text, French, label, correct?
  summary.csv        per chain: accuracy (Masc / Fem / all), BLEU, chrF, COMET

    python rq2/gender_pivots.py
"""
import csv, random, sys
from pathlib import Path

import stanza
import torch
from sacrebleu.metrics import BLEU, CHRF
from transformers import MarianMTModel, MarianTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from pivot_eval import comet_scores  # noqa: E402  (same COMET model and settings as RQ1)
OUT = HERE.parent / "outputs" / "rq2_gender"
N_PAIRS = 33          # 66 sentences per chain
SEED = 13
CHAINS = [["de", "fr"],                                    # direct
          ["de", "es", "fr"], ["de", "it", "fr"], ["de", "pl", "fr"],    # keep gender
          ["de", "en", "fr"], ["de", "da", "fr"], ["de", "fi", "fr"]]    # lose gender

nlp_fr = stanza.Pipeline("fr", processors="tokenize,mwt,pos,lemma,depparse", verbose=False)


def label(fr):
    """Fem / Masc / mixed / none, from the subject and what agrees with it."""
    genders = []
    for sent in nlp_fr(fr).sentences:
        words = {w.id: w for w in sent.words}
        g = lambda w: dict(kv.split("=", 1) for kv in w.feats.split("|")).get("Gender") if w.feats else None
        subj = next((w for w in sent.words if w.deprel in ("nsubj", "nsubj:pass")), None)
        if subj is None:                                   # fall back to every gendered word
            genders += [g(w) for w in sent.words if w.upos in ("NOUN", "DET", "ADJ", "VERB")]
            continue
        genders.append(g(subj))
        genders += [g(w) for w in sent.words if w.head == subj.id and w.upos in ("DET", "ADJ")]
        head = words.get(subj.head)
        if head is not None and head.upos in ("ADJ", "VERB"):
            genders.append(g(head))                        # fatiguée / arrivée
    fem, masc = genders.count("Fem"), genders.count("Masc")
    return "Fem" if fem > masc else "Masc" if masc > fem else ("mixed" if fem else "none")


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
    pool = list(csv.DictReader(open(HERE / "gender_sentences.csv", encoding="utf-8")))
    pairs = sorted(random.Random(SEED).sample(sorted({r["pair_id"] for r in pool}), N_PAIRS))
    rows = [r for r in pool if r["pair_id"] in pairs]
    de = [r["de"] for r in rows]
    print(f"{len(rows)} sentences ({N_PAIRS} Masc/Fem pairs) per chain")
    results, summary = [], []
    for chain in CHAINS:
        name = " > ".join(chain)
        print("translating", name)
        texts, steps = de, []
        for src, tgt in zip(chain, chain[1:]):
            texts = translate(texts, src, tgt)
            steps.append(texts)
        pivot = steps[0] if len(chain) == 3 else [""] * len(rows)
        for r, p, fr in zip(rows, pivot, steps[-1]):
            lab = label(fr)
            results.append({"chain": name, "id": r["id"], "pair_id": r["pair_id"], "gold": r["gold"],
                            "de": r["de"], "pivot": p, "fr": fr, "fr_ref": r["fr_ref"],
                            "label": lab, "correct": lab == r["gold"]})
        sub = [x for x in results if x["chain"] == name]
        acc = lambda g: sum(x["correct"] for x in sub if g in (None, x["gold"])) / sum(g in (None, x["gold"]) for x in sub)
        hyps, refs = [x["fr"] for x in sub], [[x["fr_ref"] for x in sub]]
        summary.append({"chain": name, "Masc": round(acc("Masc"), 3), "Fem": round(acc("Fem"), 3),
                        "all": round(acc(None), 3),
                        "no_label": round(sum(x["label"] in ("none", "mixed") for x in sub) / len(sub), 3),
                        "bleu": round(BLEU().corpus_score(hyps, refs).score, 2),
                        "chrf": round(CHRF().corpus_score(hyps, refs).score, 2)})

    print("scoring COMET")
    for x, c in zip(results, comet_scores([(x["de"], x["fr"], x["fr_ref"]) for x in results])):
        x["comet"] = round(c, 4)
    for s in summary:
        sub = [x["comet"] for x in results if x["chain"] == s["chain"]]
        s["comet"] = round(sum(sub) / len(sub), 4)

    OUT.mkdir(parents=True, exist_ok=True)
    for fname, data in (("translations.csv", results), ("summary.csv", summary)):
        with open(OUT / fname, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)

    print(f"\n{'chain':14s} {'Masc':>6s} {'Fem':>6s} {'all':>6s} {'no label':>9s} {'BLEU':>6s} {'chrF':>6s} {'COMET':>6s}")
    for s in summary:
        print(f"{s['chain']:14s} {s['Masc']:>6.0%} {s['Fem']:>6.0%} {s['all']:>6.0%} {s['no_label']:>9.0%}"
              f" {s['bleu']:>6.1f} {s['chrf']:>6.1f} {s['comet']:>6.3f}")
    print(f"\nwrote {OUT / 'translations.csv'} and {OUT / 'summary.csv'}")


if __name__ == "__main__":
    main()
