"""
test how good each model is on its own, without the compounding effect of multiple hops. 
Acts as a baseline for the multi-hop BLEU/chrF scores in chain_quality.csv.
"""
import json, sys
from pathlib import Path
import sacrebleu
from translate_chains import OUT, read_csv, write_csv
from add_chain import translate                      # same models and settings as the chains
from common.pivot_eval import load_env
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FLORES = {"it": "ita_Latn", "pl": "pol_Latn", "de": "deu_Latn", "en": "eng_Latn"}

def score(hyp, ref):
    return round(sacrebleu.corpus_bleu(hyp, [ref]).score, 2), round(sacrebleu.corpus_chrf(hyp, [ref]).score, 2)

def main():
    load_env()
    sents = {}
    for r in read_csv(OUT / "aspect_verbs.csv"):
        if str(r.get("keep", "")).strip() in ("1", "y", "yes"):
            sents.setdefault((r["split"], int(r["id"])), r)
    keys = list(sents)
    fr = [sents[k]["fr"] for k in keys]
    es = [sents[k]["es_ref"] for k in keys]
    raw = json.loads((OUT / "chains_raw.json").read_text(encoding="utf-8"))

    rows = []
    for x, code in FLORES.items():
        tab = {s: {r["id"]: r["text"] for r in load_dataset("openlanguagedata/flores_plus", code, split=s)}
               for s in {k[0] for k in keys}}
        ref_x = [tab[s][i] for s, i in keys]
        print(f"{x}: step 1 (fr > {x}) and step 2 ({x} > es)", flush=True)
        b1, c1 = score(translate(fr, "fr", x), ref_x)
        b2, c2 = score(translate(ref_x, x, "es"), es)
        chain = raw.get(f"fr > {x} > es")
        bc, cc = score([chain[f"{s}:{i}"][-1] for s, i in keys], es) if chain else ("", "")
        rows.append({"pivot": x, "step1_fr_to_x_bleu": b1, "step1_chrf": c1,
                     "step2_x_to_es_bleu": b2, "step2_chrf": c2, "chain_bleu": bc, "chain_chrf": cc})
    write_csv(OUT / "hop_quality.csv", rows)

    print(f"\n{'pivot':6s} {'step 1: fr > X':>18s} {'step 2: X > es (clean)':>24s} {'whole chain':>16s}")
    print(f"{'':6s} {'BLEU':>9s} {'chrF':>8s} {'BLEU':>12s} {'chrF':>11s} {'BLEU':>8s} {'chrF':>7s}")
    for r in rows:
        print(f"{r['pivot']:6s} {r['step1_fr_to_x_bleu']:>9} {r['step1_chrf']:>8} {r['step2_x_to_es_bleu']:>12} "
              f"{r['step2_chrf']:>11} {r['chain_bleu']:>8} {r['chain_chrf']:>7}")
    print(f"\n(direct fr > es, from chain_quality.csv: "
          f"{next((q['bleu'] + ' BLEU / ' + q['chrf'] + ' chrF' for q in read_csv(OUT / 'chain_quality.csv') if q['chain'] == 'fr > es'), 'n/a')})")
    print(f"Saved {OUT / 'hop_quality.csv'}")


if __name__ == "__main__":
    main()