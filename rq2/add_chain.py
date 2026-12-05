"""RQ2 extra: add one more pivot chain without touching your graded sheet.

    python rq2/add_chain.py it            (the pivot's language code; add --force to overwrite)

Translates the same kept sentences through fr > <pivot> > es and writes grading_sheet_extra.csv:
the new chain's rows, plus 40 rows you have already graded, shuffled in. That keeps the grading blind
(you can't tell which rows are the new chain) and shows how consistent your grading is.
The key is grading_key_extra.csv (don't open it). grade_results.py picks both up automatically.
"""
import json, random, sys
from pathlib import Path
import torch
from transformers import MarianMTModel, MarianTokenizer
from translate_chains import OUT, SEED, read_csv, write_csv

MODELS = {("fr", "it"): "Helsinki-NLP/opus-tatoeba-fr-it"}  
N_REPEAT = 0


def translate(sents, src, tgt, bs=16):
    name = MODELS.get((src, tgt), f"Helsinki-NLP/opus-mt-{src}-{tgt}")
    try:
        tok = MarianTokenizer.from_pretrained(name)
        model = MarianMTModel.from_pretrained(name).eval()
    except OSError:
        raise SystemExit(f"{name} not found on Hugging Face.")
    out = []
    for i in range(0, len(sents), bs):
        enc = tok(sents[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, num_beams=1)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out

def main(pivot):
    if (OUT / "grading_sheet_extra.csv").exists() and "--force" not in sys.argv:
        raise SystemExit("grading_sheet_extra.csv already exists (maybe with your grades). Rename it or use --force.")
    rows = [r for r in read_csv(OUT / "aspect_verbs.csv") if str(r.get("keep", "")).strip() in ("1", "y", "yes")]
    sents = {}
    for r in rows:
        sents.setdefault(f"{r['split']}:{r['id']}", r)
    keys = list(sents)

    chain = ["fr", pivot, "es"]
    name = " > ".join(chain)
    steps = [[sents[k]["fr"] for k in keys]]
    for s, t in zip(chain, chain[1:]):
        print(f"  {name}:  {s} > {t}", flush=True)
        steps.append(translate(steps[-1], s, t))
    out = {k: [st[i] for st in steps] for i, k in enumerate(keys)}

    raw_path = OUT / "chains_raw.json"            # add the new chain to the existing raw file
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    raw[name] = out
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    import sacrebleu
    hyp, refs = [out[k][-1] for k in keys], [sents[k]["es_ref"] for k in keys]
    quality = [q for q in read_csv(OUT / "chain_quality.csv") if q["chain"] != name]
    quality.append({"chain": name, "bleu": round(sacrebleu.corpus_bleu(hyp, [refs]).score, 2),
                    "chrf": round(sacrebleu.corpus_chrf(hyp, [refs]).score, 2)})
    write_csv(OUT / "chain_quality.csv", quality)
    print(f"  {name}  BLEU {quality[-1]['bleu']}  chrF {quality[-1]['chrf']}")

    items = []                                    # (sheet row, key row) without item numbers yet
    for r in rows:
        s, e = int(r["tok_start"]), int(r["tok_end"])
        items.append(({"source_fr": f"{r['fr'][:s]}[[{r['fr'][s:e]}]]{r['fr'][e:]}", "verb": r["verb"],
                       "reference_es": r["es_ref"], "translation_es": out[f"{r['split']}:{r['id']}"][-1]},
                      {"uid": r["uid"], "chain": name, "aspect": r["aspect"],
                       "context": str(r.get("context", "")).strip().lower()[:1], "repeat_of": ""}))
    old_key = {k["item"]: k for k in read_csv(OUT / "grading_key.csv")}
    rng = random.Random(SEED)
    for o in rng.sample(read_csv(OUT / "grading_sheet.csv"), N_REPEAT):     # already-graded rows, shuffled in
        k = old_key[o["item"]]
        items.append(({f: o[f] for f in ("source_fr", "verb", "reference_es", "translation_es")},
                      {"uid": k["uid"], "chain": k["chain"], "aspect": k["aspect"], "context": k["context"],
                       "repeat_of": o["item"]}))
    rng.shuffle(items)
    sheet = [{"item": f"x{i}", **s, "tense": "", "became": "", "notes": ""} for i, (s, _) in enumerate(items)]
    key = [{"item": f"x{i}", **k} for i, (_, k) in enumerate(items)]
    write_csv(OUT / "grading_sheet_extra.csv", sheet)
    write_csv(OUT / "grading_key_extra.csv", key)
    print(f"\nWrote grading_sheet_extra.csv ({len(sheet)} rows). Grade it exactly like the first sheet, "
          "then run grade_results.py.")

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "it")