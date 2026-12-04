"""RQ2 step 2: translate your chosen French sentences through every chain and write the grading sheet.

    python rq2/translate_chains.py            (add --force to overwrite an existing grading sheet)

Reads outputs/rq2/aspect_verbs.csv: rows with keep = 1 (and context = y/n).
Writes outputs/rq2/: grading_sheet.csv (you grade), grading_key.csv (hidden: chain per row),
                     chains_raw.json (every step, incl. the pivot text), chain_quality.csv (BLEU/chrF).
"""
import csv, json, random, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "rq2"
SEED = 13
# All chains go French > Spanish; one pivot each, so all the same length.
CHAINS = [["fr", "es"],                                   # direct
          ["fr", "it", "es"], ["fr", "pl", "es"], ["fr", "el", "es"],   # pivot marks aspect
          ["fr", "de", "es"],                             # pivot does not mark aspect
          ["fr", "en", "es"]]                             # pivot marks it only partly


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:      # utf-8-sig: tolerates Excel's BOM
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def translate(sents, src, tgt, bs=16):
    """OPUS-MT, greedy, same settings as RQ1. Returns None if the model doesn't exist."""
    import torch
    from transformers import MarianMTModel, MarianTokenizer
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    name = f"Helsinki-NLP/opus-mt-{src}-{tgt}"
    try:
        tok = MarianTokenizer.from_pretrained(name)
        model = MarianMTModel.from_pretrained(name).to(dev).eval()
    except OSError:
        print(f"  !! {name} not found. Skipping this chain.")
        return None
    out = []
    for i in range(0, len(sents), bs):
        enc = tok(sents[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, num_beams=1)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def main(force=False):
    if (OUT / "grading_sheet.csv").exists() and not force:
        raise SystemExit("grading_sheet.csv already exists (maybe with your grades). Rename it or use --force.")
    rows = [r for r in read_csv(OUT / "aspect_verbs.csv") if str(r.get("keep", "")).strip() in ("1", "y", "yes")]
    if not rows:
        raise SystemExit("No rows with keep = 1 in aspect_verbs.csv.")
    sents = {}                                   # one translation per sentence, even with two kept verbs
    for r in rows:
        sents.setdefault(f"{r['split']}:{r['id']}", r)
    keys = list(sents)
    print(f"{len(rows)} verbs {dict(Counter(r['aspect'] for r in rows))} in {len(keys)} sentences")

    outputs = {}                                 # chain -> {sentence: [es, pivot, fr]}
    for c in CHAINS:
        steps = [[sents[k]["fr"] for k in keys]]
        for s, t in zip(c, c[1:]):
            print(f"  {' > '.join(c)}:  {s} > {t}", flush=True)
            steps.append(translate(steps[-1], s, t))
            if steps[-1] is None:
                break
        if steps[-1] is not None:
            outputs[" > ".join(c)] = {k: [st[i] for st in steps] for i, k in enumerate(keys)}
    (OUT / "chains_raw.json").write_text(json.dumps(outputs, ensure_ascii=False, indent=1), encoding="utf-8")

    import sacrebleu                             # general quality, to compare with the tense results
    refs = [sents[k]["es_ref"] for k in keys]
    quality = [{"chain": ch, "bleu": round(sacrebleu.corpus_bleu([o[k][-1] for k in keys], [refs]).score, 2),
                "chrf": round(sacrebleu.corpus_chrf([o[k][-1] for k in keys], [refs]).score, 2)}
               for ch, o in outputs.items()]
    write_csv(OUT / "chain_quality.csv", quality)
    for q in quality:
        print(f"  {q['chain']:16s} BLEU {q['bleu']:6}  chrF {q['chrf']:6}")

    items = [(r, ch, o[f"{r['split']}:{r['id']}"][-1]) for r in rows for ch, o in outputs.items()]
    random.Random(SEED).shuffle(items)          # blind: chain order hidden
    sheet, key = [], []
    for i, (r, ch, out) in enumerate(items):
        s, e = int(r["tok_start"]), int(r["tok_end"])
        sheet.append({"item": i, "source_fr": f"{r['fr'][:s]}[[{r['fr'][s:e]}]]{r['fr'][e:]}", "verb": r["verb"],
                      "reference_es": r["es_ref"], "translation_es": out, "tense": "", "became": "", "notes": ""})
        key.append({"item": i, "uid": r["uid"], "chain": ch, "aspect": r["aspect"],
                    "context": str(r.get("context", "")).strip().lower()[:1]})
    write_csv(OUT / "grading_sheet.csv", sheet)
    write_csv(OUT / "grading_key.csv", key)
    print(f"\nWrote grading_sheet.csv ({len(sheet)} rows). Fill 'tense' with kept / changed / ?\n"
          "  kept: imparfait -> imperfecto; passé composé/simple -> indefinido or perfecto compuesto\n"
          "If changed, fill 'became' with indef / pc / imp / pres / plusc / cond / other.\n"
          "Don't open grading_key.csv until you're done.")


if __name__ == "__main__":
    main(force="--force" in sys.argv)