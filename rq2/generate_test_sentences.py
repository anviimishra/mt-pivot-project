"""This file generates the test sentances conatining imperfect and preterite from flores+

Writes to outputs/rq2/aspect_verbs.csv: one row per French verb, with its aspect and what the French
reference did.

  aspect   imp = imperfecto (leía, era, estaba leyendo); pfv = pretérito indefinido (leyó, fue).
           Pluperfect (había leído), present perfect (ha leído) and subjunctives are skipped.
  French   imparfait = imp; passé composé / passé simple = pfv; plus-que-parfait skipped.
  strict   one past verb in the French, one in the Spanish reference, same aspect (a sure match).

"""
import csv, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs" / "rq2"
SPLITS = ("dev", "devtest")
FLORES = {"fr": "fra_Latn", "es": "spa_Latn"}
PROCESSORS = "tokenize,mwt,pos,lemma,depparse"
PERFECT_AUX = {"avoir", "être", "haber"}


def feats(w):
    """'Mood=Ind|Tense=Imp' -> {'Mood': 'Ind', 'Tense': 'Imp'}"""
    return dict(kv.split("=", 1) for kv in w.feats.split("|")) if w.feats else {}


def past_verbs(sent):
    """Past verbs in a French or Spanish sentence -> [(first word, last word, 'imp' or 'pfv')].
    imp: imparfait / imperfecto.  pfv: passé simple / indefinido, or a present-tense avoir / être / haber
    + participle (passé composé / perfecto compuesto). Pluperfects are skipped."""
    byid = {w.id: w for w in sent.words}
    out = []
    for w in sent.words:
        f = feats(w)
        head = byid.get(w.head)
        perfect_aux = (w.lemma in PERFECT_AUX and w.deprel.startswith("aux") and w.deprel != "aux:pass"
                       and head is not None and feats(head).get("VerbForm") == "Part")
        if w.upos in ("VERB", "AUX") and f.get("VerbForm") == "Fin" and f.get("Mood") == "Ind":
            if f.get("Tense") in ("Imp", "Past") and not perfect_aux:
                out.append((w, w, "imp" if f["Tense"] == "Imp" else "pfv"))    # lisait, lut / leía, leyó
        elif f.get("VerbForm") == "Part" and f.get("Tense") != "Pres":          # Stanza often leaves Tense off
            auxes = [c for c in sent.words if c.head == w.id and c.deprel.startswith("aux")]
            tense_aux = [a for a in auxes if a.deprel != "aux:pass"]
            if any(feats(a).get("Tense") == "Pres" and feats(a).get("Mood") == "Ind" for a in tense_aux):
                out.append((min(auxes, key=lambda a: a.id), w, "pfv"))         # a lu, est arrivé / ha leído
    return out


def pipeline(lang):
    import stanza
    stanza.download(lang, processors=PROCESSORS, verbose=False)
    return stanza.Pipeline(lang, processors=PROCESSORS, verbose=False)


def parse(pipe, texts, bs=64, label=""):
    out, t0 = [], time.time()
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        try:
            out += pipe.bulk_process(chunk)
        except (AttributeError, TypeError):            # older Stanza without bulk_process
            out += [pipe(t) for t in chunk]
        print(f"  parsed {label} {len(out)}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
    return out


def load_flores_splits():
    from common.pivot_eval import load_env
    from datasets import load_dataset
    load_env()
    rows = []
    for split in SPLITS:
        tab = {l: {r["id"]: r["text"] for r in load_dataset("openlanguagedata/flores_plus", code, split=split)}
               for l, code in FLORES.items()}
        for i in sorted(set(tab["fr"]) & set(tab["es"])):          # align by FLORES id, not row position
            rows.append({"split": split, "id": i, "fr": tab["fr"][i], "es": tab["es"][i]})
    return rows


def scan(force=False):
    path = OUT / "aspect_verbs.csv"
    if path.exists() and not force:
        raise SystemExit("aspect_verbs.csv already exists (maybe with your keep/context marks). "
                         "Rename it, or rerun with --force to overwrite.")
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_flores_splits()
    print(f"{len(rows)} FLORES+ sentences ({', '.join(SPLITS)})")
    fr_docs = parse(pipeline("fr"), [r["fr"] for r in rows], label="fr")
    es_docs = parse(pipeline("es"), [r["es"] for r in rows], label="es")

    verbs = []
    for r, dfr, des in zip(rows, fr_docs, es_docs):
        es_asp = [a for s in des.sentences for _, _, a in past_verbs(s)]
        found = [(si, first, last, a) for si, s in enumerate(dfr.sentences) for first, last, a in past_verbs(s)]
        strict = len(found) == 1 and len(es_asp) == 1 and es_asp[0] == found[0][3]
        for si, first, last, asp in found:
            start, end = first.parent.start_char, last.parent.end_char
            verbs.append({"uid": f"{r['split']}:{r['id']}:{si}:{last.id}", "split": r["split"], "id": r["id"],
                          "verb": r["fr"][start:end], "lemma": last.lemma, "aspect": asp, "strict": strict,
                          "n_fr_past": len(found), "es_ref_aspects": "|".join(es_asp),
                          "tok_start": start, "tok_end": end, "fr": r["fr"], "es_ref": r["es"]})
    if not verbs:
        raise SystemExit("No past-tense verbs found: check that Stanza tagged the text.")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(verbs[0]))
        w.writeheader()
        w.writerows(verbs)

    st = [v for v in verbs if v["strict"]]
    print(f"\nFrench imparfait / passé composé-simple verbs: {len(verbs)}  {dict(Counter(v['aspect'] for v in verbs))}")
    print(f"strict matches with the Spanish reference: {len(st)}  {dict(Counter(v['aspect'] for v in st))}")
    print(f"Saved {path}")


if __name__ == "__main__":
    scan(force="--force" in sys.argv)