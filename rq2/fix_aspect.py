# Second-pass aspect fixer for French -> Spanish pivot chains.
# Usage: python fix_aspect.py                      (demo on one sentence)
#        python fix_aspect.py chains.json [out_dir]
import csv, json, sys, time
from collections import Counter
from pathlib import Path
import torch
from simalign import SentenceAligner

from generate_test_sentences import OUT, feats, load_flores_splits, parse, past_verbs, pipeline

AR = ["aba", "abas", "aba", "ábamos", "abais", "aban"]
ER_IR = ["ía", "ías", "ía", "íamos", "íais", "ían"]
VER = ["veía", "veías", "veía", "veíamos", "veíais", "veían"]
IRREGULAR = {"ser": ["era", "eras", "era", "éramos", "erais", "eran"],
             "ir": ["iba", "ibas", "iba", "íbamos", "ibais", "iban"],
             **{p + "ver": [p + f for f in VER] for p in ("", "pre", "entre")}}

PIPES, DOCS, ALIGNER = {}, {}, None


def pipe(lang):
    if lang not in PIPES:
        PIPES[lang] = pipeline(lang)
    return PIPES[lang]

# Parse many sentences in batches and cache them
def preparse(texts, lang):
    todo = list(dict.fromkeys(t for t in texts if (lang, t) not in DOCS))
    if todo:
        for t, d in zip(todo, parse(pipe(lang), todo, label=lang)):
            DOCS[(lang, t)] = d

def doc_for(text, lang):
    if (lang, text) not in DOCS:
        DOCS[(lang, text)] = pipe(lang)(text)
    return DOCS[(lang, text)]

# SimAlign ArgMax: list of (French word index, Spanish word index)
def align(src_words, tgt_words):
    global ALIGNER
    if ALIGNER is None:
        ALIGNER = SentenceAligner(model="bert", token_type="bpe", matching_methods="a",
                                  device="cuda" if torch.cuda.is_available() else "cpu")
    return ALIGNER.get_word_aligns(src_words, tgt_words)["inter"]

# Past verbs from past_verbs(), plus the word indices SimAlign needs
def verb_units(doc, text):
    words, units = [], []
    for si, sent in enumerate(doc.sentences):
        offset = len(words)
        words += sent.words
        for first, last, asp in past_verbs(sent):
            units.append({"label": asp, "first": first, "last": last, "sent": sent,
                          "idx": set(range(offset + first.id - 1, offset + last.id)),
                          "text": text[first.parent.start_char:last.parent.end_char],
                          "pos": f"{si}:{last.id}"})
    return units, words

# Pair French verbs with Spanish verbs (direct if one each, else SimAlign)
def match_units(fr_units, es_units, fr_words, es_words):
    if len(fr_units) == 1 and len(es_units) == 1:
        return [(fr_units[0], es_units[0], "single")]
    if not fr_units or not es_units:
        return [(f, None, "none") for f in fr_units]
    links = {}
    for i, j in align([w.text for w in fr_words], [w.text for w in es_words]):
        links.setdefault(i, set()).add(j)
    cands = []
    for f in fr_units:
        hit = set().union(*(links.get(i, set()) for i in f["idx"]))
        es_hits = [e for e in es_units if e["idx"] & hit]
        cands.append(es_hits[0] if len(es_hits) == 1 else None)
    claimed = [id(e) for e in cands if e is not None]
    return [(f, e, "simalign") if e is not None and claimed.count(id(e)) == 1 else (f, None, "none")
            for f, e in zip(fr_units, cands)]

def decide(f, e):
    if e is None:
        return "unmatched"
    if e["label"] == f["label"]:
        return "ok"
    return "fix" if f["label"] == "imp" else "flag"

# Conjugate a Spanish lemma in the imperfecto
def imperfecto(lemma, person, number):
    if not lemma or person not in ("1", "2", "3"):
        return None
    lemma = lemma.lower()
    if lemma.endswith("se") and lemma[-4:-2] in ("ar", "er", "ir", "ír"):
        lemma = lemma[:-2]
    k = int(person) - 1 + (3 if number == "Plur" else 0)
    if lemma in IRREGULAR:
        return IRREGULAR[lemma][k]
    if lemma.endswith("ar"):
        return lemma[:-2] + AR[k]
    if lemma[-2:] in ("er", "ir", "ír"):
        return lemma[:-2] + ER_IR[k]
    return None

def span(w):
    tok = w.parent
    return (tok.start_char, tok.end_char) if len(tok.words) == 1 else None

# Build (start, end, new text) for one Spanish verb, or None if not safe
def make_edit(e, es_text):
    fin = e["first"]
    if fin.lemma == "haber":
        nxt = next((w for w in e["sent"].words if w.id == fin.id + 1), None)
        if nxt is None or feats(nxt).get("VerbForm") != "Part":
            return None
        a, b = span(fin), span(nxt)
        if a is None or b is None or es_text[a[1]:b[0]].strip():
            return None
        lemma, s, t = nxt.lemma, a[0], b[1]
    elif fin is e["last"]:
        sp = span(fin)
        if sp is None:
            return None
        lemma, (s, t) = fin.lemma, sp
        if fin.text.lower().startswith("fu") and fin.deprel in ("cop", "aux:pass"):
            lemma = "ser"
    else:
        return None
    f = feats(fin)
    new = imperfecto(lemma, f.get("Person"), f.get("Number"))
    if new is None:
        return None
    if es_text[s:t][:1].isupper():
        new = new[0].upper() + new[1:]
    return s, t, new


# Fix one sentence: returns (fixed Spanish, one log record per French past verb)
def fix_sentence(fr_text, es_text, sid=""):
    fr_units, fr_words = verb_units(doc_for(fr_text, "fr"), fr_text)
    es_units, es_words = verb_units(doc_for(es_text, "es"), es_text)
    edits, records = [], []
    for f, e, how in match_units(fr_units, es_units, fr_words, es_words):
        action = decide(f, e)
        rec = {"uid": f"{sid}:{f['pos']}", "fr_verb": f["text"], "fr_aspect": f["label"],
               "es_before": e["text"] if e else "", "es_aspect": e["label"] if e else "",
               "es_after": "", "action": action, "matched_by": how, "note": ""}
        if action == "fix":
            edit = make_edit(e, es_text)
            if edit is None:
                rec["action"], rec["note"] = "flag", "mismatch but no safe rewrite"
            else:
                edits.append(edit)
                rec["es_after"] = edit[2]
        records.append(rec)
    fixed = es_text
    for s, t, new in sorted(edits, reverse=True):
        fixed = fixed[:s] + new + fixed[t:]
    return fixed, records

# Read {chain: {id: [French, ..., Spanish]}} and keep chains from fr to es
def load_systems(path):
    data = json.load(open(path, encoding="utf-8"))
    systems = {}
    for name, sents in data.items():
        hops = [h.strip() for h in name.split(">")]
        if hops[0] == "fr" and hops[-1] == "es":
            ids = list(sents)
            systems[name] = (ids, [sents[i][0] for i in ids], [sents[i][-1] for i in ids])
    return systems

# FLORES+ French and Spanish reference for the same ids (false-alarm check)
def load_reference(ids):
    try:
        rows = {f"{r['split']}:{r['id']}": r for r in load_flores_splits()}
        return ids, [rows[i]["fr"] for i in ids], [rows[i]["es"] for i in ids]
    except Exception as err:
        print(f"Skipping FLORES reference check ({type(err).__name__}: {err})")
        return None

# Context y/n per French verb uid, from aspect_verbs.csv
def load_context():
    path = OUT / "aspect_verbs.csv"
    if not path.exists():
        print(f"No {path}: context column will be blank")
        return {}
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {r["uid"]: (r.get("context") or "").strip().lower() for r in csv.DictReader(fh)}

# Counts per chain, overall and split by context / no context
def summarise(name, recs, sec):
    rows = []
    for group, keep in (("all", lambda r: True), ("context", lambda r: r["context"] == "y"),
                        ("no context", lambda r: r["context"] == "n")):
        sub = [r for r in recs if keep(r)]
        if not sub:
            continue
        c = Counter(r["action"] for r in sub)
        matched = c["ok"] + c["fix"] + c["flag"]
        rows.append({"system": name, "group": group, "fr_past_verbs": len(sub), "matched": matched,
                     "ok": c["ok"], "fix": c["fix"], "flag": c["flag"], "unmatched": c["unmatched"],
                     "coverage": round(matched / len(sub), 3),
                     "mismatch_rate": round((c["fix"] + c["flag"]) / matched, 3) if matched else None,
                     "sec_per_sent": sec})
    return rows

def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

# Run fix_sentence on every sentence of every chain and save the results
def main(in_path, out_dir):
    systems = load_systems(in_path)
    if not systems:
        sys.exit("No chains starting in fr and ending in es found in " + str(in_path))
    ref = load_reference(next(iter(systems.values()))[0])
    if ref:
        systems["FLORES reference"] = ref
    context = load_context()
    out_dir.mkdir(parents=True, exist_ok=True)

    preparse([s for _, src, _ in systems.values() for s in src], "fr")
    pipe("es")
    align(["un", "test"], ["una", "prueba"])

    log, fixed_all, summary = [], {}, []
    for name, (ids, src, hyp) in systems.items():
        t0 = time.time()
        preparse(hyp, "es")
        fixed_all[name], recs = {}, []
        for sid, fr, es in zip(ids, src, hyp):
            fixed, sent_recs = fix_sentence(fr, es, sid)
            fixed_all[name][sid] = fixed
            recs += [{"system": name, **r, "context": context.get(r["uid"], "")} for r in sent_recs]
        sec = round((time.time() - t0) / max(1, len(src)), 3)
        rows = summarise(name, recs, sec)
        log += recs
        summary += rows
        print(f"  {name:20s} {rows[0] if rows else 'no French past verbs'}")

    with open(out_dir / "fixed_translations.json", "w", encoding="utf-8") as fh:
        json.dump(fixed_all, fh, ensure_ascii=False, indent=1)
    if log:
        write_csv(out_dir / "aspect_log.csv", log)
        write_csv(out_dir / "aspect_summary.csv", summary)
    print(f"Saved to {out_dir}: fixed_translations.json, aspect_log.csv, aspect_summary.csv")


# Show Stanza's verb tags and the fix for one example sentence
def demo():
    fr = ("Quand il est arrivé à Paris en 1850, la ville était déjà célèbre "
          "et attirait des artistes de toute l'Europe.")
    es = "Cuando llegó a París en 1850, la ciudad ya fue famosa y atrajo a artistas de toda Europa."
    for lang, text in (("fr", fr), ("es", es)):
        print(f"\n{lang}: {text}")
        for w in doc_for(text, lang).sentences[0].words:
            if w.upos in ("VERB", "AUX"):
                print(f"  {w.text:10s} {w.upos:5s} {w.lemma:10s} {w.deprel:10s} {w.feats}")
    fixed, recs = fix_sentence(fr, es, "demo")
    print("\nfixed:", fixed)
    for r in recs:
        print(" ", r)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        demo()
    else:
        p = Path(sys.argv[1])
        main(p, Path(sys.argv[2]) if len(sys.argv) > 2 else p.parent / "aspect_fix")