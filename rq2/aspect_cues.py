"""
RQ2 step 1: which Spanish past-tense verbs in FLORES+ carry aspect that the context already gives away?
This file finds candidate sentacnces that we can then analyze.
"""
import argparse, csv, json, random, re, sys, time
from collections import Counter
from pathlib import Path
import torch
from transformers import MarianMTModel, MarianTokenizer
import stanza

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "rq2"
VERBS_CSV = OUT / "aspect_verbs.csv"
FLIP_CSV = OUT / "aspect_flip.csv"
HAND_CSV = OUT / "handcheck.csv"
HAND_KEY = OUT / "handcheck_key.csv"

SPLITS = ("dev", "devtest")
FLORES = {"es": "spa_Latn", "fr": "fra_Latn"}
N_HAND = 50
SEED = 13
FLIP_MODEL = "gpt-4o-mini"
MT_MODEL = "Helsinki-NLP/opus-mt-es-fr"
PROCESSORS = "tokenize,mwt,pos,lemma,depparse"

# hand curated list of Spanish Imperfect tene cues. 
IMP_CUES = [
    "siempre", "a menudo", "con frecuencia", "frecuentemente", "normalmente", "generalmente",
    "habitualmente", "usualmente", "por lo general", "a veces", "de vez en cuando", "cada",
    "todos los días", "todas las noches", "todas las semanas", "todos los años", "mientras",
    "en aquella época", "en aquel entonces", "por aquel entonces", "en esa época", "antiguamente",
    "tradicionalmente", "todavía", "aún", "ya no", "de niño", "de niña", "de joven",
    "de pequeño", "de pequeña",
]
# hand curated list of Spanish Perfective cues.
PFV_CUES = [
    "ayer", "anteayer", "anoche", "de repente", "de pronto", "repentinamente", "súbitamente",
    "una vez", "dos veces", "tres veces", "finalmente", "por fin", "al final", "inmediatamente",
    "enseguida", "en seguida", "el año pasado", "la semana pasada", "el mes pasado",
]
# dated or bounded events --> more cues for perfective. (action is completed)
PFV_PATTERNS = [
    r"\bhace (\w+ )?(años|meses|semanas|días|siglos|décadas|horas|minutos)\b",
    r"\b(en|desde|hasta) (el año )?\d{3,4}\b",
    r"\b\d{1,2} de (enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|"
    r"octubre|noviembre|diciembre)\b",
    r"\bdurante (\w+ )?(años|meses|semanas|días|siglos|décadas|horas)\b",
]
# Stative typically suggests imperfect
STATIVE = {
    "ser", "estar", "tener", "haber", "saber", "conocer", "querer", "parecer", "existir",
    "poder", "deber", "creer", "pertenecer", "contener", "consistir", "depender", "necesitar",
    "soler", "significar", "medir", "costar",
}
CUE_DEPRELS = {"advmod", "obl", "mark", "nmod"}
OPP = {"imp": "pfv", "pfv": "imp"}

# Helper function for Stanza processing. Str --> Dict
def feats(w):
    return dict(kv.split("=", 1) for kv in w.feats.split("|")) if w.feats else {}

# Generate children for each word in a sentance.
def children_map(words):
    ch = {0: []}
    for w in words:
        ch.setdefault(w.id, [])
    for w in words:
        ch.setdefault(w.head, []).append(w)
    return ch

# Helper function to get the text of a subtree rooted at a word, in order.
def subtree_text(w, ch):
    seen, stack = [], [w]
    while stack:
        x = stack.pop()
        seen.append(x)
        stack.extend(ch.get(x.id, []))
    return " ".join(x.text for x in sorted(seen, key=lambda x: x.id)).lower()

# find Spanish verbs and gets rid of the ones that are not past tense indicative verbs. 
# Returns a list of tuples of (word, aspect, anchor)
def es_past_verbs(sent):
    byid = {w.id: w for w in sent.words}
    out = []
    for w in sent.words:
        f = feats(w)
        if w.upos not in ("VERB", "AUX") or f.get("VerbForm") != "Fin" or f.get("Mood") != "Ind":
            continue
        if f.get("Tense") not in ("Imp", "Past"):
            continue
        head = byid.get(w.head)
        if w.lemma == "haber" and head is not None and feats(head).get("VerbForm") == "Part":
            continue                       # había leído / hubo leído: perfect, not the imp/pfv contrast
        is_aux = w.deprel == "cop" or w.deprel.startswith("aux")
        anchor = head if (is_aux and head is not None) else w
        out.append((w, "imp" if f["Tense"] == "Imp" else "pfv", anchor))
    return out

# Helper function to get the tense of the constructions in a French sentence.
def fr_past_aspects(sent):
    """
    Tense of each construction in a French sentence: imparfait -> imp,
    passé simple / passé composé -> pfv. Plus-que-parfait and passé antérieur are skipped.
    """
    byid = {w.id: w for w in sent.words}
    ch = children_map(sent.words)
    out = []
    for w in sent.words:
        f = feats(w)
        head = byid.get(w.head)
        perfect_aux = (w.lemma in ("avoir", "être") and w.deprel.startswith("aux") and w.deprel != "aux:pass"
                       and head is not None and feats(head).get("VerbForm") == "Part")
        if w.upos in ("VERB", "AUX") and f.get("VerbForm") == "Fin" and f.get("Mood") == "Ind":
            if f.get("Tense") == "Imp" and not perfect_aux:
                out.append("imp")          # lisait, était, était construit
            elif f.get("Tense") == "Past" and not perfect_aux:
                out.append("pfv")          # lut, fut
        elif f.get("VerbForm") == "Part" and f.get("Tense") != "Pres":
            auxes = [c for c in ch.get(w.id, []) if c.deprel.startswith("aux") and c.deprel != "aux:pass"]
            if any(feats(a).get("Tense") == "Pres" and feats(a).get("Mood") == "Ind" for a in auxes):
                out.append("pfv")          # passé composé: a lu, est arrivé, a été construit
    return out

def has(text, cue):
    return re.search(r"(?<!\w)" + re.escape(cue) + r"(?!\w)", text) is not None

def find_cues(anchor, ch):
    kids = ch.get(anchor.id, [])
    texts = [subtree_text(d, ch) for d in kids if d.deprel.split(":")[0] in CUE_DEPRELS]
    texts += [subtree_text(d, ch) for d in kids if d.deprel.split(":")[0] == "advcl" and d.lemma == "hacer"]
    text = " | ".join(texts)

    imp = [c for c in IMP_CUES if has(text, c)]
    pfv = [c for c in PFV_CUES if has(text, c)]
    pfv += [m.group(0) for p in PFV_PATTERNS for m in [re.search(p, text)] if m]
    
    return imp, pfv

def category(dirs, aspect):
    if not dirs:
        return "uncued"
    if len(dirs) == 2:
        return "mixed"
    return "consistent" if aspect in dirs else "conflicting"

def pipeline(lang):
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

def doc_aspect(doc):
    a = {x for s in doc.sentences for x in fr_past_aspects(s)}
    return "none" if not a else (next(iter(a)) if len(a) == 1 else "mixed")

def load_flores_splits():
    from common.pivot_eval import load_env
    from datasets import load_dataset
    load_env()
    rows = []
    for split in SPLITS:
        tab = {l: {r["id"]: r["text"] for r in load_dataset("openlanguagedata/flores_plus", code, split=split)}
               for l, code in FLORES.items()}
        for i in sorted(set(tab["es"]) & set(tab["fr"])):
            rows.append({"split": split, "id": i, "es": tab["es"][i], "fr": tab["fr"][i]})
    return rows

def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def scan():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_flores_splits()
    print(f"{len(rows)} FLORES+ sentences ({', '.join(SPLITS)})")
    es_docs = parse(pipeline("es"), [r["es"] for r in rows], label="es")
    fr_docs = parse(pipeline("fr"), [r["fr"] for r in rows], label="fr")

    verbs = []
    for r, de, df in zip(rows, es_docs, fr_docs):
        fr_asp = [a for s in df.sentences for a in fr_past_aspects(s)]
        found = []
        for si, s in enumerate(de.sentences):
            ch = children_map(s.words)
            found += [(si, ch, w, a, anc) for w, a, anc in es_past_verbs(s)]
        es_asp = [f[3] for f in found]
        strict = len(found) == 1 and len(fr_asp) == 1 and fr_asp[0] == es_asp[0]
        loose = bool(found) and set(es_asp) == set(fr_asp)
        for si, ch, w, asp, anchor in found:
            imp, pfv = find_cues(anchor, ch)
            stat_lemma = w.lemma if w.deprel == "cop" else anchor.lemma
            stative = stat_lemma in STATIVE
            dirs_adv = ({"imp"} if imp else set()) | ({"pfv"} if pfv else set())
            dirs_all = dirs_adv | ({"imp"} if stative else set())
            tok = w.parent                                  # token span in the original text (covers clitics)
            verbs.append({
                "uid": f"{r['split']}:{r['id']}:{si}:{w.id}", "split": r["split"], "id": r["id"],
                "verb": w.text, "lemma": w.lemma, "main_lemma": stat_lemma, "aspect": asp,
                "strict": strict, "loose": loose, "n_es_past": len(found), "fr_ref_aspects": "|".join(fr_asp),
                "imp_cues": "|".join(imp), "pfv_cues": "|".join(pfv), "stative": stative,
                "cue_category": category(dirs_all, asp), "cue_category_adverbs_only": category(dirs_adv, asp),
                "tok_start": tok.start_char, "tok_end": tok.end_char, "es": r["es"], "fr_ref": r["fr"],
            })
    if not verbs:
        raise SystemExit("No past-tense verbs found: check that Stanza tagged the text (see feats).")
    write_csv(VERBS_CSV, verbs)

    st = [v for v in verbs if v["strict"]]
    print(f"\nSpanish past-tense indicative verbs: {len(verbs)}  "
          f"({Counter(v['aspect'] for v in verbs)})")
    print(f"in sentences whose references agree on aspect (loose): {sum(v['loose'] for v in verbs)}")
    print(f"strict (one verb each side, same aspect): {len(st)}  ({Counter(v['aspect'] for v in st)})")
    print("\nRule-based cue category, strict verbs only (stative counted / adverbs only):")
    for asp in ("imp", "pfv"):
        a = [v for v in st if v["aspect"] == asp]
        c1, c2 = Counter(v["cue_category"] for v in a), Counter(v["cue_category_adverbs_only"] for v in a)
        print(f"  {asp}: n={len(a)}")
        for k in ("consistent", "uncued", "conflicting", "mixed"):
            print(f"     {k:12s} {c1[k]:5d} / {c2[k]:5d}")

    print("\nSanity check: does the tagger find the right verbs? (verb in [[ ]])")
    rng = random.Random(SEED)
    for asp in ("imp", "pfv"):
        for v in rng.sample([x for x in st if x["aspect"] == asp], min(4, sum(x["aspect"] == asp for x in st))):
            s, e = v["tok_start"], v["tok_end"]
            print(f"  [{asp}] {v['es'][:s]}[[{v['es'][s:e]}]]{v['es'][e:]}")

    cued = [v for v in st if v["cue_category"] == "consistent"]
    other = [v for v in st if v["cue_category"] != "consistent"]
    k = min(N_HAND // 2, len(cued), len(other))
    pick = rng.sample(cued, k) + rng.sample(other, min(N_HAND - k, len(other)))
    rng.shuffle(pick)
    sheet, key = [], []
    for i, v in enumerate(pick):
        s, e = v["tok_start"], v["tok_end"]
        sheet.append({"item": i, "sentence_masked": f"{v['es'][:s]}[{v['main_lemma']}, pasado]{v['es'][e:]}",
                      "answer_imp_pfv_or_?": "", "notes": ""})
        key.append({"item": i, "uid": v["uid"]})
    if sheet:
        write_csv(HAND_CSV, sheet)
        write_csv(HAND_KEY, key)
    print(f"\nSaved {VERBS_CSV.name} and {HAND_CSV.name} ({len(sheet)} items) to {OUT}")
    print("Hand-check: for each masked verb, write imp / pfv if the context tells you the aspect, "
          "? if it doesn't. Then run:  python rq2/aspect_cues.py agree")


# Step 2: flip test
# flip test: changing the tense of the verb and seeing if the French translation changes tense as well.
# This will help determine if the context is enough to determine the aspect or if the verb form is necessary.
TENSE_NAME = {"imp": "pretérito imperfecto", "pfv": "pretérito perfecto simple (indefinido)"}
SYSTEM = "You edit Spanish verb forms exactly as instructed and output only the edited text."

# feeding this to openai API to get the flipped version of the sentence.
def flip_prompt(sentence, verb, aspect):
    return (f"In the Spanish text below, change ONLY the verb form «{verb}» from the {TENSE_NAME[aspect]} to the "
            f"{TENSE_NAME[OPP[aspect]]} of the indicative, keeping the same person and number. Do not change any "
            f"other word, punctuation or word order, even if the result sounds odd. Output only the full text."
            f"\n\n{sentence}")

def call_llm(client, prompt, retries=6):
    for attempt in range(retries):
        try:
            r = client.chat.completions.create(model=FLIP_MODEL, temperature=0, messages=[
                {"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
            return r.choices[0].message.content.strip()
        except Exception as e:                             
            if attempt == retries - 1:
                raise
            print(f"    API error ({type(e).__name__}); retrying in {2 ** attempt}s")
            time.sleep(2 ** attempt)

def flat_words(doc):
    return [w for s in doc.sentences for w in s.words]

def target_index(doc, uid):
    _, _, si, wid = uid.rsplit(":", 3)
    return sum(len(s.words) for s in doc.sentences[:int(si)]) + int(wid) - 1

def valid_flip(orig_doc, flip_doc, uid, aspect):
    a, b = flat_words(orig_doc), flat_words(flip_doc)
    if len(a) != len(b):
        return False, "word count changed"
    i = target_index(orig_doc, uid)
    diffs = [j for j, (x, y) in enumerate(zip(a, b)) if x.text.lower() != y.text.lower()]
    if diffs != [i]:
        return False, f"changed words at {diffs} (expected only {i})"
    f = feats(b[i])
    want = "Imp" if OPP[aspect] == "imp" else "Past"
    if f.get("Tense") != want or f.get("Mood") != "Ind" or b[i].lemma != a[i].lemma:
        return False, f"flipped form {b[i].text!r} tagged {b[i].lemma} {b[i].feats}"
    return True, ""

def translate_es_fr(sents, bs=16):
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = MarianTokenizer.from_pretrained(MT_MODEL)
    model = MarianMTModel.from_pretrained(MT_MODEL).to(dev).eval()
    out = []
    for i in range(0, len(sents), bs):
        enc = tok(sents[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, num_beams=1)   # greedy, as in RQ1
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out

# Complete flip function: flip the verb, translate, and check if the aspect changed in French.
def flip():
    from common.pivot_eval import load_env
    load_env()
    from openai import OpenAI
    rows = [r for r in read_csv(VERBS_CSV) if r["strict"] == "True"]
    print(f"flip test on {len(rows)} strict verbs")
    cache_path = OUT / f"flip_cache_{FLIP_MODEL}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    client = OpenAI()
    for n, r in enumerate(rows, 1):
        if r["uid"] not in cache:
            cache[r["uid"]] = call_llm(client, flip_prompt(r["es"], r["verb"], r["aspect"]))
            if n % 25 == 0:
                cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    es_pipe, fr_pipe = pipeline("es"), pipeline("fr")
    orig_docs = parse(es_pipe, [r["es"] for r in rows], label="es original")
    flip_docs = parse(es_pipe, [cache[r["uid"]] for r in rows], label="es flipped")
    checks = [valid_flip(o, f, r["uid"], r["aspect"]) for r, o, f in zip(rows, orig_docs, flip_docs)]
    ok = [i for i, (v, _) in enumerate(checks) if v]
    print(f"valid flips: {len(ok)}/{len(rows)}")

    tr_o = translate_es_fr([rows[i]["es"] for i in ok])
    tr_f = translate_es_fr([cache[rows[i]["uid"]] for i in ok])
    asp_o = [doc_aspect(d) for d in parse(fr_pipe, tr_o, label="fr original")]
    asp_f = [doc_aspect(d) for d in parse(fr_pipe, tr_f, label="fr flipped")]
    res = {i: (o, f, a, b) for i, o, f, a, b in zip(ok, tr_o, tr_f, asp_o, asp_f)}

    out = []
    for i, r in enumerate(rows):
        g = r["aspect"]
        if i in res:
            o, f, a, b = res[i]
            label = ("follows_verb" if a == g and b == OPP[g] else
                     "ignores_verb" if a == b and a in ("imp", "pfv") else "unclear")
        else:
            o = f = a = b = ""
            label = "flip_invalid"
        out.append({"uid": r["uid"], "aspect": g, "cue_category": r["cue_category"], "flip_label": label,
                    "flip_problem": checks[i][1], "es": r["es"], "es_flipped": cache[r["uid"]],
                    "fr_out_original": o, "fr_out_flipped": f, "aspect_out_original": a,
                    "aspect_out_flipped": b})
    write_csv(FLIP_CSV, out)

    done = [x for x in out if x["flip_label"] != "flip_invalid"]
    print(f"\nDirect es>fr keeps the gold aspect on the ORIGINAL sentence: "
          f"{sum(x['aspect_out_original'] == x['aspect'] for x in done)}/{len(done)}")
    print("Flip label by aspect:")
    for asp in ("imp", "pfv"):
        print(f"  {asp}: {dict(Counter(x['flip_label'] for x in done if x['aspect'] == asp))}")
    print("Flip label vs rule-based category:")
    for cat in ("consistent", "uncued", "conflicting", "mixed"):
        print(f"  {cat:12s} {dict(Counter(x['flip_label'] for x in done if x['cue_category'] == cat))}")
    print(f"\nSaved {FLIP_CSV}")

# Step 3: compare hand-checked tense judgements with the rule-based cues and the flip test.
def kappa(a, b):
    n = len(a)
    if n == 0:
        return None, None
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return po, ((po - pe) / (1 - pe) if pe < 1 else None)

def agree():
    verbs = {v["uid"]: v for v in read_csv(VERBS_CSV)}
    key = {k["item"]: k["uid"] for k in read_csv(HAND_KEY)}
    flips = {x["uid"]: x for x in read_csv(FLIP_CSV)} if FLIP_CSV.exists() else {}
    human, rule, flipc = {}, {}, {}
    for h in read_csv(HAND_CSV):
        ans = h["answer_imp_pfv_or_?"].strip().lower()
        if not ans:
            continue
        uid = key[h["item"]]
        human[uid] = ans == verbs[uid]["aspect"]
    for uid, v in verbs.items():
        if v["strict"] == "True":
            rule[uid] = v["cue_category"] == "consistent"
    for uid, x in flips.items():
        if x["flip_label"] in ("follows_verb", "ignores_verb"):
            flipc[uid] = x["flip_label"] == "ignores_verb"
    print(f"hand-checked items: {len(human)}  (cued by your judgement: {sum(human.values())})")
    for na, A, nb, Bd in (("you", human, "rule", rule), ("you", human, "flip", flipc), ("rule", rule, "flip", flipc)):
        common = sorted(set(A) & set(Bd))
        po, k = kappa([A[u] for u in common], [Bd[u] for u in common])
        if po is None:
            print(f"  {na:4s} vs {nb:4s}: no overlapping items")
        else:
            print(f"  {na:4s} vs {nb:4s}: n={len(common):4d}  raw agreement {po:.2f}  Cohen's kappa "
                  f"{'n/a' if k is None else f'{k:.2f}'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("scan", "flip", "agree"))
    {"scan": scan, "flip": flip, "agree": agree}[ap.parse_args().step]()
