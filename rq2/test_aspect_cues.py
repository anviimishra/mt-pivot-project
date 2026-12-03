"""Quick test of rq2/aspect_cues.py on hand-written sentences with known answers.
No FLORES, no API key. Takes about a minute (plus the one-time Stanza model download).

    python rq2/test_aspect_cues.py

For every case it prints PASS or FAIL. For a FAIL it also prints Stanza's tags for each word,
so you can see whether the problem is the code or Stanza's parse.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aspect_cues import (pipeline, es_past_verbs, fr_past_aspects, children_map,  # noqa: E402
                         find_cues, category, STATIVE)

# (sentence, expected [(verb, aspect, context category or None = don't check)])
# context category: "consistent" = context, "uncued" = no context
ES_CASES = [
    ("Siempre leía el periódico.",            [("leía", "imp", "consistent")]),
    ("Ayer leyó el periódico.",               [("leyó", "pfv", "consistent")]),
    ("Juan leía el periódico.",               [("leía", "imp", "uncued")]),
    ("Juan leyó el periódico.",               [("leyó", "pfv", "uncued")]),
    ("Siempre leyó el periódico.",            [("leyó", "pfv", "conflicting")]),
    ("La ciudad era pequeña.",                [("era", "imp", "consistent")]),       # stative ser
    ("El puente fue construido en 1998.",     [("fue", "pfv", "consistent")]),       # passive + year
    ("Estaba leyendo cuando sonó el teléfono.", [("Estaba", "imp", None), ("sonó", "pfv", None)]),
    ("Mientras comía, hablaba con su hermana.", [("comía", "imp", "consistent"), ("hablaba", "imp", "uncued")]),
    ("Mientras comía, sonó el teléfono.",     [("comía", "imp", "consistent"), ("sonó", "pfv", "uncued")]),
    ("Hace tres años compró una casa.",       [("compró", "pfv", "consistent")]),
    ("Quería que leyera el libro.",           [("Quería", "imp", "consistent")]),    # subjunctive skipped
    ("Había leído el libro.",                 []),                                   # pluperfect skipped
    ("Ha leído el libro.",                    []),                                   # present perfect skipped
]

# (sentence, expected aspects)
FR_CASES = [
    ("Il lisait le journal.",                 ["imp"]),
    ("Il a lu le journal.",                   ["pfv"]),    # passé composé
    ("Il lut le journal.",                    ["pfv"]),    # passé simple
    ("Elle est arrivée hier.",                ["pfv"]),    # passé composé with être
    ("Le pont a été construit en 1998.",      ["pfv"]),    # passé composé passive
    ("Le pont est construit en pierre.",      []),         # present passive: not past
    ("Il avait lu le journal.",               []),         # plus-que-parfait skipped
    ("La ville était petite.",                ["imp"]),
    ("Le pont était construit en pierre.",    ["imp"]),    # imparfait passive
]


def dump(doc):
    for s in doc.sentences:
        for w in s.words:
            print(f"        {w.id:>2} {w.text:12s} lemma={w.lemma:10s} {w.upos:5s} head={w.head:<2} "
                  f"{w.deprel:10s} {w.feats or ''}")


def es_result(doc):
    got = []
    for s in doc.sentences:
        ch = children_map(s.words)
        for w, asp, anchor in es_past_verbs(s):
            imp, pfv = find_cues(anchor, ch)
            stative = (w.lemma if w.deprel == "cop" else anchor.lemma) in STATIVE
            dirs = ({"imp"} if imp or stative else set()) | ({"pfv"} if pfv else set())
            got.append((w.text, asp, category(dirs, asp)))
    return got


def main():
    fails = 0
    es, fr = pipeline("es"), pipeline("fr")

    print("Spanish: verbs found, aspect, context category")
    for sent, want in ES_CASES:
        doc = es(sent)
        got = es_result(doc)
        ok = len(got) == len(want) and all(
            g[0] == w[0] and g[1] == w[1] and (w[2] is None or g[2] == w[2]) for g, w in zip(got, want))
        print(f"  {'PASS' if ok else 'FAIL'}  {sent}\n        got  {got}")
        if not ok:
            fails += 1
            print(f"        want {want}")
            dump(doc)

    print("\nFrench: past-tense aspects found")
    for sent, want in FR_CASES:
        doc = fr(sent)
        got = [a for s in doc.sentences for a in fr_past_aspects(s)]
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {sent}   got {got}")
        if not ok:
            fails += 1
            print(f"        want {want}")
            dump(doc)

    total = len(ES_CASES) + len(FR_CASES)
    print(f"\n{total - fails}/{total} passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()