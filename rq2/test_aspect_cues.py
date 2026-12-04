"""Quick test of generate_test_sentences.py on sentences with known answers (no FLORES, about a minute).

    python rq2/test_aspect_cues.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_test_sentences import pipeline, past_verbs  # noqa: E402

FR_CASES = [   # French source: (sentence, expected [(verb as written, aspect)])
    ("Il lisait le journal.",                  [("lisait", "imp")]),
    ("Il a lu le journal.",                    [("a lu", "pfv")]),           # passé composé
    ("Il lut le journal.",                     [("lut", "pfv")]),            # passé simple
    ("Elle est arrivée hier.",                 [("est arrivée", "pfv")]),    # passé composé with être
    ("Le pont a été construit en 1998.",       [("a été construit", "pfv")]),
    ("Le pont est construit en pierre.",       []),                         # present passive
    ("Il avait lu le journal.",                []),                         # plus-que-parfait skipped
    ("La ville était petite.",                 [("était", "imp")]),
]
ES_CASES = [   # Spanish target: (sentence, expected aspects)
    ("Juan leía el periódico.",                ["imp"]),
    ("Juan leyó el periódico.",                ["pfv"]),
    ("Juan ha leído el periódico.",            ["pfv"]),    # perfecto compuesto counts as perfective
    ("La ciudad era pequeña.",                 ["imp"]),
    ("El puente fue construido en 1998.",      ["pfv"]),
    ("Estaba leyendo cuando sonó el teléfono.", ["imp", "pfv"]),
    ("Quería que leyera el libro.",            ["imp"]),    # subjunctive skipped
    ("Había leído el libro.",                  []),         # pluperfect skipped
]


def dump(doc):
    for s in doc.sentences:
        for w in s.words:
            print(f"        {w.id:>2} {w.text:12s} {w.lemma:10s} {w.upos:5s} head={w.head:<2} {w.deprel:10s} {w.feats or ''}")


def check(pipe, cases, as_text):
    fails = 0
    for sent, want in cases:
        doc = pipe(sent)
        got = [(sent[a.parent.start_char:b.parent.end_char], asp) if as_text else asp
               for s in doc.sentences for a, b, asp in past_verbs(s)]
        ok = got == want
        print(f"  {'PASS' if ok else 'FAIL'}  {sent}   got {got}")
        if not ok:
            fails += 1
            print(f"        want {want}")
            dump(doc)
    return fails


def main():
    fails = check(pipeline("fr"), FR_CASES, as_text=True) + check(pipeline("es"), ES_CASES, as_text=False)
    total = len(FR_CASES) + len(ES_CASES)
    print(f"\n{total - fails}/{total} passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()