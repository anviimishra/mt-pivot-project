"""Feature extraction for RQ4.

German side (what the rewrite step reads from the source):
    extract_de_gender(text)     -> "Fem" / "Masc" / None   (spaCy, gender of the subject noun)
    extract_de_formality(text)  -> "formal" / "informal" / None

Hindi side (how an output is scored):
    hi_gender(text)     -> {"label": "Fem"/"Masc"/"mixed"/"none", ...}  gender of verbs/auxiliaries
    hi_formality(text)  -> "formal" / "informal" / "mixed" / "none"     second-person pronoun used
"""
import re

import spacy
import stanza

nlp_de = spacy.load("de_core_news_lg")
nlp_hi = stanza.Pipeline("hi", processors="tokenize,pos,lemma,depparse", verbose=False)


# ---------------------------------------------------------------- German
def extract_de_gender(de_text: str):
    """Grammatical gender of the subject noun; falls back to the first gendered noun/pronoun."""
    doc = nlp_de(de_text)
    for token in doc:
        if token.dep_ in ("sb", "nsubj", "nsubj:pass") and token.morph.get("Gender"):
            return token.morph.get("Gender")[0] if token.morph.get("Gender")[0] in ("Fem", "Masc") else None
    for token in doc:
        if token.pos_ in ("NOUN", "PROPN", "PRON") and token.morph.get("Gender"):
            g = token.morph.get("Gender")[0]
            return g if g in ("Fem", "Masc") else None
    return None


_DU = re.compile(r"\b(du|dich|dir|dein|deine|deinen|deinem|deiner|deines)\b")
_SIE = re.compile(r"\b(Sie|Ihnen|Ihr|Ihre|Ihren|Ihrem|Ihrer|Ihres)\b")


def extract_de_formality(de_text: str):
    """du-forms -> informal; capitalised Sie/Ihnen/Ihr... (not sentence-initial) -> formal."""
    if _DU.search(de_text):
        return "informal"
    first = de_text.split(maxsplit=1)
    rest = first[1] if len(first) > 1 else ""      # sentence-initial "Sie" may be she/they
    if _SIE.search(rest):
        return "formal"
    return None


# ---------------------------------------------------------------- Hindi
def hi_gender(hi_text: str) -> dict:
    """Gender marked on the verb group (VERB/AUX; predicative ADJ only if there is no verb gender).
    The subject noun's own gender is reported separately: many Hindi nouns (डॉक्टर, वकील) don't
    change with gender, so agreement on the verb is what shows the translation's choice."""
    doc = nlp_hi(hi_text)
    verbs, adjs, subj = [], [], None
    for sent in doc.sentences:
        for w in sent.words:
            feats = dict(f.split("=", 1) for f in w.feats.split("|")) if w.feats else {}
            g = feats.get("Gender")
            if not g:
                continue
            if w.deprel in ("nsubj", "nsubj:pass") and subj is None:
                subj = g
            if w.upos in ("VERB", "AUX"):
                verbs.append(g)
            elif w.upos == "ADJ":
                adjs.append(g)
    marks = [g for g in (verbs or adjs) if g in ("Fem", "Masc")]
    if not marks:
        label = "none"
    elif marks.count("Fem") > marks.count("Masc"):
        label = "Fem"
    elif marks.count("Masc") > marks.count("Fem"):
        label = "Masc"
    else:
        label = "mixed"
    return {"label": label, "verb_genders": verbs, "subj_gender": subj}


_TOKEN = re.compile(r"[ऀ-ॿ]+")


def hi_formality(hi_text: str) -> str:
    """आप-forms -> formal; तुम/तू-forms -> informal. Pronoun-less outputs are 'none'."""
    toks = _TOKEN.findall(hi_text)
    formal = any(t.startswith("आप") and not t.startswith("आपस") for t in toks)
    informal = any(t.startswith(("तुम", "तू", "तेर", "तुझ")) for t in toks)
    if formal and informal:
        return "mixed"
    return "formal" if formal else "informal" if informal else "none"
