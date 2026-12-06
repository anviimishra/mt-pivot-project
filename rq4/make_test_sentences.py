"""Build rq4/test_sentences.csv: 200 German sentences with Hindi references.

  100 gender     sentences: 50 minimal pairs, "Der Lehrer ..." / "Die Lehrerin ..."
                 (English pivot: "The teacher ..." -> gender lost; Hindi verb must agree)
  100 formality  sentences: 50 minimal pairs, "du" / "Sie"
                 (English pivot: "you" -> formality lost; Hindi needs तुम vs आप)

Columns: id, phenomenon, gold, pair_id, de, hi_ref
Hindi references are template-built (singular, non-honorific; informal addressee masculine),
so treat chrF against them as a rough check; the gold label is the main measure.

    python rq4/make_test_sentences.py
"""
import csv, random
from pathlib import Path

OUT = Path(__file__).resolve().parent / "test_sentences.csv"
SEED = 13

# ---------------------------------------------------------------- gender
# (German masc, German fem, Hindi masc, Hindi fem). English neutralises all of these.
NOUNS = [
    ("Der Lehrer", "Die Lehrerin", "अध्यापक", "अध्यापिका"),
    ("Der Arzt", "Die Ärztin", "डॉक्टर", "डॉक्टर"),
    ("Der Student", "Die Studentin", "छात्र", "छात्रा"),
    ("Der Nachbar", "Die Nachbarin", "पड़ोसी", "पड़ोसन"),
    ("Der Sänger", "Die Sängerin", "गायक", "गायिका"),
    ("Der Kollege", "Die Kollegin", "सहकर्मी", "सहकर्मी"),
    ("Der Anwalt", "Die Anwältin", "वकील", "वकील"),
    ("Der Polizist", "Die Polizistin", "पुलिसकर्मी", "पुलिसकर्मी"),
    ("Der Verkäufer", "Die Verkäuferin", "विक्रेता", "विक्रेता"),
    ("Der Fahrer", "Die Fahrerin", "ड्राइवर", "ड्राइवर"),
]
# Intransitive / copular predicates only: with a transitive perfective (ने) the Hindi verb
# agrees with the object, not the subject, which would make the gender test meaningless.
PREDICATES = [
    ("ist gestern angekommen.", "कल आया।", "कल आई।"),
    ("ist sehr müde.", "बहुत थका हुआ है।", "बहुत थकी हुई है।"),
    ("geht jeden Tag zur Arbeit.", "रोज़ काम पर जाता है।", "रोज़ काम पर जाती है।"),
    ("war gestern krank.", "कल बीमार था।", "कल बीमार थी।"),
    ("schläft noch.", "अभी भी सो रहा है।", "अभी भी सो रही है।"),
    ("kommt morgen.", "कल आएगा।", "कल आएगी।"),
    ("ist nach Hause gegangen.", "घर चला गया।", "घर चली गई।"),
    ("lacht laut.", "ज़ोर से हँस रहा है।", "ज़ोर से हँस रही है।"),
    ("arbeitet hier.", "यहाँ काम करता है।", "यहाँ काम करती है।"),
    ("wohnt in Berlin.", "बर्लिन में रहता है।", "बर्लिन में रहती है।"),
]

# ---------------------------------------------------------------- formality
# "Hast du <obj> <verb>?" frames: (German object, Hindi object, Hindi gender of object, verbs).
# Perfective + ने, so the Hindi verb agrees with the object, and only the pronoun differs.
VERBS = {"gesehen": "देख", "gelesen": "पढ़", "gekauft": "ख़रीद", "geschrieben": "लिख"}
OBJECTS = [
    ("das Buch", "किताब", "f", ["gesehen", "gelesen", "gekauft", "geschrieben"]),
    ("den Brief", "चिट्ठी", "f", ["gesehen", "gelesen", "geschrieben"]),
    ("die Zeitung", "अख़बार", "m", ["gesehen", "gelesen", "gekauft"]),
    ("den Film", "फ़िल्म", "f", ["gesehen"]),
    ("das Auto", "गाड़ी", "f", ["gesehen", "gekauft"]),
    ("das Haus", "घर", "m", ["gesehen", "gekauft"]),
    ("die Nachricht", "संदेश", "m", ["gesehen", "gelesen", "geschrieben"]),
    ("das Bild", "तस्वीर", "f", ["gesehen", "gekauft"]),
]
# Hand-written frames: (du, Sie, Hindi with तुम, Hindi with आप).
# No sentence starts with "Sie"/"Ihr", where German itself is ambiguous (she/they/formal you).
FRAMES = [
    ("Wo wohnst du?", "Wo wohnen Sie?", "तुम कहाँ रहते हो?", "आप कहाँ रहते हैं?"),
    ("Wie heißt du?", "Wie heißen Sie?", "तुम्हारा नाम क्या है?", "आपका नाम क्या है?"),
    ("Kannst du mir helfen?", "Können Sie mir helfen?", "क्या तुम मेरी मदद कर सकते हो?", "क्या आप मेरी मदद कर सकते हैं?"),
    ("Woher kommst du?", "Woher kommen Sie?", "तुम कहाँ से हो?", "आप कहाँ से हैं?"),
    ("Hast du heute Zeit?", "Haben Sie heute Zeit?", "क्या तुम्हारे पास आज समय है?", "क्या आपके पास आज समय है?"),
    ("Sprichst du Deutsch?", "Sprechen Sie Deutsch?", "क्या तुम जर्मन बोलते हो?", "क्या आप जर्मन बोलते हैं?"),
    ("Ich habe dein Buch gefunden.", "Ich habe Ihr Buch gefunden.", "मुझे तुम्हारी किताब मिल गई।", "मुझे आपकी किताब मिल गई।"),
    ("Danke für deine Hilfe.", "Danke für Ihre Hilfe.", "तुम्हारी मदद के लिए धन्यवाद।", "आपकी मदद के लिए धन्यवाद।"),
    ("Ich rufe dich morgen an.", "Ich rufe Sie morgen an.", "मैं तुम्हें कल फ़ोन करूँगा।", "मैं आपको कल फ़ोन करूँगा।"),
    ("Wie geht es dir?", "Wie geht es Ihnen?", "तुम कैसे हो?", "आप कैसे हैं?"),
    ("Möchtest du einen Tee?", "Möchten Sie einen Tee?", "क्या तुम चाय लोगे?", "क्या आप चाय लेंगे?"),
    ("Ich warte auf dich.", "Ich warte auf Sie.", "मैं तुम्हारा इंतज़ार कर रहा हूँ।", "मैं आपका इंतज़ार कर रहा हूँ।"),
    ("Wann kommst du nach Hause?", "Wann kommen Sie nach Hause?", "तुम घर कब आओगे?", "आप घर कब आएँगे?"),
    ("Bist du müde?", "Sind Sie müde?", "क्या तुम थके हुए हो?", "क्या आप थके हुए हैं?"),
    ("Was machst du beruflich?", "Was machen Sie beruflich?", "तुम क्या काम करते हो?", "आप क्या काम करते हैं?"),
    ("Ich habe dir eine Nachricht geschickt.", "Ich habe Ihnen eine Nachricht geschickt.", "मैंने तुम्हें एक संदेश भेजा है।", "मैंने आपको एक संदेश भेजा है।"),
    ("Wo arbeitest du?", "Wo arbeiten Sie?", "तुम कहाँ काम करते हो?", "आप कहाँ काम करते हैं?"),
    ("Ist das dein Auto?", "Ist das Ihr Auto?", "क्या यह तुम्हारी गाड़ी है?", "क्या यह आपकी गाड़ी है?"),
    ("Ich verstehe dich nicht.", "Ich verstehe Sie nicht.", "मैं तुम्हारी बात नहीं समझ रहा।", "मैं आपकी बात नहीं समझ रहा।"),
    ("Kannst du das bitte wiederholen?", "Können Sie das bitte wiederholen?", "क्या तुम इसे दोहरा सकते हो?", "क्या आप इसे दोहरा सकते हैं?"),
    ("Wie alt bist du?", "Wie alt sind Sie?", "तुम्हारी उम्र क्या है?", "आपकी उम्र क्या है?"),
    ("Ich freue mich, dich zu sehen.", "Ich freue mich, Sie zu sehen.", "तुम्हें देखकर खुशी हुई।", "आपको देखकर खुशी हुई।"),
    ("Brauchst du Hilfe?", "Brauchen Sie Hilfe?", "क्या तुम्हें मदद चाहिए?", "क्या आपको मदद चाहिए?"),
    ("Wohin fährst du morgen?", "Wohin fahren Sie morgen?", "तुम कल कहाँ जा रहे हो?", "आप कल कहाँ जा रहे हैं?"),
    ("Ich glaube dir.", "Ich glaube Ihnen.", "मुझे तुम पर विश्वास है।", "मुझे आप पर विश्वास है।"),
    ("Hast du Kinder?", "Haben Sie Kinder?", "क्या तुम्हारे बच्चे हैं?", "क्या आपके बच्चे हैं?"),
    ("Das ist für dich.", "Das ist für Sie.", "यह तुम्हारे लिए है।", "यह आपके लिए है।"),
    ("Kennst du diesen Mann?", "Kennen Sie diesen Mann?", "क्या तुम इस आदमी को जानते हो?", "क्या आप इस आदमी को जानते हैं?"),
    ("Wann hast du Geburtstag?", "Wann haben Sie Geburtstag?", "तुम्हारा जन्मदिन कब है?", "आपका जन्मदिन कब है?"),
    ("Ich gebe dir das Geld morgen.", "Ich gebe Ihnen das Geld morgen.", "मैं तुम्हें पैसे कल दूँगा।", "मैं आपको पैसे कल दूँगा।"),
]


def build():
    rng = random.Random(SEED)
    rows = []
    pairs = rng.sample([(n, p) for n in NOUNS for p in PREDICATES], 50)
    for k, ((de_m, de_f, hi_m, hi_f), (pred, hp_m, hp_f)) in enumerate(pairs):
        rows.append(("gender", "Masc", f"g{k:02d}", f"{de_m} {pred}", f"{hi_m} {hp_m}"))
        rows.append(("gender", "Fem", f"g{k:02d}", f"{de_f} {pred}", f"{hi_f} {hp_f}"))

    frames = list(FRAMES)
    for de_obj, hi_obj, g, verbs in OBJECTS:
        for v in verbs:
            hv = VERBS[v] + ("ा" if g == "m" else "ी")
            frames.append((f"Hast du {de_obj} {v}?", f"Haben Sie {de_obj} {v}?",
                           f"क्या तुमने {hi_obj} {hv}?", f"क्या आपने {hi_obj} {hv}?"))
    assert len(frames) == 50, len(frames)
    for k, (du, sie, hi_tum, hi_aap) in enumerate(frames):
        rows.append(("formality", "informal", f"f{k:02d}", du, hi_tum))
        rows.append(("formality", "formal", f"f{k:02d}", sie, hi_aap))

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "phenomenon", "gold", "pair_id", "de", "hi_ref"])
        for i, r in enumerate(rows):
            w.writerow([i, *r])
    print(f"wrote {len(rows)} sentences to {OUT}")


if __name__ == "__main__":
    build()
