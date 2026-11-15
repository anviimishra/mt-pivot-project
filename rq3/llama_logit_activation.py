# Ran on Collab T4 GPU

import csv, gc, random, time
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForCausalLM

# unsloth/Llama-3.2-1B is an ungated copy of Meta's weights (Llama 3.2 license), no login needed.
MODELS = {"Llama-3.2-1B": "unsloth/Llama-3.2-1B"}
N = 100                                     # per pair, half feminine / half masculine
DEV = "cuda" if torch.cuda.is_available() else "cpu"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]   # validated categorical slots 1-3
print(f"Running on {DEV.upper()}" + ("" if DEV == "cuda" else "  <-- slow! Switch Colab to a T4 GPU"))
random.seed(0)

# Hindi side: (Hindi object, Hindi stem, English 3sg, English base, Chinese)
HINDI = {
    "eat":    ("रोटी", "खा", "eats", "eat", "吃"),
    "drink":  ("पानी", "पी", "drinks", "drink", "喝"),
    "read":   ("किताब", "पढ़", "reads", "read", "读"),
    "write":  ("ख़त", "लिख", "writes", "write", "写"),
    "watch":  ("फ़िल्म", "देख", "watches", "watch", "看"),
    "listen": ("संगीत", "सुन", "listens", "listen", "听"),
    "make":   ("चाय", "बना", "makes", "make", "泡"),
    "buy":    ("सब्ज़ी", "ख़रीद", "buys", "buy", "买"),
    "learn":  ("उर्दू", "सीख", "learns", "learn", "学"),
    "do":     ("काम", "कर", "does", "do", "做"),
    "drive":  ("गाड़ी", "चला", "drives", "drive", "开"),
    "wash":   ("कपड़े", "धो", "washes", "wash", "洗"),
}
GERMAN = {  # (3sg verb, object)
    "eat": ("isst", "Brot"), "drink": ("trinkt", "Wasser"), "read": ("liest", "ein Buch"),
    "write": ("schreibt", "einen Brief"), "watch": ("schaut", "einen Film"), "listen": ("hört", "Musik"),
    "make": ("kocht", "Tee"), "buy": ("kauft", "Gemüse"), "learn": ("lernt", "Urdu"),
    "do": ("macht", "die Arbeit"), "drive": ("fährt", "Auto"), "wash": ("wäscht", "die Wäsche"),
}
# (German, Hindi)
ADVERBS = [("", ""), ("jeden Tag ", "रोज़ "), ("oft ", "अक्सर "),
           ("morgens ", "सुबह "), ("abends ", "शाम को ")]

# Few-shot examples use verbs NOT in the test set, and both genders.
SHOTS = {
    "German → Hindi": ('German: "Sie geht nach Hause" - Hindi: "वह घर जाती है"\n'
                       'German: "Er schläft früh" - Hindi: "वह जल्दी सोता है"\n'
                       'German: "Sie singt oft" - Hindi: "वह अक्सर गाती है"\n'),
}


def build(pair):
    items = []
    for v, (ho, hs, en3, en, zh) in HINDI.items():
        for ga, ha in ADVERBS:
            for g in ("f", "m"):
                gv, go = GERMAN[v]
                src = f"{'Sie' if g == 'f' else 'Er'} {gv} {ga}{go}"
                prefix, end, en_word = f"वह {ha}{ho}", " है", en3       # English pivot would say "she eats"
                items.append(dict(gender=g, prompt=f'German: "{src}" - Hindi: "{prefix}',
                                  fem=f" {hs}ती{end}", masc=f" {hs}ता{end}", en=f" {en_word}", zh=zh))
    fem = [x for x in items if x["gender"] == "f"]
    masc = [x for x in items if x["gender"] == "m"]
    return random.sample(fem, N // 2) + random.sample(masc, N // 2)


PAIR = "German → Hindi"
ITEMS = build(PAIR)


def ids(text):
    return tok.encode(text, add_special_tokens=False)


@torch.no_grad()
def layer_probs(input_ids):
    hs = model(torch.tensor([input_ids], device=DEV), output_hidden_states=True).hidden_states
    x = torch.stack([h[0, -1] for h in hs])
    x = torch.cat([NORM(x[:-1]), x[-1:]])          # final layer is already normed
    return torch.softmax(HEAD(x).float(), dim=-1).cpu()


results = {}
for label, name in MODELS.items():
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.float16 if DEV == "cuda" else torch.float32
    ).to(DEV).eval()
    NORM, HEAD = model.model.norm, model.lm_head
    pair, items = label, ITEMS
    print(f"\n=== {label} ===  e.g. {items[0]['prompt'].split(' - ')[0]}")
    lang = {"Hindi": [], "English": [], "Chinese": []}
    wins = {"f": [], "m": []}
    skipped, t0 = 0, time.time()
    for i, x in enumerate(items, 1):
        if i % 10 == 0 or i == len(items):
            print(f"  {i}/{len(items)} done ({time.time() - t0:.0f}s elapsed)", flush=True)
        prompt = ids(SHOTS[PAIR] + x["prompt"])
        hi_id, en_id, zh_id = ids(x["fem"])[0], ids(x["en"])[0], ids(x["zh"])[0]
        f, m = ids(x["fem"]), ids(x["masc"])
        k = next((j for j, (a, b) in enumerate(zip(f, m)) if a != b), None)
        if len({hi_id, en_id, zh_id}) < 3 or k is None:
            skipped += 1; continue
        # Readout 1: which language at the start of the verb?
        p = layer_probs(prompt)
        lang["Hindi"].append(p[:, hi_id]); lang["English"].append(p[:, en_id]); lang["Chinese"].append(p[:, zh_id])
        # Readout 2: feed the shared start of the two gender forms, compare where they split.
        p = layer_probs(prompt + f[:k])
        c_id, w_id = (f[k], m[k]) if x["gender"] == "f" else (m[k], f[k])
        wins[x["gender"]].append((p[:, c_id] > p[:, w_id]).float())

    del model; gc.collect(); torch.cuda.empty_cache()
    all_w = wins["f"] + wins["m"]
    r = results[pair] = dict(
        n=len(all_w), skipped=skipped,
        lang={k: torch.stack(v).mean(0).numpy() for k, v in lang.items()},
        wins=torch.stack(all_w).mean(0).numpy(),
        wins_f=torch.stack(wins["f"]).mean(0).numpy(),
        wins_m=torch.stack(wins["m"]).mean(0).numpy())
    print(f"used {r['n']} sentences, skipped {skipped}")
    for k in ("English", "Chinese"):
        print(f"  {k}: peak {r['lang'][k].max():.3f} at layer {r['lang'][k].argmax()}")
    first90 = next((int(j) for j, v in enumerate(r["wins"]) if v >= 0.9), "never")
    print(f"  Gender: correct at last layer {r['wins'][-1]:.0%} "
          f"(feminine {r['wins_f'][-1]:.0%}, masculine {r['wins_m'][-1]:.0%}); first layer >=90%: {first90}")

with open("llama_language.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model", "layer", "p_hindi", "p_english", "p_chinese"])
    for pair, r in results.items():
        for L in range(len(r["wins"])):
            w.writerow([pair, L] + [round(float(r["lang"][k][L]), 4) for k in ("Hindi", "English", "Chinese")])
with open("llama_gender.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["model", "layer", "correct_all", "correct_feminine", "correct_masculine"])
    for pair, r in results.items():
        for L in range(len(r["wins"])):
            w.writerow([pair, L, round(float(r["wins"][L]), 4),
                        round(float(r["wins_f"][L]), 4), round(float(r["wins_m"][L]), 4)])


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=12)
    ax.set_xlabel("Layer"); ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e4e3dd", linewidth=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig, axes = plt.subplots(len(results), 2, figsize=(13, 4.2 * len(results)), squeeze=False)
for row, (pair, r) in enumerate(results.items()):
    layers = np.arange(len(r["wins"]))
    a1, a2 = axes[row]
    for c, k in enumerate(r["lang"]):
        a1.plot(layers, r["lang"][k], color=COLORS[c], lw=2, label=k)
    style(a1, f"{pair}, German → Hindi: which language? (n={r['n']})", "Mean probability")
    a1.legend(frameon=False, loc="upper left")
    a2.plot(layers, r["wins_f"], color=COLORS[0], lw=2, label="Feminine sentences")
    a2.plot(layers, r["wins_m"], color=COLORS[1], lw=2, label="Masculine sentences")
    a2.axhline(0.5, color="#8a8980", lw=1, ls="--"); a2.text(0, 0.52, "chance", color="#6b6a63", fontsize=8)
    style(a2, f"{pair}, German → Hindi: correct gender", "Share of sentences")
    a2.set_ylim(0, 1.02); a2.legend(frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig("logit_lens_llama.png", dpi=200)
print("\nSaved llama_language.csv, llama_gender.csv, logit_lens_llama.png")