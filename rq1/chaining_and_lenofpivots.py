# RQ1: how does quality change with the number of pivot languages?
# OPUS-MT (Marian) cascade: one pretrained bilingual model per direction, chained.
# Chains, sentences, scoring and output format are shared with the RQ3 LLM run
# (common/pivot_eval.py), so the two systems can be compared directly with
# common/analyze_chains.py.
import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from transformers import MarianMTModel, MarianTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.pivot_eval import CHAINS, FR, ES, DE, EN, NAMES, evaluate  # noqa: E402

OUT_DIR = ROOT / "outputs" / "rq1_opus"
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# One bilingual model per direction. If a model name 404s, check
# huggingface.co/Helsinki-NLP for an "opus-mt-tc-big-xx-yy" version, but never
# substitute a model that routes through English (that adds a hidden hop).
MODELS = {
    (FR, EN): "Helsinki-NLP/opus-mt-fr-en",
    (ES, EN): "Helsinki-NLP/opus-mt-es-en",
    (DE, EN): "Helsinki-NLP/opus-mt-de-en",
    (FR, ES): "Helsinki-NLP/opus-mt-fr-es",
    (ES, FR): "Helsinki-NLP/opus-mt-es-fr",
    (FR, DE): "Helsinki-NLP/opus-mt-fr-de",
    (DE, FR): "Helsinki-NLP/opus-mt-de-fr",
    (ES, DE): "Helsinki-NLP/opus-mt-es-de",
    (DE, ES): "Helsinki-NLP/opus-mt-de-es",
}

_loaded = {}


def get_model(src, tgt):
    key = (src, tgt)
    if key not in _loaded:
        name = MODELS[key]
        tok = MarianTokenizer.from_pretrained(name)
        model = MarianMTModel.from_pretrained(name).to(DEV).eval()
        if DEV == "cuda":
            model = model.half()
        _loaded[key] = (tok, model)
    return _loaded[key]


def translate(sents, src, tgt, bs=16):
    tok, model = get_model(src, tgt)
    out = []
    for i in range(0, len(sents), bs):
        enc = tok(sents[i:i + bs], return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to(DEV)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=256, num_beams=1)  # greedy = deterministic
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


results = evaluate("OPUS-MT cascade", translate, OUT_DIR,
                   meta={"models": {f"{s}>{t}": m for (s, t), m in MODELS.items()}, "decoding": "greedy"})
rows = results["final_scores"]

#  plot
COLORS = {FR: "#2a78d6", ES: "#eb6834", DE: "#1baf7a"}
MARKERS = {FR: "o", ES: "s", DE: "^"}         # shape as a second cue besides color
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

xs = sorted({r["pivots"] for r in rows})


def panel(ax, metric, label):
    end_labels = []   # [y, text, weight] for direct labels at the right edge
    for src in (FR, ES, DE):
        pts = [r for r in rows if r["source"] == src]
        # individual chains, faint
        ax.scatter([r["pivots"] + {FR: -0.08, ES: 0, DE: 0.08}[src] for r in pts],
                   [r[metric] for r in pts], s=22, color=COLORS[src], alpha=0.35,
                   marker=MARKERS[src], linewidths=0, zorder=2)
        # mean per pivot count
        means = [sum(r[metric] for r in pts if r["pivots"] == x) /
                 max(1, sum(1 for r in pts if r["pivots"] == x)) for x in xs]
        ax.plot(xs, means, color=COLORS[src], lw=2, marker=MARKERS[src], ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=NAMES[src], zorder=3)
        end_labels.append([means[-1], NAMES[src], "normal"])

    overall = [sum(r[metric] for r in rows if r["pivots"] == x) /
               sum(1 for r in rows if r["pivots"] == x) for x in xs]
    ax.plot(xs, overall, color=INK, lw=2, ls="--", label="Mean of all chains", zorder=4)
    end_labels.append([overall[-1], "Mean", "bold"])

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x}\n({'direct' if x == 0 else f'{x+1} hops'})" for x in xs])
    ax.set_xlabel("Number of pivot languages", color=MUTED, fontsize=9)
    ax.set_ylabel(f"{label} (vs. English reference)", color=MUTED, fontsize=9)
    ax.set_title(label, loc="left", fontsize=10, color=INK)
    ax.set_ylim(bottom=0)
    gap = 0.055 * ax.get_ylim()[1]
    end_labels.sort()
    orig_mean = sum(l[0] for l in end_labels) / len(end_labels)
    for i in range(1, len(end_labels)):
        end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + gap)
    shift = orig_mean - sum(l[0] for l in end_labels) / len(end_labels)   # keep the group centred
    for l in end_labels:
        l[0] += shift
    for y, text, weight in end_labels:
        ax.text(xs[-1] + 0.12, y, text, va="center", fontsize=9, color=INK, fontweight=weight)
    ax.set_xlim(xs[0] - 0.3, xs[-1] + 0.6)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)


fig, (ax_bleu, ax_chrf) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200)
panel(ax_bleu, "bleu", "BLEU")
panel(ax_chrf, "chrf", "chrF")
ax_bleu.legend(title="Source language", frameon=False, fontsize=8, title_fontsize=8,
               loc="lower left", labelcolor=INK)
fig.suptitle("Translation quality vs. number of pivots (OPUS-MT cascade, FLORES devtest)",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.text(0.01, 0.01, "Faint points: individual chains. Lines: mean per pivot count.",
         fontsize=7, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(OUT_DIR / "quality_vs_pivots.png")
print("saved", OUT_DIR / "quality_vs_pivots.png")