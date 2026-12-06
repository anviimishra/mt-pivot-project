# RQ1: how does quality change with the number of pivot languages?
# OPUS-MT (Marian) cascade: one pretrained bilingual model per direction, chained.
# Chains, sentences, scoring and output format are shared with the RQ3 LLM run
# (common/pivot_eval.py), so the two systems can be compared directly with
# common/analyze_chains.py.
import sys
from pathlib import Path

import torch
from transformers import MarianMTModel, MarianTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.pivot_eval import FR, ES, DE, EN, evaluate  # noqa: E402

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


if __name__ == "__main__":
    evaluate("OPUS-MT cascade", translate, OUT_DIR,
             meta={"models": {f"{s}>{t}": m for (s, t), m in MODELS.items()}, "decoding": "greedy"})
    # Plots (BLEU / chrF / COMET, per source language and vs. the LLM) are made by
    #   python common/analyze_chains.py outputs/rq1_opus [outputs/rq3_llm]
