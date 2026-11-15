"""Shared pivot-chain evaluation for RQ1 (OPUS-MT cascade) and RQ3 (LLM).

Both systems run the SAME chains on the SAME FLORES+ devtest sentence ids and write
the same results.json, so common/analyze_chains.py can compare them directly.

What gets measured for every chain:
  * every hop's output vs. the FLORES+ reference in that hop's language (BLEU, chrF, COMET;
    COMET always uses the ORIGINAL source sentence, so it measures drift from the start);
  * the same direction run on CLEAN FLORES+ input ("baseline"), so for hop k we can split
    in-chain quality into "the model's own error" vs. "penalty from noisy input";
  * final-output scores relative to the direct chain from the same source language.
"""
import csv, json, random, time
from pathlib import Path

import sacrebleu
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]

FR, ES, DE, EN = "fr", "es", "de", "en"
FLORES = {FR: "fra_Latn", ES: "spa_Latn", DE: "deu_Latn", EN: "eng_Latn"}
NAMES = {FR: "French", ES: "Spanish", DE: "German", EN: "English"}

# Every chain ends in English. Pivots = languages strictly between source and EN.
CHAINS = [
    # 0 pivots (direct)
    [FR, EN], [ES, EN], [DE, EN],
    # 1 pivot
    [FR, ES, EN], [FR, DE, EN], [ES, FR, EN], [ES, DE, EN], [DE, FR, EN], [DE, ES, EN],
    # 2 pivots
    [FR, ES, DE, EN], [FR, DE, ES, EN], [ES, FR, DE, EN],
    [ES, DE, FR, EN], [DE, FR, ES, EN], [DE, ES, FR, EN],
    # No 3-pivot chains: with only 3 non-English languages they would have to revisit a
    # language (e.g. fr>es>de>es>en), which is a round trip, not an additional pivot.
]
# Chains exported for MQM (keep annotation load manageable: 3 chains x N_MQM sentences).
MQM_CHAINS = [[FR, EN], [FR, ES, EN], [FR, ES, DE, EN]]

N_EVAL = 200      # sentences scored with BLEU / chrF / COMET
N_MQM = 30        # subset exported for MQM (same ids for every system)
SEED = 13
COMET_MODEL = "Unbabel/wmt22-comet-da"


def name(chain):
    return " > ".join(chain)


def load_env():
    # Pick up HF_TOKEN (FLORES+ is gated) and OPENAI_API_KEY from <repo>/.env if present.
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def load_flores(n=N_EVAL, langs=tuple(FLORES)):
    """Align languages by FLORES id (not row position) and take the first n ids."""
    tables = {l: {r["id"]: r["text"] for r in load_dataset("openlanguagedata/flores_plus", FLORES[l],
                                                              split="devtest")} for l in langs}
    ids = sorted(set.intersection(*(set(t) for t in tables.values())))[:n]
    return ids, {l: [tables[l][i] for i in ids] for l in langs}


def run_chains(chains, data, translate_batch):
    """translate_batch(list[str], src, tgt) -> list[str].
    Returns ({chain name: [outputs per position, position 0 = source]},
             {"s>t": outputs on clean FLORES input}) — shared prefixes are translated once."""
    cache = {}

    def run(prefix):
        key = tuple(prefix)
        if key not in cache:
            if len(prefix) == 1:
                cache[key] = data[prefix[0]]
            else:
                prev = run(prefix[:-1])
                t0 = time.time()
                cache[key] = translate_batch(prev, prefix[-2], prefix[-1])
                print(f"  {name(prefix):24s} ({time.time() - t0:.0f}s)", flush=True)
        return cache[key]

    outputs = {name(c): [run(c[:k + 1]) for k in range(len(c))] for c in chains}
    directions = sorted({(c[k - 1], c[k]) for c in chains for k in range(1, len(c))})
    print("  clean-input baselines:", flush=True)
    baselines = {f"{s}>{t}": run([s, t]) for s, t in directions}   # [s, t] on gold input
    return outputs, baselines


def comet_scores(items, use_comet=True):
    """items: list of (src, mt, ref) -> list of scores (None if COMET unavailable). Deduplicated."""
    if not use_comet or not items:
        return [None] * len(items)
    try:
        from comet import download_model, load_from_checkpoint
    except ImportError:
        print("COMET not installed (pip install unbabel-comet); skipping COMET.")
        return [None] * len(items)
    import torch
    uniq = list(dict.fromkeys(items))
    model = load_from_checkpoint(download_model(COMET_MODEL))
    cuda = torch.cuda.is_available()
    # num_workers=1 off-CUDA: COMET forces a "fork" DataLoader context on Macs, which
    # newer PyTorch rejects when num_workers=0.
    pred = model.predict([{"src": s, "mt": m, "ref": r} for s, m, r in uniq], batch_size=32,
                         gpus=1 if cuda else 0, num_workers=None if cuda else 1, progress_bar=True)
    lookup = dict(zip(uniq, pred.scores))
    return [lookup[it] for it in items]


def _mean(xs):
    return round(sum(xs) / len(xs), 4) if xs and xs[0] is not None else None


def score_all(chains, data, outputs, baselines, use_comet=True):
    """Per-hop rows (in-chain vs clean-input baseline), per-sentence scores, final rows."""
    seg, comet_items, comet_keys = {}, [], []
    for c in chains:
        n = name(c)
        for k in range(1, len(c)):
            hyp, ref = outputs[n][k], data[c[k]]
            seg[(n, k)] = {"chrf": [round(sacrebleu.sentence_chrf(h, [r]).score, 2) for h, r in zip(hyp, ref)]}
            for i, (s, h, r) in enumerate(zip(data[c[0]], hyp, ref)):
                comet_items.append((s, h, r)); comet_keys.append(((n, k), i))
    for d, hyp in baselines.items():
        s_, t_ = d.split(">")
        seg[("baseline", d)] = {"chrf": [round(sacrebleu.sentence_chrf(h, [r]).score, 2)
                                         for h, r in zip(hyp, data[t_])]}
        for i, (s, h, r) in enumerate(zip(data[s_], hyp, data[t_])):
            comet_items.append((s, h, r)); comet_keys.append((("baseline", d), i))

    scores = comet_scores(comet_items, use_comet)
    for (key, i), v in zip(comet_keys, scores):
        seg[key].setdefault("comet", [None] * len(data[EN]))[i] = v

    base_rows = {}
    for d, hyp in baselines.items():
        t_ = d.split(">")[1]
        base_rows[d] = {"direction": d, "bleu": round(sacrebleu.corpus_bleu(hyp, [data[t_]]).score, 2),
                        "chrf": round(sacrebleu.corpus_chrf(hyp, [data[t_]]).score, 2),
                        "comet": _mean(seg[("baseline", d)].get("comet"))}

    hop_rows = []
    for c in chains:
        n = name(c)
        for k in range(1, len(c)):
            hyp, ref = outputs[n][k], data[c[k]]
            b = base_rows[f"{c[k - 1]}>{c[k]}"]
            row = {"chain": n, "source": c[0], "pivots": len(c) - 2, "hop": k,
                   "direction": f"{c[k - 1]}>{c[k]}", "final": k == len(c) - 1,
                   "bleu": round(sacrebleu.corpus_bleu(hyp, [ref]).score, 2),
                   "chrf": round(sacrebleu.corpus_chrf(hyp, [ref]).score, 2),
                   "comet": _mean(seg[(n, k)].get("comet")),
                   "clean_bleu": b["bleu"], "clean_chrf": b["chrf"], "clean_comet": b["comet"]}
            # Penalty for being fed machine-translated input instead of real text (0 at hop 1).
            # NB: in-chain COMET uses the original source, the clean baseline its own input,
            # so the COMET penalty also includes drift from the start of the chain.
            for m in ("bleu", "chrf", "comet"):
                row[f"input_penalty_{m}"] = (round(row[f"clean_{m}"] - row[m], 4)
                                             if row[m] is not None and row[f"clean_{m}"] is not None else None)
            hop_rows.append(row)

    final_rows = [dict(r) for r in hop_rows if r["final"]]
    direct = {r["source"]: r for r in final_rows if r["pivots"] == 0}
    for r in final_rows:
        d = direct.get(r["source"])
        for m in ("bleu", "chrf", "comet"):
            r[f"rel_{m}"] = round(r[m] / d[m], 4) if d and r[m] is not None and d[m] else None
    return hop_rows, final_rows, list(base_rows.values()), seg


def export_mqm(out_dir, data, outputs, chains=MQM_CHAINS, n=N_MQM, seed=SEED):
    """Same sentence ids for every chain and every system; rows shuffled, chain names hidden."""
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(data[EN])), n))
    items = [{"sent": i, "chain": name(c), "source": data[c[0]][i], "reference": data[c[-1]][i],
              "translation": outputs[name(c)][-1][i]} for c in chains for i in idx]
    rng.shuffle(items)
    err_cols = [f"error{j}_{f}" for j in range(1, 6) for f in ("category", "severity", "span")]
    with open(out_dir / "mqm_annotation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "source", "reference", "translation", *err_cols, "notes"])
        for k, it in enumerate(items):
            w.writerow([k, it["source"], it["reference"], it["translation"], *[""] * len(err_cols), ""])
    with open(out_dir / "mqm_key.csv", "w", newline="", encoding="utf-8") as f:   # don't open while annotating
        w = csv.writer(f); w.writerow(["item", "sent_index", "chain"])
        for k, it in enumerate(items):
            w.writerow([k, it["sent"], it["chain"]])
    return idx


def _csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def evaluate(system, translate_batch, out_dir, meta=None, chains=CHAINS, n=N_EVAL, use_comet=True):
    """Run all chains + baselines, score, export MQM, write CSVs and results.json."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    load_env()
    ids, data = load_flores(n)
    print(f"{system}: {len(chains)} chains on {len(ids)} FLORES+ devtest sentences")
    outputs, baselines = run_chains(chains, data, translate_batch)
    with open(out_dir / "raw_translations.json", "w", encoding="utf-8") as f:   # saved before scoring
        json.dump({"outputs": outputs, "baselines": baselines}, f, ensure_ascii=False, indent=1)

    hop_rows, final_rows, base_rows, seg = score_all(chains, data, outputs, baselines, use_comet)
    mqm_idx = export_mqm(out_dir, data, outputs)
    _csv(out_dir / "hop_scores.csv", hop_rows)
    _csv(out_dir / "final_scores.csv", final_rows)
    _csv(out_dir / "baselines.csv", base_rows)

    results = {
        "system": system, "meta": dict(meta or {}, date=time.strftime("%Y-%m-%d"), n_eval=len(ids),
                                       comet_model=COMET_MODEL if use_comet else None),
        "flores_ids": ids, "mqm_sent_index": mqm_idx, "references": data,
        "chains": {name(c): {"path": c, "steps": outputs[name(c)],
                             "segment": {str(k): seg[(name(c), k)] for k in range(1, len(c))}}
                   for c in chains},
        "baselines": {d: {"text": t, "segment": seg[("baseline", d)]} for d, t in baselines.items()},
        "hop_scores": hop_rows, "final_scores": final_rows, "baseline_scores": base_rows,
    }
    with open(out_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)

    print(f"\n{'chain':24s} {'piv':>3} {'BLEU':>6} {'chrF':>6} {'COMET':>7} {'relBLEU':>8} {'relCOMET':>9}")
    for r in final_rows:
        print(f"{r['chain']:24s} {r['pivots']:>3} {r['bleu']:>6} {r['chrf']:>6} {str(r['comet']):>7} "
              f"{str(r['rel_bleu']):>8} {str(r['rel_comet']):>9}")
    print(f"\nSaved to {out_dir}: results.json, hop_scores.csv, final_scores.csv, baselines.csv, "
          f"raw_translations.json, mqm_annotation.csv (+ mqm_key.csv)")
    return results
