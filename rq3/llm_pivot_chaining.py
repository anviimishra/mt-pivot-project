# RQ3: the RQ1 pivot chains, run through an LLM (one prompt per hop).
#
# Chains, FLORES+ sentences, scoring (BLEU / chrF / COMET per hop + clean-input baselines),
# MQM export and output format are shared with RQ1 (common/pivot_eval.py), so
# `python common/analyze_chains.py outputs/rq1_opus outputs/rq3_llm` compares the two.
#
# Keys: put OPENAI_API_KEY=sk-... and HF_TOKEN=hf_... in <repo>/.env (git-ignored).
#
# Earlier Hindi>German run (3 chains): results are in outputs/llm/ and analysed by
# rq3/analyze_llm_chains.py.
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.pivot_eval import NAMES, evaluate, load_env  # noqa: E402

MODEL = "gpt-4o-mini"
BASE_URL = None                   # leave None for OpenAI; set a URL for an OpenAI-compatible host (e.g. one serving Llama)
WORKERS = 8                       # parallel requests
OUT_DIR = ROOT / "outputs" / "rq3_llm"
CACHE = OUT_DIR / f"cache_{MODEL}.json"   # (src, tgt, text) -> translation; reruns don't re-pay
SYSTEM = "You are a professional translator. Output only the translation, with no notes or quotation marks."

load_env()
from openai import OpenAI, BadRequestError  # noqa: E402
USE_TEMPERATURE = True   # temperature=0 for repeatable output; some reasoning models refuse it
_client, _lock = None, threading.Lock()


def client():
    global _client
    if _client is None:
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set. Put it in <repo>/.env or export it in your shell.")
        _client = OpenAI(base_url=BASE_URL) if BASE_URL else OpenAI()
    return _client


def call_llm(prompt, retries=6):
    global USE_TEMPERATURE
    for attempt in range(retries):
        try:
            extra = {"temperature": 0} if USE_TEMPERATURE else {}
            r = client().chat.completions.create(model=MODEL, **extra,
                                                 messages=[{"role": "system", "content": SYSTEM},
                                                           {"role": "user", "content": prompt}])
            return r.choices[0].message.content.strip()
        except BadRequestError as e:
            if USE_TEMPERATURE and "temperature" in str(e):
                print(f"  note: {MODEL} does not accept temperature=0; using its default "
                      "(outputs may vary slightly between runs; say so in the report)")
                USE_TEMPERATURE = False
                continue
            raise                                  # wrong model name, bad key etc.: stop and show it
        except Exception as e:                     # rate limits, timeouts: wait and retry
            wait = 2 ** attempt
            print(f"    API error ({type(e).__name__}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("API kept failing; check your key, model name and quota.")


cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def save_cache():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with _lock:
        tmp = CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        tmp.replace(CACHE)


def translate_one(text, src, tgt):
    key = f"{src}>{tgt}\t{text}"
    if key not in cache:
        out = call_llm(f"Translate the following {NAMES[src]} text into {NAMES[tgt]}.\n\n{text}")
        with _lock:
            cache[key] = out
    return cache[key]


def translate(sents, src, tgt):
    with ThreadPoolExecutor(WORKERS) as pool:
        out = list(pool.map(lambda s: translate_one(s, src, tgt), sents))
    save_cache()
    return out


if __name__ == "__main__":
    try:
        evaluate(f"LLM ({MODEL})", translate, OUT_DIR,
                 meta={"model": MODEL, "base_url": BASE_URL, "system_prompt": SYSTEM,
                       "user_prompt": "Translate the following {src} text into {tgt}.\\n\\n{text}"})
    finally:
        save_cache()
    # record whether temperature 0 was actually honoured (only known after the calls)
    res = OUT_DIR / "results.json"
    if res.exists():
        R = json.loads(res.read_text(encoding="utf-8"))
        R["meta"]["temperature_0"] = USE_TEMPERATURE
        res.write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"temperature 0 used: {USE_TEMPERATURE}")
