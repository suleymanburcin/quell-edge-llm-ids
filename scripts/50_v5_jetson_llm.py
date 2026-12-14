#!/usr/bin/env python3
"""v5 on-device evaluation of a deployed decoder detector (GGUF through llama.cpp llama-server + trained head).

Start llama-server first (50_v5_jetson_run.sh does this), then e.g.
  python3 50_v5_jetson_llm.py --model-dir B/edge_iiotset_s42/qwen15 --tag q8_0 --limit 1000 --out B/results
  python3 50_v5_jetson_llm.py --model-dir B/edge_iiotset_s42/qwen15 --tag q8_0 --ids-from B/nbaiot_s42/qwen15/subset.jsonl \
          --limit 300 --endpoint completion --out B/results          (cost at N-BaIoT lengths; cost only)
  ... --concurrency 4   (K parallel requests to a server started with -np K: batched throughput)

Accuracy mode (no --ids-from): macro-F1 of the deployed detector on every k-th row of the 3,002-record device subset,
agreement with the FP16 merged model on the same rows (hf_fp16_pred, computed on the workstation), batch-1 latency.
Cost mode (--ids-from): latency / power at the real token lengths of another dataset (cost depends on length, not weights).
Power: tegrastats VDD_IN; energy gross and net of the idle baseline (results/idle_power.json).
The head is linear without bias, so the argmax is invariant to any L2 normalisation of the pooled embedding."""
import argparse, json, sys, threading, time, urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v5_jetson_power as P

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True); ap.add_argument("--tag", required=True, help="f16 | q8_0 | q4_k_m")
ap.add_argument("--out", required=True); ap.add_argument("--url", default="http://127.0.0.1:8088")
ap.add_argument("--limit", type=int, default=1000); ap.add_argument("--warmup", type=int, default=5)
ap.add_argument("--ids-from", default=None); ap.add_argument("--concurrency", type=int, default=1)
ap.add_argument("--endpoint", default="embedding", choices=["embedding", "completion"])
ap.add_argument("--server-pid", type=int, default=None); ap.add_argument("--ubatch", type=int, default=None)
ap.add_argument("--name", default=None, help="output file name (default derived from model, tag, source, concurrency)")
a = ap.parse_args()

MD = Path(a.model_dir); OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
meta = json.load(open(MD / "meta.json")); classes = np.array(meta["classes"]); head = np.load(MD / "head.npy")
COST = a.ids_from is not None
src = Path(a.ids_from) if COST else MD / "subset.jsonl"
allrows = [json.loads(l) for l in open(src)]
rows = [allrows[i] for i in P.every_kth(len(allrows), a.limit)]
IDLE = P.idle_w(OUT)


def post(path, body):
    req = urllib.request.Request(a.url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


def embed(ids):
    if a.endpoint == "completion":       # causal prefill in ubatch chunks, cost only
        r = post("/completion", {"prompt": ids, "n_predict": 0, "cache_prompt": False})
        n = (r.get("timings") or {}).get("prompt_n")
        assert n is None or n >= len(ids) - 1, f"prompt only partly processed: {n}/{len(ids)}"
        return None
    r = post("/embedding", {"content": ids})
    e = np.asarray(r[0]["embedding"] if isinstance(r, list) else r["embedding"], dtype=np.float32)
    return e[-1] if e.ndim == 2 else e


def vmhwm(pid):
    try:
        st ={l.split(":")[0]: l.split(":")[1].strip() for l in open(f"/proc/{pid}/status")}
        return dict(server_vmhwm_mb=round(int(st["VmHWM"].split()[0]) / 1024), server_vmrss_mb=round(int(st["VmRSS"].split()[0]) / 1024))
    except Exception:
        return {}


for r in rows[:a.warmup]:
    embed(r["ids"])
if not COST and a.endpoint == "embedding":
    h = embed(rows[0]["ids"]); assert h.shape[0] == head.shape[1], f"hidden {h.shape} vs head {head.shape}"

preds = [None] * len(rows); lat = [None] * len(rows)
if a.concurrency == 1:
    with P.Power(f"llm_{a.tag}", IDLE) as pw:
        t0 = time.time()
        for k, r in enumerate(rows):
            t = time.perf_counter(); h = embed(r["ids"]); lat[k] = (time.perf_counter() - t) * 1000
            if h is not None:
                preds[k] = classes[int(np.argmax(head @ h))]
            if k % 200 == 0:
                print(f"  {k}/{len(rows)}  {lat[k]:.0f} ms ({len(r['ids'])} tok)", flush=True)
        wall = time.time() - t0
else:                                   # K workers, each sends its share of the rows back-to-back
    lock = threading.Lock(); nxt = [0]

    def worker():
        while True:
            with lock:
                k = nxt[0]; nxt[0] += 1
            if k >= len(rows):
                return
            t = time.perf_counter(); h = embed(rows[k]["ids"]); lat[k] = (time.perf_counter() - t) * 1000
            if h is not None:
                preds[k] = classes[int(np.argmax(head @ h))]
    with P.Power(f"llm_{a.tag}_c{a.concurrency}", IDLE) as pw:
        t0 = time.time(); th = [threading.Thread(target=worker) for _ in range(a.concurrency)]
        [x.start() for x in th]; [x.join() for x in th]; wall = time.time() - t0

lat = np.array(lat); ntok = np.array([len(r["ids"]) for r in rows]); thr = len(rows) / wall
res = dict(tag=a.tag, model=meta["model"], detector_dataset=meta["dataset"], seed=meta["seed"], max_len=meta["max_len"],
           n=len(rows), source=str(src.relative_to(src.parents[2])), mode="cost" if COST else "accuracy",
           endpoint=a.endpoint, concurrency=a.concurrency, ubatch=a.ubatch,
           latency_ms=dict(mean=round(float(lat.mean()), 1), p50=round(float(np.percentile(lat, 50)), 1),
                           p95=round(float(np.percentile(lat, 95)), 1)),
           throughput_per_s=round(thr, 2), wall_s=round(wall, 1),
           prompt_tokens=dict(mean=round(float(ntok.mean()), 1), p50=float(np.percentile(ntok, 50)), max=int(ntok.max())),
           power=pw.res, idle_w=IDLE)
per_rec_ms = (1000 / thr) if a.concurrency > 1 else float(lat.mean())
res["energy_per_record"] = P.energy(pw.res, per_rec_ms); res["energy_basis_ms"] = round(per_rec_ms, 2)
if a.server_pid:
    res.update(vmhwm(a.server_pid))
if not COST and a.endpoint == "embedding":
    yt = [r["label"] for r in rows]; hf = [r["hf_fp16_pred"] for r in rows]
    res.update(metrics=P.macro_f1_both(yt, list(preds), meta["classes_all"]),
               fp16_merged_on_same_rows=P.macro_f1_both(yt, hf, meta["classes_all"]),
               agreement_with_fp16_merged=round(float(np.mean(np.array(preds) == np.array(hf))), 4))
lcc = MD / "llama_cpp_commit.txt"
res["llama_cpp_commit_export"] = lcc.read_text().strip() if lcc.exists() else None
sub = "" if not COST else "_len-" + src.parts[-3].replace("_s42", "")
name = a.name or f"llm_{meta['dataset']}_{MD.name}_{a.tag}{sub}_c{a.concurrency}.json"
json.dump(res, open(OUT / name, "w"), indent=1); print(json.dumps(res)[:1500]); print("->", OUT / name)
