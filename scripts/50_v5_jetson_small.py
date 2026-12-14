#!/usr/bin/env python3
"""v5 on-device accuracy and cost of the small detectors: RF, XGBoost, MLP (scikit-learn / XGBoost native / ONNX Runtime)
and the ModernBERT encoder (ONNX Runtime; CPU, and GPU when the CUDA execution provider is installed).

  python3 50_v5_jetson_small.py --bundle ~/jetson_bundle_v5 [--datasets edge_iiotset,ciciot2023,nbaiot] [--n1 500]

Classical: macro-F1 on all 3,002/3,173/3,003 device records (must equal the workstation ONNX parity check in
export_report.json), batch-1 latency over n1 single-row calls, batched throughput (all rows per call), power, energy,
process peak RSS. ModernBERT: the same serialized text as the LLM (qwen15/subset.jsonl "text"; the serializer and feature
list are asserted identical), its own tokenizer and max_len; batch 1 without padding (deployment setting) on every k-th
device record, and batch 16 throughput. Output: results/small_<dataset>.json."""
import argparse, json, os, platform, resource, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import v5_jetson_power as P

ap = argparse.ArgumentParser()
ap.add_argument("--bundle", required=True); ap.add_argument("--datasets", default="edge_iiotset,ciciot2023,nbaiot")
ap.add_argument("--n1", type=int, default=500); ap.add_argument("--threads", type=int, default=os.cpu_count())
ap.add_argument("--mb-limit", type=int, default=300, help="ModernBERT batch-1 records per provider (every k-th)")
ap.add_argument("--skip-modernbert", action="store_true")
ap.add_argument("--only-modernbert", action="store_true")
ap.add_argument("--tag", default="")
a = ap.parse_args()
B = Path(a.bundle); OUT = B / "results"; OUT.mkdir(exist_ok=True); IDLE = P.idle_w(OUT)

import joblib, sklearn, xgboost as xgb
import onnxruntime as ort

MIN_S = 10.0
peak_mb = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def bench(tag, predict, X, n1):
    for i in range(10):
        predict(X[i:i + 1])
    lat = []                                     # at least n1 calls and at least MIN_S seconds, so the power average has samples
    with P.Power(tag + "_b1", IDLE) as p1:
        t_end = time.perf_counter() + MIN_S; i = 0
        while i < n1 or time.perf_counter() < t_end:
            r = X[i % len(X)][None, :]; t = time.perf_counter(); predict(r); lat.append((time.perf_counter() - t) * 1000); i += 1
    reps = 0
    with P.Power(tag + "_bat", IDLE) as p2:
        t = time.perf_counter()
        while reps * len(X) < 5000 or time.perf_counter() - t < MIN_S:
            predict(X); reps += 1
        dt = time.perf_counter() - t
    lat = np.array(lat); thr = reps * len(X) / dt
    return dict(batch1_latency_ms=dict(mean=round(float(lat.mean()), 3), p50=round(float(np.percentile(lat, 50)), 3),
                                       p95=round(float(np.percentile(lat, 95)), 3)),
                batch1_energy=P.energy(p1.res, float(lat.mean())), power_batch1=p1.res,
                batched_throughput_per_s=round(float(thr), 1), batched_energy_per_record=P.energy(p2.res, 1000 / thr),
                power_batched=p2.res)


def ort_sess(path, provider):
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads; so.inter_op_num_threads = 1
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if provider == "cuda" else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), so, providers=prov)


providers = ["cuda"] if a.only_modernbert else ["cpu"]   # GPU pass: run with PYTHONPATH=~/ortgpu (onnxruntime-gpu)
env = dict(device=platform.node(), machine=platform.machine(), threads=a.threads, sklearn=sklearn.__version__,
           xgboost=xgb.__version__, onnxruntime=ort.__version__, ort_providers=ort.get_available_providers(), idle_w=IDLE)

for ds in a.datasets.split(","):
    D = B / f"{ds}_s42"; C = D / "classic"
    meta = json.load(open(C / "classes.json")); cls = np.array(meta["classes"]); lab = meta["classes_all"]
    X = np.load(C / "X_device.npy").astype(np.float32); y = np.load(C / "y_device.npy", allow_pickle=True).astype(str)
    rep = json.load(open(D / "export_report.json"))
    res = dict(env, dataset=ds, n_device=int(len(X)), n_features=int(X.shape[1]), classic={}, modernbert={})
    out = OUT / f"small_{ds}{a.tag}.json"
    save = lambda: json.dump(res, open(out, "w"), indent=1)
    for det in ([] if a.only_modernbert else ["rf", "xgb", "mlp"]):
        r = {}
        try:      # the pickled Python model can fail to load across library versions (numpy 2 -> 1.26); ONNX is the deployed path
            d = joblib.load(C / f"{det}.joblib"); m = d["model"]; dcls = np.asarray(d["classes"]).astype(str)
            assert list(dcls) == list(cls), f"{det}: class order differs from classes.json"
            if "n_jobs" in m.get_params():
                m.set_params(n_jobs=a.threads)
            pr = (lambda Z, m=m: m.predict_proba(Z).argmax(1))
            f1_py = P.macro_f1_both(y, cls[pr(X)], lab)["macro_f1_all"]
            r["python"] = dict(macro_f1=f1_py, **bench(f"{ds}_{det}_py", pr, X, a.n1))
        except Exception as e:
            r["python_error"] = f"{type(e).__name__}: {e}"[:300]; print(ds, det, "python model not loaded:", r["python_error"], flush=True)
        s = ort_sess(C / f"{det}.onnx", "cpu"); iname = s.get_inputs()[0].name
        po = (lambda Z, s=s, iname=iname: next(o for o in s.run(None, {iname: Z})
                                               if getattr(o, "ndim", 0) == 2 and o.shape[1] == len(cls)).argmax(1))
        r["onnx_cpu"] = dict(macro_f1=P.macro_f1_both(y, cls[po(X)], lab)["macro_f1_all"], **bench(f"{ds}_{det}_ort", po, X, a.n1))
        r["workstation_onnx_macro_f1"] = rep["classic"][det]["onnx_macro_f1_device"]
        r["model_file_mb"] = round((C / f"{det}.onnx").stat().st_size / 2 ** 20, 2)
        res["classic"][det] = r; res["peak_rss_mb"] = peak_mb(); save(); print(ds, det, json.dumps(r)[:300], flush=True)
    if a.skip_modernbert:
        continue
    mm = json.load(open(D / "modernbert" / "meta.json")); qm = json.load(open(D / "qwen15" / "meta.json"))
    assert mm["ser"] == qm["ser"] and mm["feats"] == qm["feats"], "serializer / features differ between encoder and LLM"
    ML = int(mm["max_len"]); tjson = str(D / "modernbert" / "tokenizer" / "tokenizer.json")
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tjson); tok.enable_truncation(ML); tok.no_padding()
    except Exception as e:                       # older tokenizers: go through transformers' fast-tokenizer wrapper
        print("tokenizers.Tokenizer failed:", e, "-> PreTrainedTokenizerFast")
        from transformers import PreTrainedTokenizerFast
        hf = PreTrainedTokenizerFast(tokenizer_file=tjson)

        class _T:
            def encode(self, t):
                e = hf(t, truncation=True, max_length=ML)
                return type("E", (), dict(ids=e["input_ids"], attention_mask=e["attention_mask"]))
        tok = _T()
    rows = [json.loads(l) for l in open(D / "qwen15" / "subset.jsonl")]
    mcls = np.array(mm["classes"])
    enc = lambda t: tok.encode(t)
    for prov in providers:
        s = ort_sess(D / "modernbert" / "model.onnx", prov)
        run1 = lambda e: s.run(None, {"input_ids": np.array([e.ids], dtype=np.int64),
                                      "attention_mask": np.array([e.attention_mask], dtype=np.int64)})[0]
        sel = P.every_kth(len(rows), a.mb_limit); E = [enc(rows[i]["text"]) for i in sel]
        for e in E[:5]:
            run1(e)
        lat, pred = [], []
        with P.Power(f"{ds}_mb_{prov}_b1", IDLE) as p1:
            for e in E:
                t = time.perf_counter(); z = run1(e); lat.append((time.perf_counter() - t) * 1000); pred.append(mcls[int(z.argmax())])
        lat = np.array(lat); yt = [rows[i]["label"] for i in sel]
        r = dict(provider=prov, n=len(sel), max_len=ML, tokens_mean=round(float(np.mean([len(e.ids) for e in E])), 1),
                 macro_f1_on_rows=P.macro_f1_both(yt, pred, lab)["macro_f1_all"],
                 batch1_latency_ms=dict(mean=round(float(lat.mean()), 1), p50=round(float(np.percentile(lat, 50)), 1),
                                        p95=round(float(np.percentile(lat, 95)), 1)),
                 batch1_energy=P.energy(p1.res, float(lat.mean())), power_batch1=p1.res)
        res["modernbert"][prov] = r; save()                         # keep batch 1 even if the batched test fails
        # batch 16 at Edge/CICIoT lengths; batch 4 at N-BaIoT lengths (batch 16 x 1,680 tokens exhausted the 7.4 GiB
        # board on 13 Dec: process killed by the kernel OOM killer at 4.35 GB RSS)
        bs = 16 if ML <= 512 else 4; n_b = min(len(E), 160); r["batched_bs"] = bs
        with P.Power(f"{ds}_mb_{prov}_bat", IDLE) as p2:
            t0 = time.perf_counter()
            for st in range(0, n_b, bs):
                chunk = E[st:st + bs]; L = max(len(e.ids) for e in chunk)
                ids = np.array([e.ids + [0] * (L - len(e.ids)) for e in chunk], dtype=np.int64)
                am = np.array([e.attention_mask + [0] * (L - len(e.ids)) for e in chunk], dtype=np.int64)
                s.run(None, {"input_ids": ids, "attention_mask": am})
            dt = time.perf_counter() - t0
        thr = n_b / dt
        r.update(batched_throughput_per_s=round(thr, 2), batched_energy_per_record=P.energy(p2.res, 1000 / thr), power_batched=p2.res)
        res["modernbert"][prov] = r; res["peak_rss_mb"] = peak_mb(); save(); print(ds, "modernbert", prov, json.dumps(r)[:300], flush=True)
    res["modernbert"]["workstation_onnx_macro_f1_device"] = rep.get("encoder", {}).get("modernbert", {}).get("onnx_macro_f1")
    res["modernbert"]["onnx_file_mb"] = round((D / "modernbert" / "model.onnx").stat().st_size / 2 ** 20, 1)
    save(); print("->", out)
