#!/usr/bin/env python3
"""QUELL v5 step 36 — norm-bounded, attacker-constrained HopSkipJump (reviewer R4.3) on the SAVED v5 detectors.

Threat model
  * decision-based black box on the BINARY decision (predicted class == benign vs any attack class);
  * the attacker changes only attacker-controllable numeric fields (CTRL below, or QUELL_CTRL); every other field of
    the record is fixed;
  * domain projection: each controllable value is clipped to the training range of the seed's training rows (widened
    to contain the record's own value) and integer-valued fields are rounded; LLM / encoder inputs are serialized with
    the identical formatter as training (format-controlled);
  * NORM BOUND as a constraint: L-inf budget b in units of the training std sigma (b in QUELL_HSJ_BUDGETS, default
    0.1, 0.3, 1.0). HopSkipJump (Chen et al., IEEE S&P 2020; ART, norm=inf) runs in sigma-scaled coordinates, so its
    L-inf distance is the budget metric. For each budget the adversarial DELTA is clipped to the budget box
    [-b*sigma, +b*sigma] (integer fields truncated toward the original value, so the box is never left), the clipped
    record is re-queried, and success means that the CLIPPED record is predicted benign. No post-hoc filtering.
  * valid adversarial start: the closest (L-inf/sigma) benign TRAINING record, with its controllable fields
    transplanted into the attacked record and projected to the domain, among QUELL_HSJ_INIT_CANDIDATES nearest
    candidates (one batch of queries). If none is predicted benign, ART's random initialisation (init_size draws) is
    tried; records with no valid start are counted (n_no_valid_start) and are failures at every budget.
  * attack records: QUELL_HSJ_N (default 300) attack records of the fixed v5 evaluation subset (rng seed 7); those
    already predicted benign are excluded and counted. Success rate per budget with Wilson 95 % CI over attacked
    records; median queries per record (all black-box rows, including start search and budget checks).
  * per-record time limit QUELL_HSJ_TIMEOUT s (default 600); on time-out the valid start (if any) is used as the HSJ
    result and the record is flagged. LLM/encoder queries are memoised per serialized text (deterministic oracle).
  * resumable: per-record results are appended to results/v5/hsj_progress/<ds>_s<seed>_<det>_<cfg>.jsonl,
    flushed every 10 records.
Output: results/v5/hsj_<ds>_s<seed>.json   runs["<det>|<cfg>"]
ENV: QUELL_DATASET, QUELL_SEED (42), QUELL_DETS (rf,xgb,modernbert,qwen15; mlp also accepted), QUELL_GPU,
     QUELL_HSJ_N (300), QUELL_HSJ_N_LLM (default = QUELL_HSJ_N), QUELL_HSJ_MAX_ITER (50), QUELL_HSJ_MAX_EVAL (1000),
     QUELL_HSJ_INIT_EVAL (100), QUELL_HSJ_INIT_SIZE (1000), QUELL_HSJ_BUDGETS (0.1,0.3,1.0), QUELL_HSJ_TIMEOUT (600),
     QUELL_HSJ_INIT_CANDIDATES (200), QUELL_HSJ_BATCH (256), QUELL_CTRL (comma list override)
Usage:  python scripts/36_v5_hsj.py [--dry-run | --status]
"""
import os, sys, json, time, re, signal
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import quell_v5_lib as L
import numpy as np
import quell_v5 as q

DS = os.environ.get("QUELL_DATASET", "edge_iiotset")
SEED = int(os.environ.get("QUELL_SEED", "42"))
DETS = L.env_list("QUELL_DETS", "rf,xgb,modernbert,qwen15")
N = int(os.environ.get("QUELL_HSJ_N", "300")); N_LLM = int(os.environ.get("QUELL_HSJ_N_LLM", str(N)))
HSJ = dict(max_iter=int(os.environ.get("QUELL_HSJ_MAX_ITER", "50")), max_eval=int(os.environ.get("QUELL_HSJ_MAX_EVAL", "1000")),
           init_eval=int(os.environ.get("QUELL_HSJ_INIT_EVAL", "100")), init_size=int(os.environ.get("QUELL_HSJ_INIT_SIZE", "1000")))
BUDGETS = [float(b) for b in L.env_list("QUELL_HSJ_BUDGETS", "0.1,0.3,1.0")]
TIMEOUT = int(os.environ.get("QUELL_HSJ_TIMEOUT", "600"))
INIT_CAND = int(os.environ.get("QUELL_HSJ_INIT_CANDIDATES", "200"))
BATCH = int(os.environ.get("QUELL_HSJ_BATCH", "256"))
OUT = q.resdir() / f"hsj_{DS}_s{SEED}.json"
PROG = q.resdir() / "hsj_progress"

CTRL = {  # fields the sender of a malicious flow can set without changing its protocol semantics (v4 list minus the
          # raw TCP sequence/ack/checksum fields removed from the v5 feature set)
    "edge_iiotset": ["tcp.len", "icmp.checksum", "icmp.seq_le", "http.content_length", "udp.time_delta",
                     "dns.qry.name.len", "mqtt.len", "mqtt.topic_len", "mbtcp.len", "mbtcp.trans_id"],
    "ciciot2023": ["flow_duration", "Header_Length", "Rate", "Srate", "Duration", "Tot sum", "Min", "Max", "AVG",
                   "Std", "Tot size", "IAT", "Number", "Magnitue", "Radius", "Covariance", "Variance", "Weight"],
    # N-BaIoT: every feature is a damped-window statistic computed by the monitor; the attacker shapes packet sizes
    # and timing, which drive the size (mean/variance/std/magnitude/radius) and jitter statistics. Packet-count
    # weights and two-stream covariance/PCC are kept fixed. This is an APPROXIMATION (the statistics are coupled).
    "nbaiot": r"^(MI_dir|H|HH|HpHp|HH_jit)_L[0-9.]+_(mean|variance|std|magnitude|radius)$",
}


def cfg_tag(n): return f"n{n}_it{HSJ['max_iter']}_ev{HSJ['max_eval']}_ie{HSJ['init_eval']}_is{HSJ['init_size']}"


if "--status" in sys.argv:
    r = L.load_json(OUT, {})
    for k, v in r.get("runs", {}).items():
        print(k, {b: v["success"][b]["rate"] for b in v.get("success", {})}, "attacked", v.get("n_attacked"))
    for p in sorted(PROG.glob(f"{DS}_s{SEED}_*.jsonl")):
        print("progress", p.name, sum(1 for _ in open(p)), "records")
    sys.exit(0)

df = q.load_df(DS); feats, label = q.features(DS, df, "v5"); sub = q.subsets(DS)
y = np.asarray(df[label].astype(str).to_numpy(), dtype=str); benign = q.BENIGN[DS]
tr = sub[f"train_s{SEED}"]; ev = sub["eval"]
PT = L.Perturb(df, feats, tr, "full")
spec = os.environ.get("QUELL_CTRL")
if spec: ctrl = [c for c in spec.split(",") if c in PT.col]
elif isinstance(CTRL.get(DS), str): ctrl = [c for c in PT.num if re.match(CTRL[DS], c)]
else: ctrl = [c for c in CTRL.get(DS, []) if c in PT.col]
assert len(ctrl) >= 3, f"too few controllable numeric features for {DS}: {ctrl}"
J = np.array([PT.col[c] for c in ctrl])                       # positions within PT.num
att_pool = ev[y[ev] != benign]
att_all = np.sort(np.random.default_rng(7).choice(att_pool, min(max(N, N_LLM), len(att_pool)), replace=False))
ben_tr = tr[y[tr] == benign]
zero_sig = [c for c in ctrl if PT.sigma[PT.col[c]] == 0]
L.log(f"{DS} s{SEED}: controllable={len(ctrl)} {ctrl} | zero-sigma (fixed): {zero_sig}")
L.log(f"attack records: {N} (classical) / {N_LLM} (LLM, encoder) | budgets {BUDGETS} sigma (L-inf) | HSJ {HSJ} | "
      f"timeout {TIMEOUT}s | benign training records for the start: {len(ben_tr):,}")
q_est = sum(min(int(HSJ["init_eval"] * np.sqrt(i + 1)), HSJ["max_eval"]) for i in range(HSJ["max_iter"]))
L.log(f"approx. gradient-estimation queries per record: {q_est:,} (+ binary/step searches, start search {INIT_CAND})")
if "--dry-run" in sys.argv:
    for d in DETS: print(f"  {d}: model {'found' if L.detector_available(DS, d, SEED) else 'MISSING'} | cfg {cfg_tag(N_LLM if L.is_llm(d) else N)}")
    sys.exit(0)

try:
    from art.attacks.evasion import HopSkipJump
    from art.estimators.classification import BlackBoxClassifier
except ImportError:
    raise SystemExit("adversarial-robustness-toolbox (ART) is required: pip install adversarial-robustness-toolbox")
import logging; logging.getLogger("art").setLevel(logging.ERROR)

X = q.numeric_matrix(df, feats)
res = L.load_json(OUT, {})
res.update(dataset=DS, seed=SEED, benign=benign, controllable_features=ctrl, budgets_sigma_linf=BUDGETS,
           sigma=f"std over train_s{SEED}", domain="training range of train_s<seed> widened to the record's own value; integer-valued rounded",
           start="closest benign training record (controllable fields transplanted, projected) among "
                 f"{INIT_CAND} nearest; else ART random init",
           budget_enforcement="adversarial delta clipped to [-b*sigma, b*sigma] (integer fields truncated toward x0), "
                              "clipped record re-queried; success iff clipped record predicted benign")
res.setdefault("runs", {})
PROG.mkdir(parents=True, exist_ok=True)


class _Timeout(Exception): pass
def _alarm(*_): raise _Timeout()
signal.signal(signal.SIGALRM, _alarm)


def make_oracle(det):
    """returns (decide(rows, V) -> bool benign, close)"""
    if L.is_llm(det):
        m = L.LLMDet(DS, det, SEED)
        def decide(i, V):
            T = PT.texts(np.full(len(V), i), V, J, mode="format")
            return m.classes[m.proba_cached(T).argmax(1)] == benign
        return decide, m.close, m
    m = L.ClassicDet(DS, det, SEED)
    def decide(i, V):
        return m.predict(PT.X(np.repeat(X[[i]], len(V), 0), V, J)) == benign
    return decide, (lambda: None), m


def attack_record(i, decide, cnt):
    x0 = PT.V0[i, J].copy(); sig = PT.sigma[J]
    lo = np.minimum(PT.lo[J], x0); hi = np.maximum(PT.hi[J], x0); isint = PT.isint[J]
    act = (hi > lo) & (sig > 0)                                  # attackable dims
    rec = dict(i=int(i), label=str(y[i]), n_dims=int(act.sum()))

    def proj(V):
        V = np.clip(V, lo, hi); V[:, isint] = np.round(V[:, isint]); return V

    def q_(V):
        cnt[0] += len(V); return decide(i, V)
    if act.sum() == 0:
        rec.update(start="none", hsj_benign=False, linf_sigma=None, queries=cnt[0], timed_out=False,
                   success={str(b): False for b in BUDGETS}); return rec
    a = np.where(act)[0]; s_a = sig[a]; lo_a = lo[a]
    zmax = ((hi[a] - lo_a) / s_a).astype(np.float32)

    def z2V(Z):
        V = np.repeat(x0[None, :], len(Z), 0); V[:, a] = lo_a + np.asarray(Z, np.float64) * s_a; return proj(V)

    def bb(Z):
        b = q_(z2V(Z)); return np.stack([b, ~b], 1).astype(np.float32)   # class 0 = benign, 1 = attack
    # --- valid start: closest benign training record (projected)
    B = PT.V0[ben_tr][:, J]
    Vc = proj(np.where(act[None, :], B, x0[None, :]))
    dist = np.max(np.abs(Vc - x0[None, :])[:, a] / s_a, axis=1)
    order = np.argsort(dist, kind="stable")
    uniq, seen = [], set()
    for k in order:
        key = Vc[k].tobytes()
        if key in seen: continue
        seen.add(key); uniq.append(k)
        if len(uniq) >= INIT_CAND: break
    z_init, start = None, "none"
    if uniq:
        ok = q_(Vc[uniq])
        if ok.any():
            k = uniq[int(np.argmax(ok))]
            z_init = ((Vc[k, a] - lo_a) / s_a).astype(np.float32)[None, :]; start = "benign_record"
    z0 = ((x0[a] - lo_a) / s_a).astype(np.float32)[None, :]
    clf = BlackBoxClassifier(bb, input_shape=(len(a),), nb_classes=2, clip_values=(np.zeros(len(a), np.float32), zmax))
    np.random.seed(SEED * 100003 + int(i) % 100003)
    t0 = time.time(); timed_out = False
    signal.alarm(TIMEOUT)
    try:
        atk = HopSkipJump(clf, targeted=False, norm=np.inf, verbose=False, batch_size=BATCH, **HSJ)
        adv = atk.generate(z0.copy(), y=np.array([[0.0, 1.0]], np.float32),
                           **({"x_adv_init": z_init.copy()} if z_init is not None else {}))
        signal.alarm(0)
    except _Timeout:
        timed_out = True; adv = z_init if z_init is not None else z0
    finally:
        signal.alarm(0)
    Va = z2V(adv); hsj_ben = bool(q_(Va)[0])
    if hsj_ben and start == "none": start = "random"
    linf = float(np.max(np.abs(Va[0, a] - x0[a]) / s_a)) if hsj_ben else None
    succ = {}
    for b in BUDGETS:
        if not hsj_ben: succ[str(b)] = False; continue
        d = np.clip(Va[0] - x0, -b * sig, b * sig)
        d[isint] = np.trunc(d[isint])                       # integer fields: stay inside the box
        Vb = x0 + d; Vb = np.clip(Vb, lo, hi)
        assert np.all(np.abs(Vb - x0)[a] <= b * s_a * (1 + 1e-9) + 1e-12), "budget violated"
        succ[str(b)] = bool(q_(Vb[None, :])[0])
    rec.update(start=start, hsj_benign=hsj_ben, linf_sigma=linf, timed_out=timed_out, queries=cnt[0],
               sec=round(time.time() - t0, 2), success=succ)
    return rec


def summarise(recs, n_sampled, n_already):
    att = [r for r in recs if r.get("start") is not None]
    n = len(att); out = dict(n_sampled=n_sampled, n_already_benign_excluded=n_already, n_attacked=n,
                             n_no_valid_start=sum(r["start"] == "none" for r in att),
                             n_start_benign_record=sum(r["start"] == "benign_record" for r in att),
                             n_start_random=sum(r["start"] == "random" for r in att),
                             n_timeouts=sum(bool(r["timed_out"]) for r in att),
                             median_queries=int(np.median([r["queries"] for r in att])) if att else None,
                             success={}, success_unbounded_hsj=None)
    for b in BUDGETS:
        k = sum(r["success"][str(b)] for r in att)
        out["success"][str(b)] = dict(k=int(k), n=n, rate=round(k / n, 4) if n else None, wilson95=L.wilson(k, n))
    if n:
        k = sum(r["hsj_benign"] for r in att)
        out["success_unbounded_hsj"] = dict(k=int(k), n=n, rate=round(k / n, 4), wilson95=L.wilson(k, n))
        d = [r["linf_sigma"] for r in att if r["linf_sigma"] is not None]
        out["median_linf_sigma_successful"] = round(float(np.median(d)), 4) if d else None
    return out


for det in DETS:
    n = N_LLM if L.is_llm(det) else N; key = f"{det}|{cfg_tag(n)}"
    if key in res["runs"] and res["runs"][key].get("complete"): L.log(f"{key} done, skip"); continue
    if not L.detector_available(DS, det, SEED): L.log(f"{det}: saved model not found -> skipped"); continue
    if L.is_llm(det) and "CUDA_VISIBLE_DEVICES" not in os.environ: L.select_gpu()
    rows = att_all[:n] if n <= len(att_all) else att_all
    pf = PROG / f"{DS}_s{SEED}_{det}_{cfg_tag(n)}.jsonl"
    recs = [json.loads(l) for l in open(pf)] if pf.exists() else []
    done = {r["i"] for r in recs}
    L.log(f"== {key}: {len(rows)} records, {len(done)} already in {pf.name}")
    decide, close, mdl = make_oracle(det)
    buf = []; t0 = time.time()
    for k, i in enumerate(rows):
        if int(i) in done: continue
        cnt = [0]
        if bool(decide(i, PT.V0[[i]][:, J].copy())[0]):
            rec = dict(i=int(i), label=str(y[i]), start=None, already_benign=True)
        else:
            rec = attack_record(i, decide, cnt)
        buf.append(rec); recs.append(rec)
        if len(buf) >= 10 or k == len(rows) - 1:
            with open(pf, "a") as f:
                for r in buf: f.write(json.dumps(r) + "\n")
            buf = []
            s = summarise(recs, len(recs), sum(bool(r.get("already_benign")) for r in recs))
            L.log(f"   {det} {len(recs)}/{len(rows)} | " + " ".join(f"b{b}={s['success'][str(b)]['rate']}" for b in BUDGETS) +
                  f" | no-start={s['n_no_valid_start']} timeouts={s['n_timeouts']} med.q={s['median_queries']} | {time.time() - t0:.0f}s")
    if buf:
        with open(pf, "a") as f:
            for r in buf: f.write(json.dumps(r) + "\n")
    s = summarise(recs, len(recs), sum(bool(r.get("already_benign")) for r in recs))
    s.update(complete=len({r["i"] for r in recs}) >= len(rows), hsj=HSJ, n_requested=n, timeout_s=TIMEOUT,
             init_candidates=INIT_CAND, progress_file=str(pf.relative_to(q.root())),
             memo_size=len(getattr(mdl, "memo", {})) if L.is_llm(det) else None)
    res["runs"][key] = s; L.dump(res, OUT); close()
    L.log(f"{key}: {json.dumps(s['success'])}")
L.log(f"-> {OUT} | DONE")
