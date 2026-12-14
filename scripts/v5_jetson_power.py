"""v5 Jetson helpers: board power / RAM / temperature from tegrastats, idle baseline, stratified row picking.

Used by 50_v5_jetson_llm.py and 50_v5_jetson_small.py (and `python3 v5_jetson_power.py --idle 60` for the idle baseline).
tegrastats reports VDD_IN, the board input power (whole module + carrier), every 100 ms."""
import json, re, signal, subprocess, sys, time
from pathlib import Path

import numpy as np

RE_W = re.compile(r"VDD_IN (\d+)mW")
RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
RE_SWAP = re.compile(r"SWAP (\d+)/(\d+)MB")
RE_T = re.compile(r"tj@([\d.]+)C")
RE_GPU = re.compile(r"GR3D_FREQ (\d+)%")


def parse(txt):
    w = [int(x) / 1000 for x in RE_W.findall(txt)]
    ram = [int(x[0]) for x in RE_RAM.findall(txt)]
    swap = [int(x[0]) for x in RE_SWAP.findall(txt)]
    tj = [float(x) for x in RE_T.findall(txt)]
    gpu = [int(x) for x in RE_GPU.findall(txt)]
    f = lambda v, k=3: round(float(v), k)
    return dict(mean_w=f(np.mean(w)) if w else None, max_w=f(np.max(w)) if w else None, n_samples=len(w),
                ram_peak_mb=max(ram) if ram else None, ram_min_mb=min(ram) if ram else None,
                swap_peak_mb=max(swap) if swap else None, tj_max_c=max(tj) if tj else None,
                gpu_util_mean=f(np.mean(gpu), 1) if gpu else None)


class Power:
    """with Power(tag) as p: ...   -> p.res (dict) ; idle_w given -> also net (idle-subtracted) mean power"""
    def __init__(s, tag, idle_w=None, enabled=True):
        s.f = f"/tmp/_tegra_v5_{tag}.log"; s.p = None; s.idle_w = idle_w; s.enabled = enabled; s.res = None

    def __enter__(s):
        if s.enabled:
            try:
                s.p = subprocess.Popen(["tegrastats", "--interval", "100"], stdout=open(s.f, "w"), stderr=subprocess.STDOUT)
            except FileNotFoundError:
                s.p = None
            time.sleep(0.3)
        return s

    def __exit__(s, *e):
        if s.p:
            s.p.send_signal(signal.SIGINT); s.p.wait(timeout=5)
            s.res = parse(open(s.f).read())
            if s.idle_w is not None and s.res["mean_w"] is not None:
                s.res["idle_w"] = s.idle_w; s.res["net_mean_w"] = round(s.res["mean_w"] - s.idle_w, 3)


def energy(res, ms):
    """gross and idle-subtracted energy (mJ) for an interval of `ms` milliseconds"""
    if not res or res.get("mean_w") is None:
        return dict(energy_mj=None, energy_net_mj=None)
    out = dict(energy_mj=round(res["mean_w"] * ms, 3))
    out["energy_net_mj"] = round(res["net_mean_w"] * ms, 3) if res.get("net_mean_w") is not None else None
    return out


def idle_w(results_dir):
    p = Path(results_dir) / "idle_power.json"
    return json.load(open(p))["mean_w"] if p.exists() else None


def macro_f1_both(y_true, y_pred, classes_all):
    """same definition as quell_common.macro_f1_both (macro-F1 over all label classes and over the classes present)"""
    from sklearn.metrics import f1_score, accuracy_score
    present = sorted(set(y_true))
    return dict(acc=round(float(accuracy_score(y_true, y_pred)), 4),
                macro_f1_all=round(float(f1_score(y_true, y_pred, average="macro", labels=classes_all, zero_division=0)), 4),
                macro_f1_present=round(float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)), 4),
                n_classes_all=len(classes_all), n_classes_present=len(present))


def every_kth(n_rows, limit):
    """rows of the stratified device subset, every k-th row (keeps the class mix), as in the v4 on-device check"""
    if not limit or limit >= n_rows:
        return list(range(n_rows))
    k = max(1, n_rows // limit)
    return list(range(0, n_rows, k))[:limit]


if __name__ == "__main__":       # idle baseline:  python3 v5_jetson_power.py --idle 60 <results_dir>
    secs = int(sys.argv[sys.argv.index("--idle") + 1]); out = Path(sys.argv[-1]); out.mkdir(parents=True, exist_ok=True)
    with Power("idle") as p:
        time.sleep(secs)
    r = dict(seconds=secs, **(p.res or {}), note="board input power (VDD_IN) with no detector loaded, same state as the runs")
    json.dump(r, open(out / "idle_power.json", "w"), indent=1); print(json.dumps(r))
