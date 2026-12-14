#!/usr/bin/env python3
"""QUELL v5 — check the bundle copied to the Jetson against the export manifests (size + SHA-256 of every file).
Files under backbone_hf/ (Hugging Face weights, not used on the device) are not part of the device bundle and are skipped.
  python3 scripts/50_v5_jetson_verify.py ~/jetson_bundle_v5"""
import hashlib, json, sys
from pathlib import Path

B = Path(sys.argv[1]).expanduser(); bad = 0; n = 0
for mf in sorted((B / "manifests").glob("jetson_manifest_*_s42.json")):
    m = json.load(open(mf)); ds = Path(m["bundle"]).name
    for f in m["files"]:
        if "/backbone_hf/" in "/" + f["path"]:
            continue
        p = B / ds / f["path"]; n += 1
        if not p.exists():
            print("MISSING", ds, f["path"]); bad += 1; continue
        if p.stat().st_size != f["bytes"]:
            print("SIZE", ds, f["path"], p.stat().st_size, f["bytes"]); bad += 1; continue
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != f["sha256"]:
            print("SHA256", ds, f["path"]); bad += 1
print(f"checked {n} files: {'all OK' if not bad else str(bad) + ' problems'}")
sys.exit(1 if bad else 0)
