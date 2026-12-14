#!/usr/bin/env python3
"""QUELL v5 (GPU host) — pack the device bundles for the Jetson, without the Hugging Face weights (backbone_hf/), which the
device does not use. Three uncompressed tar parts (model files do not compress), each unpacked into ~/jetson_bundle_v5:
  part1: all three datasets except the Edge-IIoTset Qwen GGUF directories (classical, MLP, ModernBERT ONNX, subsets, heads)
  part2: Edge-IIoTset qwen05 (GGUF F16 / Q8_0 / Q4_K_M, head, subset)
  part3: Edge-IIoTset qwen15 (GGUF F16 / Q8_0 / Q4_K_M, head, subset)
  python scripts/49_v5_jetson_pack.py [out_dir]          (default: ~/quell_v5_jetson_parts)"""
import sys, tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; J = ROOT / "models" / "v5" / "jetson"
OUT = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "quell_v5_jetson_parts"
OUT.mkdir(parents=True, exist_ok=True)
parts = {"part1": [], "part2": [], "part3": []}
for ds in ["edge_iiotset_s42", "ciciot2023_s42", "nbaiot_s42"]:
    for p in sorted((J / ds).rglob("*")):
        if not p.is_file() or "backbone_hf" in p.parts:
            continue
        rel = p.relative_to(J)
        key = "part2" if rel.parts[:2] == ("edge_iiotset_s42", "qwen05") else \
              "part3" if rel.parts[:2] == ("edge_iiotset_s42", "qwen15") else "part1"
        parts[key].append((p, rel))
for key, files in parts.items():
    t = OUT / f"quell_v5_jetson_{key}.tar"
    with tarfile.open(t, "w") as tf:
        for p, rel in files:
            tf.add(p, arcname=str(rel))
    print(f"{t}  {len(files)} files  {t.stat().st_size / 2**30:.2f} GiB")
