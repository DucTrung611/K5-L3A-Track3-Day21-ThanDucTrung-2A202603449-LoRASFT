#!/usr/bin/env python3
"""Bonus: chấm riêng một adapter, ghi vào results/bonus/<name>/ (không đụng results/*.json chính).

    python steps/bonus_eval.py --adapter adapters/r4 --name r4
    python steps/bonus_eval.py --adapter adapters/both --name both --sql-modes few zero

Base không chạy lại: base đã có trong results/base-*.json trên cùng 60 task dev, cùng k và temperature,
nên mọi adapter bonus so được trực tiếp với base và với adapter chính (r16 · lr 2e-4).
"""
import argparse
import json
import shutil

from _common import ROOT, banner

from labkit import data, evaluate
from labkit.generate import HFBackend

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--limit", type=int, default=0, help="first N dev tasks per contract (0 = all)")
ap.add_argument("--sql-modes", nargs="+", default=["few"], choices=["zero", "few"])
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--batch", type=int, default=4)
a = ap.parse_args()

out = ROOT / "results" / "bonus" / a.name
out.mkdir(parents=True, exist_ok=True)
dev = [t for t in data.load_tasks() if t["split"] == "dev"]
pick = lambda c: [t for t in dev if t["contract"] == c][: a.limit or None]

be = HFBackend(adapter=str(ROOT / a.adapter))
rows = []
for c, mode in [("tool", "zero")] + [("sql", m) for m in a.sql_modes]:
    banner(f"{a.name} · {c} · {mode}")
    r = evaluate.run(be, pick(c), c, mode=mode, k=a.k, temperature=a.temperature, batch_size=a.batch, label="live")
    r["name"] = f"adapted-{c}-{mode}"
    r["adapter"] = a.adapter
    r["adapter_origin"] = "student"
    (out / f"{r['name']}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    rows.append(r)

meta = ROOT / a.adapter / "train_meta.json"
if meta.exists():
    shutil.copy(meta, out / "train_meta.json")
print("\n" + evaluate.table(rows))
