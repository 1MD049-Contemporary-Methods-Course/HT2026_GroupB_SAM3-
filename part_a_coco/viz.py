"""Render qualitative examples: image + predicted masks for chosen (image, prompt) pairs.

Usage: python viz.py preds.jsonl results.json val2017_dir out_dir
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pycocotools import mask as mu

preds_path, results_path, img_dir, out_dir = sys.argv[1:5]
res = json.load(open(results_path))
jobs = []
for e in res["examples"]["hallucination"][:6]:
    jobs.append(("hallucination", e["image_id"], [e["prompt"]]))
for e in res["examples"]["typo_miss"][:4]:
    jobs.append(("typo", e["image_id"], [e["canonical"], e["prompt"]]))
for e in res["examples"]["synonym_miss"][:4]:
    jobs.append(("synonym", e["image_id"], [e["canonical"], e["prompt"]]))
ids = {j[1] for j in jobs}
recs = {}
for line in open(preds_path):
    r = json.loads(line)
    if r["image_id"] in ids:
        recs[r["image_id"]] = r
COLORS = plt.get_cmap("tab20").colors


def panel(ax, img, p):
    ax.imshow(img)
    ax.axis("off")
    dets = [d for d in p["dets"] if d["score"] > 0.5]
    over = np.zeros((*img.shape[:2], 4))
    for i, d in enumerate(dets):
        m = mu.decode({"size": d["rle"]["size"], "counts": d["rle"]["counts"].encode()}).astype(bool)
        over[m] = (*COLORS[i % 20], 0.55)
        ax.contour(m, levels=[0.5], colors=[COLORS[i % 20]], linewidths=1.5)
    ax.imshow(over)
    ax.set_title(f'"{p["prompt"]}"  →  {len(dets)} mask(s), presence {p["presence"]:.2f}',
                 fontsize=15, loc="left")


out = Path(out_dir)
out.mkdir(parents=True, exist_ok=True)
for n, (tag, iid, prompts) in enumerate(jobs):
    r = recs[iid]
    img = np.array(Image.open(Path(img_dir) / f"{iid:012d}.jpg").convert("RGB"))
    fig, axes = plt.subplots(1, len(prompts), figsize=(7 * len(prompts), 5.6), squeeze=False)
    for ax, q in zip(axes[0], prompts):
        panel(ax, img, next(x for x in r["prompts"] if x["prompt"] == q))
    fig.tight_layout()
    fig.savefig(out / f"{tag}_{n:02d}_{iid}.jpg", dpi=110)
    plt.close(fig)
print("wrote", len(jobs), "examples to", out)
