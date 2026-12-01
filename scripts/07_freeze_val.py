"""Step 7 (freeze): tier 1 / tier 2 on FULL val -> metrics + val-chosen threshold (max overall F1).
Writes results/frozen_config.json, which step 8 applies unchanged to test.
Also: robustness check on every-10th-frame val subset (DECISIONS #17).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from config import CLASSES, RESULTS, TABLES
from dataset import parse_fname
from evaluate import coco_map, make_coco_gt, match_all, prf_sweep
from postproc import (CLS_ID, RIDER_MERGE_IOA, RIDER_PED_IOU, RIDER_PED_SCORE, TIER1_MAP, make_tier_detections,
                      to_coco_results)
from raw_io import iter_records, load_record, raw_dir

THRS = np.round(np.arange(0.05, 0.951, 0.01), 2)
gt_dict = json.load(open(raw_dir("sam31", "val").parent / "gt.json"))
recs = []
for r in iter_records("sam31", "val"):
    pe = load_record(raw_dir("sam31_extra_pedestrian", "val") / f"{Path(r['file_name']).stem}.pkl")
    p = {k: dict(boxes=v["boxes"], scores=v["scores"]) for k, v in r["prompts"].items()}
    p["pedestrian"] = dict(boxes=pe["prompts"]["pedestrian"]["boxes"], scores=pe["prompts"]["pedestrian"]["scores"])
    recs.append(dict(image_id=r["image_id"], file_name=r["file_name"], prompts=p))
assert len(recs) == len(gt_dict["images"]) == 2117

lines = []
log = lambda s="": (print(s, flush=True), lines.append(str(s)))


def evaluate(gd, res):
    m = coco_map(make_coco_gt(gd), res, conf_min=0.001)
    m05 = coco_map(make_coco_gt(gd), res, conf_min=0.5)
    sw = pd.DataFrame(prf_sweep(match_all(gd, res), THRS))
    return m, m05, sw


frozen, tabs = {}, []
for tier in [1, 2]:
    res = []
    for r in recs:
        res += to_coco_results(r["image_id"], make_tier_detections(r, tier))
    m, m05, sw = evaluate(gt_dict, res)
    b = sw.loc[sw.F1.idxmax()]; a5 = sw.loc[(sw.thr - 0.5).abs().idxmin()]
    frozen[f"tier{tier}"] = dict(threshold=float(b.thr))
    log(f"\n=== Tier {tier} (full val, 2117 images)")
    log(f"  conf 0.001: mAP50 {m['mAP50']:.3f} mAP50-95 {m['mAP50_95']:.3f} AP_S {m['AP_S']:.3f} AP_M {m['AP_M']:.3f} AP_L {m['AP_L']:.3f}")
    log(f"  val-chosen threshold {b.thr:.2f}: P {b.P:.3f} R {b.R:.3f} F1 {b.F1:.3f}")
    log(f"  conf 0.5: P {a5.P:.3f} R {a5.R:.3f} F1 {a5.F1:.3f}; mAP50 on dets >= 0.5: {m05['mAP50']:.3f}")
    mm = match_all(gt_dict, res)
    for c in CLASSES:
        s = prf_sweep(mm, [b.thr, 0.5], cls=CLS_ID[c])
        tabs.append(dict(tier=tier, cls=c, AP50=m[f"AP50_{c}"], AP50_95=m[f"AP50_95_{c}"],
                         **{f"{k}@thr": s[0][k] for k in "P R F1".split()}, **{f"{k}@0.5": s[1][k] for k in "P R F1".split()}))
    # robustness: every 10th frame
    keep = {i["id"] for i in gt_dict["images"] if parse_fname(i["file_name"])[2] % 10 == 0}
    sub = dict(gt_dict, images=[i for i in gt_dict["images"] if i["id"] in keep],
               annotations=[a for a in gt_dict["annotations"] if a["image_id"] in keep])
    ms, _, sws = evaluate(sub, [x for x in res if x["image_id"] in keep])
    bs = sws.loc[sws.F1.idxmax()]
    log(f"  every-10th-frame subset ({len(keep)} imgs): mAP50 {ms['mAP50']:.3f}, best-F1 threshold {bs.thr:.2f} (F1 {bs.F1:.3f})")

pc = pd.DataFrame(tabs)
pc.to_csv(TABLES / "07_val_tiers_per_class.csv", index=False)
log("\nPer class (val):\n" + pc.round(3).to_string(index=False))
frozen.update(prompts_tier1=TIER1_MAP, tier2_rider=dict(pedestrian_score=RIDER_PED_SCORE, pedestrian_iou=RIDER_PED_IOU,
              merge_ioa=RIDER_MERGE_IOA), nms_iou=0.5, score_min=0.001, max_dets=100, val_cameras=[3, 10],
              note="frozen on val before any test evaluation (DECISIONS #15-#17)")
json.dump(frozen, open(RESULTS / "frozen_config.json", "w"), indent=2)
(RESULTS / "step07_val_tiers.txt").write_text("\n".join(lines) + "\n")
