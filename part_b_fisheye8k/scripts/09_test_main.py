"""Step 9: main results on TEST with the settings frozen on val (results/frozen_config.json). Run once.

For tier 1 (main, pure zero-shot) and tier 2 (+ rider merge, error analysis):
  (a) paper protocol: detections with score >= 0.5 -> mAP@0.5, mAP@.5:.95, AP_S/M/L, P/R/F1 (IoU 0.5)
  (b) threshold-free mAP (score >= 0.001) + P/R/F1 at the val-chosen threshold
  per class, per video (camera x time of day), normalised confusion matrix with Background (tier 1),
  95% CIs from a temporal block bootstrap (blocks of BLOCK consecutive frames, resampled within each video).
Paper numbers (cited, trained on FishEye8K, older labels) from results/tables/paper_table2_cited.csv.
Outputs: results/step09_test_main.txt, results/tables/09_*.csv, results/figures/09_*.png
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import CLASSES, FIGURES, RAW_OUT, RESULTS, SEED, TABLES
from dataset import parse_fname
import fast_boot
from evaluate import _iou_xywh, coco_map, make_coco_gt, match_all, prf_sweep
from postproc import CLS_ID, make_tier_detections, to_coco_results
from raw_io import iter_records

ap = argparse.ArgumentParser()
ap.add_argument("--nboot", type=int, default=1000)
ap.add_argument("--block", type=int, default=50)
ap.add_argument("--check-identity", action="store_true", help="replicate with every block once must equal the point estimate")
args = ap.parse_args()

FROZEN = json.load(open(RESULTS / "frozen_config.json"))
gt_dict = json.load(open(RAW_OUT / "sam31" / "test" / "gt.json"))
lines = []
log = lambda s="": (print(s, flush=True), lines.append(str(s)))

recs = []
for r in iter_records("sam31", "test"):
    recs.append(dict(image_id=r["image_id"], prompts={k: dict(boxes=v["boxes"], scores=v["scores"]) for k, v in r["prompts"].items()}))
assert len(recs) == len(gt_dict["images"])
RES = {}
for tier in [1, 2]:
    RES[tier] = []
    for r in recs:
        RES[tier] += to_coco_results(r["image_id"], make_tier_detections(r, tier))
log(f"TEST: {len(gt_dict['images'])} images, {len(gt_dict['annotations'])} GT (2024-Jan labels; paper: 45,193 objects, older labels)")
log(f"frozen settings: {json.dumps({k: FROZEN[k] for k in ['tier1', 'tier2']})}")

# ---- videos and blocks for the bootstrap ----------------------------------------------------------
vid = {}
for im in gt_dict["images"]:
    c, t, n = parse_fname(im["file_name"])
    vid[im["id"]] = (c, t, n // args.block)
blocks = {}
for iid, (c, t, b) in vid.items():
    blocks.setdefault((c, t), {}).setdefault(b, []).append(iid)
gt_by_img, res_by_img = {}, {1: {}, 2: {}}
for a in gt_dict["annotations"]:
    gt_by_img.setdefault(a["image_id"], []).append(a)
for tier in [1, 2]:
    for d in RES[tier]:
        res_by_img[tier].setdefault(d["image_id"], []).append(d)


def metrics(gd, res, thr):
    gt = make_coco_gt(gd)
    m = coco_map(gt, res, conf_min=0.001)
    m05 = coco_map(gt, res, conf_min=0.5)
    s = prf_sweep(match_all(gd, res), [thr, 0.5])
    out = {"mAP50": m["mAP50"], "mAP50_95": m["mAP50_95"], "AP_S": m["AP_S"], "AP_M": m["AP_M"], "AP_L": m["AP_L"],
           "P@thr": s[0]["P"], "R@thr": s[0]["R"], "F1@thr": s[0]["F1"],
           "conf0.5_mAP50": m05["mAP50"], "conf0.5_mAP50_95": m05["mAP50_95"], "conf0.5_AP_S": m05["AP_S"],
           "conf0.5_AP_M": m05["AP_M"], "conf0.5_AP_L": m05["AP_L"], "P@0.5": s[1]["P"], "R@0.5": s[1]["R"], "F1@0.5": s[1]["F1"]}
    for c in CLASSES:
        out[f"AP50_{c}"] = m[f"AP50_{c}"]; out[f"conf0.5_AP50_{c}"] = m05[f"AP50_{c}"]
    return out


IMG_IDS = [im["id"] for im in gt_dict["images"]]
IDX = {i: n for n, i in enumerate(IMG_IDS)}
GT_COCO = make_coco_gt(gt_dict)
PREP, PRF = {}, {}
for tier in [1, 2]:
    PREP[(tier, 0.001)] = fast_boot.prepare(GT_COCO, RES[tier], 0.001, IMG_IDS)
    PREP[(tier, 0.5)] = fast_boot.prepare(GT_COCO, RES[tier], 0.5, IMG_IDS)
    mm = match_all(gt_dict, RES[tier])
    di = np.array([IDX[i] for i in mm["det_image"]]); gi = np.array([IDX[i] for i in mm["gt_image"]])
    for name, t in [("thr", FROZEN[f"tier{tier}"]["threshold"]), ("0.5", 0.5)]:
        k = mm["det_score"] >= t
        PRF[(tier, name)] = dict(tp=np.bincount(di[k & mm["det_tp"]], minlength=len(IMG_IDS)),
                                 fp=np.bincount(di[k & ~mm["det_tp"]], minlength=len(IMG_IDS)),
                                 fn=np.bincount(gi[mm["gt_match_score"] < t], minlength=len(IMG_IDS)))


def weighted_metrics(tier, w):
    m = fast_boot.ap_weighted(PREP[(tier, 0.001)], w)
    m05 = fast_boot.ap_weighted(PREP[(tier, 0.5)], w)
    out = {k: m[k] for k in ["mAP50", "mAP50_95", "AP_S", "AP_M", "AP_L"]}
    for name in ["thr", "0.5"]:
        c = PRF[(tier, name)]
        TP, FP, FN = (float(np.dot(w, c[x])) for x in ["tp", "fp", "fn"])
        P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1)
        out.update({f"P@{name}": P, f"R@{name}": R, f"F1@{name}": 2 * P * R / max(P + R, 1e-9)})
    for k in ["mAP50", "mAP50_95", "AP_S", "AP_M", "AP_L"]:
        out[f"conf0.5_{k}"] = m05[k]
    for c in CLASSES:
        out[f"AP50_{c}"] = m[f"AP50_{c}"]; out[f"conf0.5_AP50_{c}"] = m05[f"AP50_{c}"]
    return out


def block_weights(rng=None):
    w = np.zeros(len(IMG_IDS))
    for v, bl in blocks.items():
        keys = list(bl)
        pick = range(len(keys)) if rng is None else rng.choice(len(keys), len(keys), replace=True)
        for k in pick:
            for iid in bl[keys[k]]:
                w[IDX[iid]] += 1
    return w


point = {tier: metrics(gt_dict, RES[tier], FROZEN[f"tier{tier}"]["threshold"]) for tier in [1, 2]}
# identity check: all weights 1 must reproduce the point estimate (standard pycocotools path)
for tier in [1, 2]:
    idm = weighted_metrics(tier, block_weights())
    diff = max(abs(idm[k] - point[tier][k]) for k in point[tier])
    log(f"identity check tier {tier}: max |weighted - pycocotools| over all metrics = {diff:.2e}")
    assert diff < 1e-3, (tier, {k: (idm[k], point[tier][k]) for k in point[tier]})
if args.check_identity:
    sys.exit()
rng = np.random.default_rng(SEED)
boots = []
for _ in range(args.nboot):
    w = block_weights(rng)
    boots.append({tier: weighted_metrics(tier, w) for tier in [1, 2]})
ci = {tier: pd.DataFrame([b[tier] for b in boots]).quantile([0.025, 0.975]) for tier in [1, 2]}
bmean = {tier: pd.DataFrame([b[tier] for b in boots]).mean() for tier in [1, 2]}
rows = []
for tier in [1, 2]:
    for k, v in point[tier].items():
        rows.append(dict(tier=tier, metric=k, value=v, boot_mean=bmean[tier][k], ci_lo=ci[tier].loc[0.025, k], ci_hi=ci[tier].loc[0.975, k]))
full = pd.DataFrame(rows)
full.to_csv(TABLES / "09_test_metrics_ci.csv", index=False)
fmt = lambda tier, k: f"{point[tier][k]:.3f} [{ci[tier].loc[0.025, k]:.3f}, {ci[tier].loc[0.975, k]:.3f}]"
log(f"\n95% CIs: temporal block bootstrap, {args.nboot} replicates, blocks of {args.block} frames within each of "
    f"{len(blocks)} videos ({sum(len(b) for b in blocks.values())} blocks)")

# ---- (a) paper comparison at conf 0.5 ---------------------------------------------------------------------
paper = pd.read_csv(TABLES / "paper_table2_cited.csv", comment="#")
p2 = paper[paper["class"] == "all"]
cmp = [dict(model=f"SAM 3.1 tier {t} (zero-shot{'' if t == 1 else ' + rider merge'}, ours)", labels="2024-Jan",
            P=point[t]["P@0.5"], R=point[t]["R@0.5"], F1=point[t]["F1@0.5"], mAP50=point[t]["conf0.5_mAP50"],
            mAP50_95=point[t]["conf0.5_mAP50_95"], AP_S=point[t]["conf0.5_AP_S"], AP_M=point[t]["conf0.5_AP_M"],
            AP_L=point[t]["conf0.5_AP_L"]) for t in [1, 2]]
cmp += [dict(model=f"{r.model} {r.input} (trained, cited)", labels="older", P=r.P, R=r.R, F1=r.F1, mAP50=r.mAP50,
             mAP50_95=r.mAP50_95, AP_S=r.AP_S, AP_M=r.AP_M, AP_L=r.AP_L) for r in p2.itertuples()]
cmp = pd.DataFrame(cmp)
cmp.to_csv(TABLES / "09_test_vs_paper_conf05.csv", index=False)
pd.set_option("display.width", 250)
log("\n(a) Paper protocol, TEST, conf 0.5, IoU 0.5 (conf 0.5 may underestimate a zero-shot model whose scores are "
    "not calibrated to this data):\n" + cmp.round(3).to_string(index=False))
for t in [1, 2]:
    log(f"  tier {t}: mAP50 {fmt(t, 'conf0.5_mAP50')} | F1 {fmt(t, 'F1@0.5')}")

# ---- (b) threshold-free + val threshold ------------------------------------------------------------------
log("\n(b) How good is SAM 3.1: TEST, mAP at conf 0.001 and P/R/F1 at the val-chosen threshold")
for t in [1, 2]:
    log(f"  tier {t} (thr {FROZEN[f'tier{t}']['threshold']:.2f}): mAP50 {fmt(t, 'mAP50')} | mAP50-95 {fmt(t, 'mAP50_95')} | "
        f"AP_S {fmt(t, 'AP_S')} AP_M {fmt(t, 'AP_M')} AP_L {fmt(t, 'AP_L')}")
    log(f"           P {fmt(t, 'P@thr')} R {fmt(t, 'R@thr')} F1 {fmt(t, 'F1@thr')}")

# ---- per class ----------------------------------------------------------------------------------------------
pcs = []
for t in [1, 2]:
    mm = match_all(gt_dict, RES[t])
    thr = FROZEN[f"tier{t}"]["threshold"]
    for c in CLASSES:
        s = prf_sweep(mm, [thr, 0.5], cls=CLS_ID[c])
        pcs.append(dict(tier=t, cls=c, n_gt=int((mm["gt_cls"] == CLS_ID[c]).sum()),
                        AP50=point[t][f"AP50_{c}"], AP50_ci=f"[{ci[t].loc[0.025, f'AP50_{c}']:.3f}, {ci[t].loc[0.975, f'AP50_{c}']:.3f}]",
                        conf05_AP50=point[t][f"conf0.5_AP50_{c}"], P_thr=s[0]["P"], R_thr=s[0]["R"], F1_thr=s[0]["F1"],
                        P_05=s[1]["P"], R_05=s[1]["R"], F1_05=s[1]["F1"]))
pcs = pd.DataFrame(pcs)
for c in CLASSES:
    for mname in ["YOLOv8x", "YOLOR-P6"]:
        r = paper[(paper["class"] == c) & (paper.model == mname)].iloc[0]
        pcs.loc[pcs.cls == c, f"paper_{mname}_AP50"] = r.mAP50
pcs.to_csv(TABLES / "09_test_per_class.csv", index=False)
log("\nPer class, TEST (AP50 at conf 0.001 with CI; conf05_AP50 = paper protocol; paper columns cited):\n" + pcs.round(3).to_string(index=False))

# ---- per video ------------------------------------------------------------------------------------------------
log("\nPer video (tier 1, TEST):")
for (c, t), bl in sorted(blocks.items()):
    ids = {i for b in bl.values() for i in b}
    sub = dict(gt_dict, images=[i for i in gt_dict["images"] if i["id"] in ids],
               annotations=[a for a in gt_dict["annotations"] if a["image_id"] in ids])
    if not sub["annotations"]:
        continue
    res = [d for d in RES[1] if d["image_id"] in ids]
    mv = metrics(sub, res, FROZEN["tier1"]["threshold"])
    log(f"  cam{c}-{t}: {len(ids)} imgs, {len(sub['annotations'])} GT | mAP50 {mv['mAP50']:.3f} AP_S {mv['AP_S']:.3f} | "
        f"@thr P {mv['P@thr']:.3f} R {mv['R@thr']:.3f} F1 {mv['F1@thr']:.3f}")

# ---- confusion matrix (tier 1, val threshold), class-agnostic greedy matching IoU >= 0.5 -----------------------
K = len(CLASSES)
cm = np.zeros((K + 1, K + 1), int)  # rows = true (last = Background), cols = predicted (last = Background)
thr = FROZEN["tier1"]["threshold"]
for im in gt_dict["images"]:
    g = gt_by_img.get(im["id"], [])
    d = sorted([x for x in res_by_img[1].get(im["id"], []) if x["score"] >= thr], key=lambda x: -x["score"])
    used = np.zeros(len(g), bool)
    if g and d:
        iou = _iou_xywh([x["bbox"] for x in d], [a["bbox"] for a in g])
    for k, x in enumerate(d):
        cand = np.where(~used & (iou[k] >= 0.5))[0] if g else []
        if len(cand):
            # prefer a same-class GT, else the highest-IoU GT
            same = [j for j in cand if g[j]["category_id"] == x["category_id"]]
            j = max(same, key=lambda j: iou[k, j]) if same else cand[np.argmax(iou[k, cand])]
            used[j] = True; cm[g[j]["category_id"], x["category_id"]] += 1
        else:
            cm[K, x["category_id"]] += 1
    for j in np.where(~used)[0]:
        cm[g[j]["category_id"], K] += 1
labels = CLASSES + ["Background"]
pd.DataFrame(cm, index=[f"true {l}" for l in labels], columns=[f"pred {l}" for l in labels]).to_csv(TABLES / "09_test_confusion_tier1.csv")
cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
cmn[K] = cm[K] / max(cm[K].sum(), 1)
log("\nConfusion matrix (tier 1, thr %.2f, counts; rows true, cols predicted):\n" % thr +
    pd.DataFrame(cm, index=labels, columns=labels).to_string())

fig, ax = plt.subplots(figsize=(6.4, 5.4))
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
for i in range(K + 1):
    for j in range(K + 1):
        if i == K and j == K:
            continue
        ax.text(j, i, f"{cmn[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                color="white" if cmn[i, j] > 0.6 else "black")
ax.set_xticks(range(K + 1), labels, rotation=30); ax.set_yticks(range(K + 1), labels)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
ax.set_title(f"SAM 3.1 tier 1 on TEST, conf >= {thr:.2f}, IoU >= 0.5\nrows normalised (Background row: share of FPs)", fontsize=9)
FIGURES.mkdir(parents=True, exist_ok=True)
fig.tight_layout(); fig.savefig(FIGURES / "09_confusion_tier1.png", dpi=150)

# ---- per-class bar figure ---------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(K); w = 0.2
p1 = pcs[pcs.tier == 1].set_index("cls").loc[CLASSES]; p2c = pcs[pcs.tier == 2].set_index("cls").loc[CLASSES]
ax.bar(x - 1.5 * w, p1.conf05_AP50, w, label="SAM 3.1 tier 1 (zero-shot)")
ax.bar(x - 0.5 * w, p2c.conf05_AP50, w, label="SAM 3.1 tier 2 (+ rider merge)")
ax.bar(x + 0.5 * w, p1["paper_YOLOv8x_AP50"], w, label="YOLOv8x 640 (trained, cited)", color="grey")
ax.bar(x + 1.5 * w, p1["paper_YOLOR-P6_AP50"], w, label="YOLOR-P6 1280 (trained, cited)", color="k")
ax.set_xticks(x, CLASSES); ax.set_ylabel("AP@0.5 (conf 0.5)"); ax.set_ylim(0, 1)
ax.set_title("TEST, paper protocol (conf 0.5). Paper models: older label version", fontsize=9)
ax.legend(fontsize=8, frameon=False, ncol=2)
fig.tight_layout(); fig.savefig(FIGURES / "09_per_class_vs_paper.png", dpi=150)

(RESULTS / "step09_test_main.txt").write_text("\n".join(lines) + "\n")
