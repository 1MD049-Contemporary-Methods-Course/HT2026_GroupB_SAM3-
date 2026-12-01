"""Turn raw SAM 3 predictions (run_inference.py) into the numbers for the slides.

Matching: per (image, prompt), predictions above the score threshold are matched
one-to-one to ground-truth instances of that category (Hungarian, maximising
mask IoU). A matched pair is a true positive at IoU threshold t if IoU >= t.
Unmatched predictions lying mostly inside a COCO "crowd" region are ignored.

Metrics follow the SAM 3 paper's definitions where possible:
  pmF1   micro-F1 over positive (image, prompt) pairs, averaged over IoU 0.5:0.95
  IL_MCC image-level Matthews correlation: "is the concept present at all?"
  cgF1   100 * pmF1 * IL_MCC
"""

import argparse
import json
from collections import defaultdict

import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO
from scipy.optimize import linear_sum_assignment

IOU_THRS = np.round(np.arange(0.5, 0.96, 0.05), 2)
COUNT_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, 10**9, "11+")]
SIZE_BINS = [(0, 32**2, "small"), (32**2, 96**2, "medium"), (96**2, 10**12, "large")]


def as_rle(r):
    c = r["counts"]
    return {"size": r["size"], "counts": c.encode("ascii") if isinstance(c, str) else c}


def evaluate(dets, gt_rles, crowd_rles, score_thr):
    """Return per-IoU-threshold tp/fp/fn plus details at IoU 0.5."""
    dets = [d for d in dets if d["score"] > score_thr]
    D, G = len(dets), len(gt_rles)
    matched = np.zeros(0)
    gt_hit = np.zeros(G, dtype=bool)
    det_matched_iou = np.zeros(D)
    ignore = np.zeros(D, dtype=bool)
    if D:
        dt = [as_rle(d["rle"]) for d in dets]
        if crowd_rles:
            ignore = mu.iou(dt, crowd_rles, [1] * len(crowd_rles)).max(axis=1) > 0.5
        if G:
            ious = mu.iou(dt, gt_rles, [0] * G)
            rows, cols = linear_sum_assignment(-ious)
            matched = ious[rows, cols]
            det_matched_iou[rows] = matched
            gt_hit[cols[matched >= 0.5]] = True
    tp = np.array([(matched >= t).sum() for t in IOU_THRS])
    fp = np.array([((det_matched_iou < t) & ~ignore).sum() for t in IOU_THRS])
    fn = G - tp
    return dict(tp=tp, fp=fp, fn=fn, n_pred=int((~ignore | (det_matched_iou >= 0.5)).sum()),
                n_gt=G, gt_hit=gt_hit, matched_ious=matched[matched >= 0.5])


def f1(tp, fp, fn):
    d = 2 * tp + fp + fn
    return float(2 * tp / d) if d > 0 else float("nan")


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp > 0 else float("nan")
    r = tp / (tp + fn) if tp + fn > 0 else float("nan")
    return dict(precision=float(p), recall=float(r), f1=f1(tp, fp, fn))


def mcc(tp, fp, tn, fn):
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else float("nan")


def boot_f1_delta(a, b, n_boot=2000, seed=0):
    """Image-level bootstrap of micro-F1(a) - micro-F1(b). a, b: [n_images, 3] tp/fp/fn."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    sa, sb = a[idx].sum(1), b[idx].sum(1)
    fa = 2 * sa[:, 0] / np.maximum(2 * sa[:, 0] + sa[:, 1] + sa[:, 2], 1)
    fb = 2 * sb[:, 0] / np.maximum(2 * sb[:, 0] + sb[:, 1] + sb[:, 2], 1)
    lo, hi = np.percentile(fa - fb, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--score-thr", type=float, default=0.5)
    args = ap.parse_args()
    thr = args.score_thr

    coco = COCO(args.ann)
    cats = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
    records = [json.loads(line) for line in open(args.preds) if line.strip()]
    img_index = {r["image_id"]: i for i, r in enumerate(records)}
    n_img = len(records)

    # accumulators
    var_sum = defaultdict(lambda: np.zeros((len(IOU_THRS), 3)))          # variant -> [thr, tp/fp/fn]
    var_img = defaultdict(lambda: np.zeros((n_img, 3)))                    # variant -> per-image @0.5
    can_img = defaultdict(lambda: np.zeros((n_img, 3)))                    # canonical on same pairs
    can_sum = defaultdict(lambda: np.zeros(3))
    var_il = defaultdict(lambda: [0, 0])                                   # variant -> [found, total]
    var_presence = defaultdict(list)
    cat_sum = defaultdict(lambda: np.zeros(3))
    cat_pairs = defaultdict(int)
    cat_neg = defaultdict(lambda: [0, 0])                                  # cat -> [hallucinated, total]
    count_rows = []                                                        # (n_gt, n_pred, tp, fp, fn)
    size_hit = {name: [0, 0] for _, _, name in SIZE_BINS}
    matched_ious = []
    neg = {k: dict(n=0, fp=0, n_masks=0) for k in ("neg_hard", "neg_easy")}
    presence = defaultdict(list)
    max_q = defaultdict(list)
    sweep_thrs = np.round(np.arange(0.1, 0.91, 0.1), 1)
    sweep = {float(t): dict(pos=np.zeros(3), il=np.zeros(4)) for t in sweep_thrs}  # il: tp fp tn fn
    prompt_seconds, backbone_seconds = [], []
    examples = dict(hallucination=[], typo_miss=[], synonym_miss=[])

    for r in records:
        iid = r["image_id"]
        i = img_index[iid]
        backbone_seconds.append(r["backbone_seconds"])
        anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=None))
        by_cat = defaultdict(lambda: ([], [], []))
        for a in anns:
            g, c, areas = by_cat[a["category_id"]]
            if a["iscrowd"]:
                c.append(coco.annToRLE(a))
            else:
                g.append(coco.annToRLE(a))
                areas.append(a["area"])
        canon = {}
        for p in r["prompts"]:
            prompt_seconds.append(p["seconds"])
            c = p["category_id"]
            presence[p["kind"] if p["variant"] == "canonical" else None].append(p["presence"])
            if p["kind"] != "pos":
                found = any(d["score"] > thr for d in p["dets"])
                neg[p["kind"]]["n"] += 1
                neg[p["kind"]]["fp"] += found
                neg[p["kind"]]["n_masks"] += sum(d["score"] > thr for d in p["dets"])
                max_q[p["kind"]].append(p["max_q_prob"])
                cat_neg[c][0] += found
                cat_neg[c][1] += 1
                for t in sweep_thrs:
                    hit = any(d["score"] > t for d in p["dets"])
                    sweep[float(t)]["il"] += [0, hit, not hit, 0]
                if found:
                    top = max(d["score"] for d in p["dets"])
                    examples["hallucination"].append(dict(
                        image_id=iid, prompt=p["prompt"], kind=p["kind"], score=top,
                        present=sorted(cats[k] for k in by_cat)))
                continue

            gts, crowds, areas = by_cat[c]
            e = evaluate(p["dets"], gts, crowds, thr)
            row = np.stack([e["tp"], e["fp"], e["fn"]], axis=1)
            v = p["variant"]
            var_sum[v] += row
            var_img[v][i] += row[0]
            var_il[v][0] += e["n_pred"] > 0
            var_il[v][1] += 1
            var_presence[v].append(p["presence"])
            if v == "canonical":
                canon[c] = (row[0], e)
                cat_sum[c] += row[0]
                cat_pairs[c] += 1
                max_q["pos"].append(p["max_q_prob"])
                count_rows.append((e["n_gt"], e["n_pred"], *row[0]))
                matched_ious.extend(e["matched_ious"].tolist())
                for area, hit in zip(areas, e["gt_hit"]):
                    for lo, hi, name in SIZE_BINS:
                        if lo <= area < hi:
                            size_hit[name][0] += bool(hit)
                            size_hit[name][1] += 1
                for t in sweep_thrs:
                    et = evaluate(p["dets"], gts, crowds, t)
                    sweep[float(t)]["pos"] += [et["tp"][0], et["fp"][0], et["fn"][0]]
                    hit = et["n_pred"] > 0
                    sweep[float(t)]["il"] += [hit, 0, 0, not hit]
            else:
                crow, ce = canon[c]
                can_img[v][i] += crow
                can_sum[v] += crow
                if v in ("typo", "synonym") and ce["tp"][0] == ce["n_gt"] and e["n_pred"] == 0:
                    examples[v + "_miss"].append(dict(
                        image_id=iid, prompt=p["prompt"], canonical=cats[c],
                        presence=p["presence"], n_gt=e["n_gt"]))

    # ---- summarise ----
    can = var_sum["canonical"]
    pm_f1 = float(np.mean([f1(*can[k]) for k in range(len(IOU_THRS))]))
    il_tp, il_fn = var_il["canonical"][0], var_il["canonical"][1] - var_il["canonical"][0]

    def il_mcc(kinds):
        n = sum(neg[k]["n"] for k in kinds)
        fp_ = sum(neg[k]["fp"] for k in kinds)
        return mcc(il_tp, fp_, n - fp_, il_fn)

    il_all = il_mcc(["neg_hard", "neg_easy"])
    overall = dict(
        n_images=n_img, n_positive_pairs=var_il["canonical"][1],
        n_gt_instances=int(can[0][0] + can[0][2]),
        **{k + "@0.5": v for k, v in prf(*can[0]).items()},
        f1_at_0_75=f1(*can[5]), pmF1=pm_f1,
        IL_MCC=il_all, IL_MCC_hard_only=il_mcc(["neg_hard"]), IL_MCC_easy_only=il_mcc(["neg_easy"]),
        cgF1=100 * pm_f1 * il_all,
        image_level_recall=il_tp / max(il_tp + il_fn, 1),
        mean_matched_iou=float(np.mean(matched_ious)), median_matched_iou=float(np.median(matched_ious)),
    )

    variants = {}
    for v, s in var_sum.items():
        d = dict(n_pairs=var_il[v][1], **prf(*s[0]),
                 pmF1=float(np.mean([f1(*s[k]) for k in range(len(IOU_THRS))])),
                 image_level_recall=var_il[v][0] / var_il[v][1],
                 mean_presence=float(np.mean(var_presence[v])))
        if v != "canonical":
            d["canonical_f1_same_pairs"] = f1(*can_sum[v])
            d["delta_f1"] = d["f1"] - d["canonical_f1_same_pairs"]
            d["delta_f1_ci95"] = boot_f1_delta(var_img[v], can_img[v])
        variants[v] = d

    negatives = {k: dict(n=v["n"], image_level_fpr=v["fp"] / max(v["n"], 1),
                         masks_per_false_alarm=v["n_masks"] / max(v["fp"], 1))
                 for k, v in neg.items()}
    bins = np.linspace(0, 1, 21)
    presence_hist = {k: np.histogram(presence[k], bins)[0].tolist() for k in ("pos", "neg_hard", "neg_easy")}
    presence_stats = {k: dict(mean=float(np.mean(presence[k])), median=float(np.median(presence[k])),
                              frac_above_0_5=float(np.mean(np.array(presence[k]) > 0.5)))
                      for k in ("pos", "neg_hard", "neg_easy")}

    cr = np.array(count_rows, dtype=float)
    counting = []
    for lo, hi, name in COUNT_BINS:
        m = (cr[:, 0] >= lo) & (cr[:, 0] <= hi)
        if m.sum() == 0:
            continue
        s = cr[m]
        counting.append(dict(bin=name, n_pairs=int(m.sum()), **prf(s[:, 2].sum(), s[:, 3].sum(), s[:, 4].sum()),
                             mean_gt=float(s[:, 0].mean()), mean_pred=float(s[:, 1].mean()),
                             exact_count_acc=float((s[:, 0] == s[:, 1]).mean()),
                             count_mae=float(np.abs(s[:, 0] - s[:, 1]).mean())))

    per_cat = sorted(
        [dict(category=cats[c], n_pairs=cat_pairs[c], n_gt=int(s[0] + s[2]), **prf(*s),
              absent_n=cat_neg[c][1], absent_false_alarm=cat_neg[c][0]) for c, s in cat_sum.items()],
        key=lambda d: d["f1"])

    ps = np.array(prompt_seconds[50:]) * 1000
    bs = np.array(backbone_seconds[5:]) * 1000
    speed = dict(prompt_ms=dict(median=float(np.median(ps)), mean=float(ps.mean()), p95=float(np.percentile(ps, 95))),
                 backbone_ms=dict(median=float(np.median(bs)), mean=float(bs.mean()), p95=float(np.percentile(bs, 95))),
                 n_prompts=len(prompt_seconds))

    for k in examples:
        key = "score" if k == "hallucination" else "n_gt"
        examples[k] = sorted(examples[k], key=lambda d: -d[key])[:15]
    n_miss = {k: len(v) for k, v in examples.items()}

    out = dict(
        score_threshold=thr, overall=overall, variants=variants, negatives=negatives,
        presence_hist=dict(bin_edges=bins.tolist(), **presence_hist), presence_stats=presence_stats,
        size_recall={k: dict(recall=v[0] / max(v[1], 1), n=v[1]) for k, v in size_hit.items()},
        counting=counting, per_category=per_cat, speed=speed,
        threshold_sweep=[dict(threshold=t, **prf(*s["pos"]), IL_MCC=mcc(*s["il"])) for t, s in sweep.items()],
        examples=examples, n_examples_listed=n_miss,
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(dict(overall=overall, negatives=negatives,
                          variants={k: {m: round(x, 4) if isinstance(x, float) else x for m, x in v.items()}
                                    for k, v in variants.items()},
                          speed=speed), indent=1))


if __name__ == "__main__":
    main()
