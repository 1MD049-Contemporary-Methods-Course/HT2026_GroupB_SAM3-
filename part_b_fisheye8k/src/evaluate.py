"""COCO box evaluation with the FishEye8K paper's size ranges, plus P/R/F1 at a fixed threshold."""
import contextlib
import copy
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from config import AREA_RNG, CLASSES


def make_coco_gt(gt_dict) -> COCO:
    gt = COCO()
    gt.dataset = copy.deepcopy(gt_dict)
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    return gt


def coco_map(gt: COCO, results: list, conf_min: float = 0.0, max_dets: int = 100):
    """mAP@.5:.95, mAP@.5, AP_S/M/L (paper size ranges) overall and per class.

    Only detections with score >= conf_min are used (0.001 = standard; 0.5 = paper protocol).
    """
    res = [r for r in results if r["score"] >= conf_min]
    # COCOeval only uses the top-max_dets detections per (image, category); truncating here is
    # identical in result and much faster with ~200 queries per prompt.
    by = {}
    for r in res:
        by.setdefault((r["image_id"], r["category_id"]), []).append(r)
    res = [r for v in by.values() for r in sorted(v, key=lambda r: -r["score"])[:max_dets]]
    out = {"n_dets": len(res)}
    if not res:
        return out
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(res)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.areaRng = AREA_RNG
        ev.params.maxDets = [1, 10, max_dets]
        ev.evaluate(); ev.accumulate(); ev.summarize()
    s = ev.stats
    out.update({"mAP50_95": s[0], "mAP50": s[1], "mAP75": s[2], "AP_S": s[3], "AP_M": s[4], "AP_L": s[5]})
    # per-class AP from the precision array [T, R, K, A, M]
    prec = ev.eval["precision"]
    for k, cid in enumerate(ev.params.catIds):
        name = CLASSES[cid]
        p_all = prec[:, :, k, 0, -1]
        p50 = prec[0, :, k, 0, -1]
        out[f"AP50_95_{name}"] = float(np.mean(p_all[p_all > -1])) if (p_all > -1).any() else float("nan")
        out[f"AP50_{name}"] = float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else float("nan")
    return out


def _iou_xywh(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ax1, ay1 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax1[:, None], bx1[None]) - np.maximum(a[:, 0][:, None], b[:, 0][None]), 0, None)
    ih = np.clip(np.minimum(ay1[:, None], by1[None]) - np.maximum(a[:, 1][:, None], b[:, 1][None]), 0, None)
    inter = iw * ih
    return inter / (a[:, 2:].prod(1)[:, None] + b[:, 2:].prod(1)[None] - inter + 1e-9)


def match_all(gt_dict, results, iou_thr: float = 0.5):
    """One greedy, score-ordered, class-aware matching pass over all detections.

    Because matching is greedy in score order, the outcome for a detection depends only on
    higher-scored detections; so the flags below are exact for EVERY confidence threshold t:
      TP(t) = sum(det_tp & det_score >= t), FP(t) = sum(~det_tp & det_score >= t),
      a GT is found at t  <=>  gt_match_score >= t.
    Returns dict of numpy arrays: det_{image,cls,score,tp}, gt_{ann_id,image,cls,match_score}.
    """
    by_key_gt, by_key_dt = {}, {}
    for a in gt_dict["annotations"]:
        by_key_gt.setdefault((a["image_id"], a["category_id"]), []).append(a)
    for i, r in enumerate(results):
        by_key_dt.setdefault((r["image_id"], r["category_id"]), []).append(i)
    det_tp = np.zeros(len(results), bool)
    gt_ids, gt_img, gt_cls, gt_ms = [], [], [], []
    for key in set(by_key_gt) | set(by_key_dt):
        g = by_key_gt.get(key, [])
        d = sorted(by_key_dt.get(key, []), key=lambda i: -results[i]["score"])
        ms = np.full(len(g), -np.inf)
        if g and d:
            iou = _iou_xywh([results[i]["bbox"] for i in d], [a["bbox"] for a in g])
            used = np.zeros(len(g), bool)
            for k, i in enumerate(d):
                cand = np.where(~used & (iou[k] >= iou_thr))[0]
                if len(cand):
                    j = cand[np.argmax(iou[k, cand])]
                    used[j] = True; det_tp[i] = True; ms[j] = results[i]["score"]
        gt_ids += [a["id"] for a in g]; gt_img += [key[0]] * len(g); gt_cls += [key[1]] * len(g); gt_ms += list(ms)
    return dict(det_image=np.array([r["image_id"] for r in results]), det_cls=np.array([r["category_id"] for r in results]),
                det_score=np.array([r["score"] for r in results]), det_tp=det_tp,
                gt_ann_id=np.array(gt_ids), gt_image=np.array(gt_img), gt_cls=np.array(gt_cls),
                gt_match_score=np.array(gt_ms))


def prf_sweep(m, thresholds, cls=None, gt_mask=None, det_mask=None):
    """P/R/F1 at each threshold from a match_all() result (optionally one class / a subset)."""
    dm = np.ones(len(m["det_score"]), bool) if det_mask is None else det_mask.copy()
    gm = np.ones(len(m["gt_match_score"]), bool) if gt_mask is None else gt_mask.copy()
    if cls is not None:
        dm &= m["det_cls"] == cls; gm &= m["gt_cls"] == cls
    s, tp, gms = m["det_score"][dm], m["det_tp"][dm], m["gt_match_score"][gm]
    out = []
    for t in thresholds:
        TP = int((tp & (s >= t)).sum()); FP = int((~tp & (s >= t)).sum()); FN = int(len(gms) - (gms >= t).sum())
        P = TP / max(TP + FP, 1); R = TP / max(TP + FN, 1)
        out.append(dict(thr=t, TP=TP, FP=FP, FN=FN, P=P, R=R, F1=2 * P * R / max(P + R, 1e-9)))
    return out


def match_image(gt_boxes, gt_cls, det_boxes, det_scores, det_cls, iou_thr: float = 0.5):
    """Greedy class-aware matching for one image (boxes xywh).

    Returns (gt_matched bool[G], det_tp bool[D]) -- same rule as match_at_threshold.
    """
    gt_boxes = np.asarray(gt_boxes, float).reshape(-1, 4); det_boxes = np.asarray(det_boxes, float).reshape(-1, 4)
    gt_cls = np.asarray(gt_cls); det_cls = np.asarray(det_cls); det_scores = np.asarray(det_scores)
    gm = np.zeros(len(gt_boxes), bool); tp = np.zeros(len(det_boxes), bool)
    for c in set(gt_cls.tolist()) & set(det_cls.tolist()):
        gi = np.where(gt_cls == c)[0]
        di = np.where(det_cls == c)[0]
        di = di[np.argsort(-det_scores[di])]
        iou = _iou_xywh(det_boxes[di], gt_boxes[gi])
        for k, d in enumerate(di):
            cand = np.where(~gm[gi] & (iou[k] >= iou_thr))[0]
            if len(cand):
                gm[gi[cand[np.argmax(iou[k, cand])]]] = True
                tp[d] = True
    return gm, tp


def match_at_threshold(gt_dict, results, conf: float, iou_thr: float = 0.5):
    """Greedy per-image, per-class matching (score-sorted, IoU >= iou_thr).

    Returns per-class TP/FP/FN and P/R/F1 (overall = micro over classes).
    """
    gts = {}
    for a in gt_dict["annotations"]:
        gts.setdefault((a["image_id"], a["category_id"]), []).append(a["bbox"])
    dts = {}
    for r in results:
        if r["score"] >= conf:
            dts.setdefault((r["image_id"], r["category_id"]), []).append((r["score"], r["bbox"]))
    stats = {c: dict(TP=0, FP=0, FN=0) for c in CLASSES}
    for key in set(gts) | set(dts):
        c = CLASSES[key[1]]
        g = gts.get(key, [])
        d = sorted(dts.get(key, []), key=lambda t: -t[0])
        if not d:
            stats[c]["FN"] += len(g); continue
        if not g:
            stats[c]["FP"] += len(d); continue
        iou = _iou_xywh([x[1] for x in d], g)
        used = np.zeros(len(g), bool)
        for i in range(len(d)):
            cand = np.where(~used & (iou[i] >= iou_thr))[0]
            if len(cand):
                used[cand[np.argmax(iou[i, cand])]] = True
                stats[c]["TP"] += 1
            else:
                stats[c]["FP"] += 1
        stats[c]["FN"] += int((~used).sum())
    tot = {k: sum(s[k] for s in stats.values()) for k in ["TP", "FP", "FN"]}
    for s in list(stats.values()) + [tot]:
        s["P"] = s["TP"] / max(s["TP"] + s["FP"], 1)
        s["R"] = s["TP"] / max(s["TP"] + s["FN"], 1)
        s["F1"] = 2 * s["P"] * s["R"] / max(s["P"] + s["R"], 1e-9)
    stats["all"] = tot
    return stats
