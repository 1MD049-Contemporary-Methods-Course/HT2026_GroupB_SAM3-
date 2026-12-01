"""Fast image-level bootstrap of COCO AP: run COCOeval.evaluate() ONCE, then re-accumulate with image weights.

A bootstrap replicate that draws image i w_i times is equivalent to weighting all of image i's GT and
detections by w_i, so the precision/recall curve is built from weighted cumulative sums instead of
re-matching boxes. The accumulation below follows pycocotools COCOeval.accumulate() exactly
(same tp/fp/ignore rules, right-to-left precision envelope, 101 recall thresholds, maxDets 100);
with all weights = 1 it reproduces coco_map() (checked in step 9).
"""
import contextlib
import io

import numpy as np
from pycocotools.cocoeval import COCOeval

from config import AREA_RNG, CLASSES


def truncate(results, conf_min, max_dets=100):
    res = [r for r in results if r["score"] >= conf_min]
    by = {}
    for r in res:
        by.setdefault((r["image_id"], r["category_id"]), []).append(r)
    return [r for v in by.values() for r in sorted(v, key=lambda r: -r["score"])[:max_dets]]


def prepare(gt, results, conf_min, img_ids, max_dets=100):
    """gt: COCO object; img_ids: list of image ids defining the weight vector order."""
    res = truncate(results, conf_min, max_dets)
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(res)
        ev = COCOeval(gt, dt, "bbox")
        ev.params.areaRng = AREA_RNG
        ev.params.maxDets = [1, 10, max_dets]
        ev.params.imgIds = list(img_ids)
        ev.evaluate()
    p = ev.params
    I, A = len(p.imgIds), len(p.areaRng)
    T, R = len(p.iouThrs), len(p.recThrs)
    pos = {i: n for n, i in enumerate(p.imgIds)}
    out = dict(T=T, R=R, recThrs=p.recThrs, cats=p.catIds, n_img=I, cell={})
    for k, cid in enumerate(p.catIds):
        for a in range(A):
            E = [ev.evalImgs[k * A * I + a * I + i] for i in range(I)]
            sc, tp, fp, im = [], [], [], []
            npig = np.zeros(I)
            for i, e in enumerate(E):
                if e is None:
                    continue
                s = np.asarray(e["dtScores"][:max_dets])
                dtm = e["dtMatches"][:, :max_dets]; dig = e["dtIgnore"][:, :max_dets]
                sc.append(s); tp.append(np.logical_and(dtm, ~dig)); fp.append(np.logical_and(~dtm.astype(bool), ~dig))
                im.append(np.full(len(s), i)); npig[i] = np.count_nonzero(e["gtIgnore"] == 0)
            if sc:
                sc = np.concatenate(sc); order = np.argsort(-sc, kind="mergesort")
                tp = np.concatenate(tp, 1)[:, order].astype(float); fp = np.concatenate(fp, 1)[:, order].astype(float)
                im = np.concatenate(im)[order]
            else:
                tp = fp = np.zeros((T, 0)); im = np.zeros(0, int)
            out["cell"][(k, a)] = dict(tp=tp, fp=fp, im=im, npig=npig)
    return out


def ap_weighted(prep, w):
    """w: weight per image (len n_img, order of img_ids). Returns metric dict like coco_map()."""
    T, R, rt = prep["T"], prep["R"], prep["recThrs"]
    K, A = len(prep["cats"]), 4
    prec = -np.ones((T, R, K, A))
    for (k, a), c in prep["cell"].items():
        npig = float(np.dot(w, c["npig"]))
        if npig == 0:
            continue
        wd = w[c["im"]]
        tps = np.cumsum(c["tp"] * wd, 1); fps = np.cumsum(c["fp"] * wd, 1)
        keep = wd > 0
        tps, fps = tps[:, keep], fps[:, keep]
        nd = tps.shape[1]
        for t in range(T):
            q = np.zeros(R)
            if nd:
                rc = tps[t] / npig
                pr = tps[t] / (fps[t] + tps[t] + np.spacing(1))
                pr = np.maximum.accumulate(pr[::-1])[::-1]
                inds = np.searchsorted(rc, rt, side="left")
                ok = inds < nd
                q[ok] = pr[inds[ok]]
            prec[t, :, k, a] = q

    def mean(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else float("nan")

    out = {"mAP50_95": mean(prec[:, :, :, 0]), "mAP50": mean(prec[0, :, :, 0]),
           "AP_S": mean(prec[:, :, :, 1]), "AP_M": mean(prec[:, :, :, 2]), "AP_L": mean(prec[:, :, :, 3])}
    for k, cid in enumerate(prep["cats"]):
        out[f"AP50_95_{CLASSES[cid]}"] = mean(prec[:, :, k, 0])
        out[f"AP50_{CLASSES[cid]}"] = mean(prec[0, :, k, 0])
    return out
