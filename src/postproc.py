"""Turn raw SAM 3.1 per-prompt outputs into FishEye8K-class detections.

Steps: prompt -> class mapping, optional rider merge (Bike rule b), class-wise NMS.
Boxes stay SAM 3.1's own box output (xyxy px); masks are carried along by reference
(prompt, query index) so the mask analysis can look them up later.
"""
import numpy as np
import torch
from torchvision.ops import batched_nms, box_iou

from config import CLASSES

CLS_ID = {c: i for i, c in enumerate(CLASSES)}  # matches FishEye8K json ids (Bus 0 ... Truck 4)
TWO_WHEEL = ["motorcycle", "scooter", "bicycle"]


def _gather(rec, prompts):
    b, s, src_p, src_q = [], [], [], []
    for p in prompts:
        r = rec["prompts"][p]
        b.append(r["boxes"]); s.append(r["scores"])
        src_p += [p] * len(r["scores"]); src_q.append(np.arange(len(r["scores"])))
    if not b:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), [], np.zeros(0, int)
    return np.concatenate(b), np.concatenate(s), src_p, np.concatenate(src_q)


def make_detections(rec, prompt_map: dict, bike_mode: str = "a", nms_iou: float = 0.5,
                    score_min: float = 0.001, merge_min_ioa: float = 0.3):
    """Return list of dets: dict(bbox xyxy, score, cls, src=[(prompt, query_idx), ...]).

    prompt_map : prompt -> FishEye8K class (e.g. {"car": "Car", "motorcycle": "Bike", "person": "Pedestrian"}).
    bike_mode  : "a" two-wheeler prompts -> Bike, every person -> Pedestrian.
                 "b" each person box overlapping a two-wheeler box (intersection / person area
                     >= merge_min_ioa) is merged with it (union box, score = max) -> Bike; greedy
                     by score, one-to-one; remaining persons -> Pedestrian; remaining two-wheelers -> Bike.
    """
    dets = []
    by_cls = {}
    for p, c in prompt_map.items():
        by_cls.setdefault(c, []).append(p)

    if bike_mode == "b" and "Pedestrian" in by_cls and "Bike" in by_cls:
        pb, ps, pp, pq = _gather(rec, by_cls["Pedestrian"])
        tb, ts, tp, tq = _gather(rec, by_cls["Bike"])
        km, kt = ps >= score_min, ts >= score_min
        pb, ps, pp, pq = pb[km], ps[km], [x for x, k in zip(pp, km) if k], pq[km]
        tb, ts, tp, tq = tb[kt], ts[kt], [x for x, k in zip(tp, kt) if k], tq[kt]
        used_t = np.zeros(len(tb), bool)
        merged_p = np.zeros(len(pb), bool)
        if len(pb) and len(tb):
            # intersection over person area
            lt = np.maximum(pb[:, None, :2], tb[None, :, :2]); rb = np.minimum(pb[:, None, 2:], tb[None, :, 2:])
            inter = np.clip(rb - lt, 0, None).prod(-1)
            ioa = inter / np.clip((pb[:, 2:] - pb[:, :2]).prod(-1), 1e-6, None)[:, None]
            for i in np.argsort(-ps):
                cand = np.where((ioa[i] >= merge_min_ioa) & ~used_t)[0]
                if len(cand) == 0:
                    continue
                j = cand[np.argmax(ts[cand])]
                used_t[j] = merged_p[i] = True
                box = np.concatenate([np.minimum(pb[i, :2], tb[j, :2]), np.maximum(pb[i, 2:], tb[j, 2:])])
                dets.append(dict(bbox=box, score=float(max(ps[i], ts[j])), cls="Bike",
                                 src=[(pp[i], int(pq[i])), (tp[j], int(tq[j]))]))
        for i in np.where(~merged_p)[0]:
            dets.append(dict(bbox=pb[i], score=float(ps[i]), cls="Pedestrian", src=[(pp[i], int(pq[i]))]))
        for j in np.where(~used_t)[0]:
            dets.append(dict(bbox=tb[j], score=float(ts[j]), cls="Bike", src=[(tp[j], int(tq[j]))]))
        rest = [c for c in by_cls if c not in ("Pedestrian", "Bike")]
    else:
        rest = list(by_cls)

    for c in rest:
        b, s, sp, sq = _gather(rec, by_cls[c])
        for i in np.where(s >= score_min)[0]:
            dets.append(dict(bbox=b[i], score=float(s[i]), cls=c, src=[(sp[i], int(sq[i]))]))

    if not dets:
        return dets
    # class-wise NMS (covers duplicates across prompts of the same class and within a prompt)
    boxes = torch.tensor(np.stack([d["bbox"] for d in dets]), dtype=torch.float32)
    scores = torch.tensor([d["score"] for d in dets])
    labels = torch.tensor([CLS_ID[d["cls"]] for d in dets])
    keep = batched_nms(boxes, scores, labels, nms_iou).numpy()
    return [dets[i] for i in keep]


def to_coco_results(image_id, dets):
    out = []
    for d in dets:
        x0, y0, x1, y1 = (float(v) for v in d["bbox"])
        out.append(dict(image_id=image_id, category_id=CLS_ID[d["cls"]],
                        bbox=[x0, y0, x1 - x0, y1 - y0], score=d["score"]))
    return out


# ---- frozen two-tier settings (DECISIONS.md #15, #16) ---------------------------------------------
TIER1_MAP = {"car": "Car", "bus": "Bus", "truck": "Truck", "motorcycle": "Bike", "pedestrian": "Pedestrian"}
RIDER_PED_SCORE, RIDER_PED_IOU, RIDER_MERGE_IOA = 0.5, 0.5, 0.3


def _drop_pedestrian_like_persons(rec):
    """'person' queries overlapping a 'pedestrian' query (score >= RIDER_PED_SCORE, IoU >= RIDER_PED_IOU)
    get score 0 -> only the remaining persons ('riders') can be merged with a motorcycle."""
    pr, pe = rec["prompts"]["person"], rec["prompts"]["pedestrian"]
    k = pe["scores"] >= RIDER_PED_SCORE
    s = np.array(pr["scores"], copy=True)
    if k.any():
        iou = box_iou(torch.as_tensor(pr["boxes"]), torch.as_tensor(pe["boxes"][k])).numpy()
        s[iou.max(1) >= RIDER_PED_IOU] = 0.0
    return dict(rec, prompts=dict(rec["prompts"], person=dict(pr, scores=s)))


def make_tier_detections(rec, tier: int, nms_iou: float = 0.5):
    """Tier 1: one prompt per class, no merging. Tier 2: tier 1 with Bike replaced by
    motorcycle + rider(person not pedestrian-like) merged boxes (rule b on the filtered persons)."""
    t1 = make_detections(rec, TIER1_MAP, bike_mode="a", nms_iou=nms_iou)
    if tier == 1:
        return t1
    merged = make_detections(_drop_pedestrian_like_persons(rec), {"motorcycle": "Bike", "person": "Pedestrian"},
                             bike_mode="b", nms_iou=nms_iou, merge_min_ioa=RIDER_MERGE_IOA)
    return [d for d in t1 if d["cls"] != "Bike"] + [d for d in merged if d["cls"] == "Bike"]
