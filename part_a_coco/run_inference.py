"""Run SAM 3 text-prompted concept segmentation on a COCO val2017 subset.

For every sampled image the backbone runs once, then SAM 3 is prompted with:
  * every category present in the image, in several wordings (prompts.py)
  * a few absent categories: "hard" (same supercategory as something present)
    and "easy" (unrelated supercategory)

Raw predictions are written to a JSONL file (one line per image) with masks as
COCO RLE, so all metrics can be computed afterwards without the GPU.
The script is resumable: images already in the output file are skipped.
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO

from prompts import make_variants


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ann", required=True, help="instances_val2017.json")
    p.add_argument("--img-dir", required=True, help="val2017 image folder")
    p.add_argument("--ckpt", required=True, help="path to sam3.pt")
    p.add_argument("--out", required=True, help="output JSONL")
    p.add_argument("--num-images", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-hard-neg", type=int, default=2)
    p.add_argument("--n-easy-neg", type=int, default=2)
    p.add_argument("--min-score", type=float, default=0.1,
                   help="keep predictions above this score (analysis thresholds later)")
    p.add_argument("--max-dets", type=int, default=100)
    p.add_argument("--no-amp", action="store_true", help="disable bfloat16 autocast")
    return p.parse_args()


def build_plan(coco, num_images, seed, n_hard, n_easy):
    """Pick images and the prompts to run on each of them."""
    cats = {c["id"]: c for c in coco.loadCats(coco.getCatIds())}
    eligible = []
    for iid in sorted(coco.getImgIds()):
        anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=None))
        if any(not a["iscrowd"] for a in anns):
            eligible.append(iid)
    random.Random(seed).shuffle(eligible)
    chosen = sorted(eligible[:num_images])

    plan = {}
    for iid in chosen:
        rng = random.Random(seed * 1_000_003 + iid)
        anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=None))
        present_any = {a["category_id"] for a in anns}  # includes crowd-only categories
        present = sorted({a["category_id"] for a in anns if not a["iscrowd"]})
        present_supers = {cats[c]["supercategory"] for c in present_any}
        absent = [c for c in sorted(cats) if c not in present_any]
        hard_pool = [c for c in absent if cats[c]["supercategory"] in present_supers]
        easy_pool = [c for c in absent if cats[c]["supercategory"] not in present_supers]

        prompts = []
        for c in present:
            for variant, text in make_variants(cats[c]["name"]).items():
                if text is not None:
                    prompts.append(dict(kind="pos", variant=variant, category_id=c, prompt=text))
        for kind, pool, n in (("neg_hard", hard_pool, n_hard), ("neg_easy", easy_pool, n_easy)):
            for c in rng.sample(pool, min(n, len(pool))):
                prompts.append(dict(kind=kind, variant="canonical", category_id=c,
                                    prompt=cats[c]["name"]))
        plan[iid] = prompts
    return plan


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.inference_mode()
def ground(processor, state, prompt, min_score, max_dets):
    """One text prompt on an already-encoded image.

    Mirrors Sam3Processor.set_text_prompt, but keeps the presence score and the
    per-query score separately and returns everything above `min_score`.
    """
    from sam3.model import box_ops
    from sam3.model.data_misc import interpolate

    model = processor.model
    sync()
    t0 = time.perf_counter()
    state["backbone_out"].update(model.backbone.forward_text([prompt], device=processor.device))
    state["geometric_prompt"] = model._get_dummy_prompt()
    out = model.forward_grounding(
        backbone_out=state["backbone_out"],
        find_input=processor.find_stage,
        geometric_prompt=state["geometric_prompt"],
        find_target=None,
    )
    sync()
    seconds = time.perf_counter() - t0

    q_prob = out["pred_logits"].float().sigmoid()[0].reshape(-1)  # per-query match prob
    presence = out["presence_logit_dec"].float().sigmoid()[0].reshape(-1)[0]
    score = q_prob * presence  # what Sam3Processor thresholds at 0.5

    keep = torch.nonzero(score > min_score).flatten()
    keep = keep[score[keep].argsort(descending=True)][:max_dets]

    h, w = state["original_height"], state["original_width"]
    dets = []
    if keep.numel() > 0:
        masks = interpolate(
            out["pred_masks"][0][keep].float().unsqueeze(1), (h, w),
            mode="bilinear", align_corners=False,
        ).sigmoid() > 0.5
        masks = masks[:, 0].cpu().numpy()
        boxes = box_ops.box_cxcywh_to_xyxy(out["pred_boxes"][0][keep].float())
        boxes = (boxes * torch.tensor([w, h, w, h], device=boxes.device)).cpu().tolist()
        for i, k in enumerate(keep.tolist()):
            rle = mask_utils.encode(np.asfortranarray(masks[i].astype(np.uint8)))
            rle["counts"] = rle["counts"].decode("ascii")
            dets.append(dict(score=float(score[k]), q_prob=float(q_prob[k]),
                             bbox_xyxy=[round(v, 1) for v in boxes[i]], rle=rle))
    return dict(presence=float(presence), max_q_prob=float(q_prob.max()),
                seconds=seconds, dets=dets)


def main():
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    coco = COCO(args.ann)
    plan = build_plan(coco, args.num_images, args.seed, args.n_hard_neg, args.n_easy_neg)
    n_prompts = sum(len(v) for v in plan.values())
    by_kind = defaultdict(int)
    for v in plan.values():
        for p in v:
            by_kind[p["kind"]] += 1
    print(f"plan: {len(plan)} images, {n_prompts} prompts {dict(by_kind)}", flush=True)

    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {json.loads(line)["image_id"] for line in f if line.strip()}
        print(f"resuming: {len(done)} images already done", flush=True)

    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_sam3_image_model(checkpoint_path=args.ckpt, load_from_HF=False)
    processor = Sam3Processor(model)
    n_params = sum(p.numel() for p in model.parameters())
    torch.cuda.reset_peak_memory_stats()

    amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=not args.no_amp)
    t_start = time.perf_counter()
    with amp, open(out_path, "a") as f:
        for n, (iid, prompts) in enumerate(plan.items()):
            if iid in done:
                continue
            info = coco.loadImgs(iid)[0]
            image = Image.open(Path(args.img_dir) / info["file_name"]).convert("RGB")
            sync()
            t0 = time.perf_counter()
            state = processor.set_image(image)
            sync()
            backbone_seconds = time.perf_counter() - t0

            results = []
            for p in prompts:
                r = ground(processor, state, p["prompt"], args.min_score, args.max_dets)
                results.append({**p, **r})
            f.write(json.dumps(dict(image_id=iid, width=info["width"], height=info["height"],
                                    backbone_seconds=backbone_seconds, prompts=results)) + "\n")
            f.flush()
            if (n + 1) % 25 == 0:
                el = time.perf_counter() - t_start
                print(f"[{n + 1}/{len(plan)}] {el:.0f}s elapsed", flush=True)

    meta = dict(
        args=vars(args), n_images=len(plan), n_prompts=n_prompts, prompts_by_kind=dict(by_kind),
        n_params=n_params, torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0), python=sys.version.split()[0],
        peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9,
        wall_seconds=time.perf_counter() - t_start,
    )
    with open(out_path.with_suffix(".meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print("done", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
