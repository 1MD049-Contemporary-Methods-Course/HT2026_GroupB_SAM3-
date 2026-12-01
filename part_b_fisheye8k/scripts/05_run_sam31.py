"""Step 5 (and 8): run zero-shot SAM 3.1 with all candidate prompts on an eval set; save raw outputs.

Usage: python scripts/05_run_sam31.py --set val [--tag sam31] [--limit N]
Resumable: images whose pickle already exists are skipped.
The GPU loop runs in the main thread; mask RLE encoding + saving runs in a background
writer thread, so CPU and GPU work overlap (outputs are identical to sequential processing).
Writes (under storage/outputs/<tag>/<set>/):
  per_image/<file>.pkl      raw boxes/scores (all 200 queries) + mask RLE (score >= SAM_MASK_FLOOR)
  gt.json                   COCO GT for this set
  timing_<run>.csv          per image: encode, per-prompt GPU time, main-loop time, writer time
  run_info_<run>.json       GPU, peak memory, versions, settings
"""
import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from PIL import Image

from config import RAW_OUT, SAM_MASK_FLOOR, SAM_PROMPTS, SAM_SCORE_FLOOR, SEED
from dataset import eval_set
from raw_io import encode_masks, raw_dir, save_record
from sam3_runner import load_sam31, run_image

ap = argparse.ArgumentParser()
ap.add_argument("--set", required=True, choices=["val", "test", "trainrest"])
ap.add_argument("--tag", default="sam31", help="output folder name (e.g. sam31_verify)")
ap.add_argument("--limit", type=int, default=None, help="debug: first N images only")
ap.add_argument("--only", nargs="*", default=None, help="debug: only these file names")
ap.add_argument("--only-file", default=None, help="text file with one file name per line")
ap.add_argument("--prompts", nargs="*", default=None, help="override PROMPTS (extra-prompt experiments)")
ap.add_argument("--shard", type=int, default=0, help="this process handles images[shard::nshards]")
ap.add_argument("--nshards", type=int, default=1, help="number of processes sharing one GPU")
args = ap.parse_args()
PROMPTS = args.prompts or SAM_PROMPTS
if args.only_file:
    args.only = (args.only or []) + [l.strip() for l in open(args.only_file) if l.strip()]

torch.manual_seed(SEED)
np.random.seed(SEED)
run_id = time.strftime("%Y%m%d_%H%M%S") + (f"_s{args.shard}of{args.nshards}" if args.nshards > 1 else "")
coco, img_dir = eval_set(args.set)
out_root = RAW_OUT / args.tag / args.set
out_dir = raw_dir(args.tag, args.set)
if args.shard == 0:
    json.dump(coco, open(out_root / "gt.json", "w"))

images = sorted(coco["images"], key=lambda im: im["file_name"])
if args.only:
    images = [im for im in images if im["file_name"] in set(args.only)]
images = images[: args.limit][args.shard:: args.nshards]
todo = [im for im in images if not (out_dir / (Path(im["file_name"]).stem + ".pkl")).exists()]
print(f"{args.set}: {len(images)} images, {len(todo)} to do, prompts {PROMPTS}, "
      f"mask floor {SAM_MASK_FLOOR}", flush=True)

processor, rep = load_sam31(score_floor=SAM_SCORE_FLOOR)
print(f"loaded {rep['ckpt']} | missing {rep['missing']} | unexpected {len(rep['unexpected'])}", flush=True)
torch.cuda.reset_peak_memory_stats()

# ---- background writer --------------------------------------------------------
tf = open(out_root / f"timing_{run_id}.csv", "w")
tf.write("file_name,t_encode_s," + ",".join(f"t_{p}_s" for p in PROMPTS) + ",t_main_s,t_write_s,n_masks\n")
q = queue.Queue(maxsize=3)  # bounds RAM: each item holds the kept masks of one image
errors = []


def writer():
    while True:
        item = q.get()
        if item is None:
            break
        try:
            im, out, t_main = item
            t0 = time.perf_counter()
            rec = dict(file_name=im["file_name"], image_id=im["id"], width=im["width"], height=im["height"],
                       t_encode_s=out["t_encode_s"], prompts={})
            n_masks = 0
            for p in PROMPTS:
                r = out[p]
                rec["prompts"][p] = dict(boxes=r["boxes"].astype(np.float32), scores=r["scores"].astype(np.float32),
                                         mask_idx=r["mask_idx"], masks_rle=encode_masks(r["masks"]),
                                         t_prompt_s=r["t_prompt_s"])
                n_masks += len(r["mask_idx"])
            save_record(out_dir / (Path(im["file_name"]).stem + ".pkl"), rec)
            tf.write(f"{im['file_name']},{out['t_encode_s']:.4f}," +
                     ",".join(f"{out[p]['t_prompt_s']:.4f}" for p in PROMPTS) +
                     f",{t_main:.4f},{time.perf_counter() - t0:.4f},{n_masks}\n")
        except Exception as e:  # surface in main thread
            errors.append(repr(e))
        finally:
            q.task_done()


wt = threading.Thread(target=writer, daemon=True)
wt.start()

# ---- GPU loop -------------------------------------------------------------------
t_start = time.time()
for k, im in enumerate(todo):
    if errors:
        raise RuntimeError(f"writer failed: {errors[0]}")
    t0 = time.perf_counter()
    img = Image.open(img_dir / im["file_name"]).convert("RGB")
    assert img.size == (im["width"], im["height"]), im["file_name"]
    out = run_image(processor, img, PROMPTS, mask_floor=SAM_MASK_FLOOR)
    q.put((im, out, time.perf_counter() - t0))
    if k % 100 == 0:
        tf.flush()
        el = time.time() - t_start
        print(f"[{k+1}/{len(todo)}] {im['file_name']} | elapsed {el/60:.1f} min, "
              f"eta {el/(k+1)*(len(todo)-k-1)/60:.1f} min | queue {q.qsize()} | "
              f"peak mem {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
q.put(None)
wt.join()
tf.close()
if errors:
    raise RuntimeError(f"writer failed: {errors[0]}")

info = dict(set=args.set, tag=args.tag, run_id=run_id, n_images_in_set=len(images), n_run=len(todo),
            prompts=PROMPTS, score_floor=SAM_SCORE_FLOOR, mask_floor=SAM_MASK_FLOOR, ckpt=rep["ckpt"],
            missing_keys=rep["missing"], n_unexpected_keys=len(rep["unexpected"]),
            gpu=torch.cuda.get_device_name(0), peak_mem_gib=torch.cuda.max_memory_allocated() / 2**30,
            torch=torch.__version__, autocast="bfloat16", resolution=processor.resolution, seed=SEED,
            wall_time_min=(time.time() - t_start) / 60)
json.dump(info, open(out_root / f"run_info_{run_id}.json", "w"), indent=2)
print("done", info, flush=True)
