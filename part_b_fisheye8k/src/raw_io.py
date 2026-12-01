"""Raw prediction storage: one pickle per image, so every metric can be recomputed without the GPU.

Per-image record (dict):
  file_name, image_id, width, height, t_encode_s,
  prompts: {prompt: {boxes (N,4) float32 xyxy px, scores (N,) float32,
                     mask_idx (K,) int  -> indices into boxes that have a stored mask,
                     masks_rle [K COCO RLE dicts],  t_prompt_s}}
"""
import pickle
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils

from config import RAW_OUT


def raw_dir(model: str, split: str) -> Path:
    d = RAW_OUT / model / split / "per_image"
    d.mkdir(parents=True, exist_ok=True)
    return d


def encode_masks(masks: np.ndarray):
    """(K,H,W) bool -> list of COCO RLE (counts as str, JSON-safe)."""
    if len(masks) == 0:
        return []
    rles = mask_utils.encode(np.asfortranarray(masks.transpose(1, 2, 0).astype(np.uint8)))
    for r in rles:
        r["counts"] = r["counts"].decode("ascii")
    return rles


def save_record(path: Path, rec: dict):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.rename(path)  # atomic: half-written files never look finished


def load_record(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def iter_records(model: str, split: str):
    for p in sorted(raw_dir(model, split).glob("*.pkl")):
        yield load_record(p)
