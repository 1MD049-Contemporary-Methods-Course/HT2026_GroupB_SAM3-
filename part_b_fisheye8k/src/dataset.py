"""FishEye8K dataset helpers (COCO json loading, filename parsing)."""
import json
import re
from pathlib import Path

import pandas as pd

from config import DATA_ROOT

FNAME_RE = re.compile(r"^camera(\d+)_([AENM])_(\d+)\.png$")


def parse_fname(fname: str):
    """camera{X}_{T}_{YYY}.png -> (camera:int, time:str, frame:int)."""
    m = FNAME_RE.match(fname)
    if m is None:
        raise ValueError(f"unexpected filename: {fname}")
    return int(m.group(1)), m.group(2), int(m.group(3))


def split_dir(split: str) -> Path:
    return DATA_ROOT / split


def json_path(split: str) -> Path:
    return split_dir(split) / f"{split}.json"


def load_coco(split: str) -> dict:
    with open(json_path(split)) as f:
        return json.load(f)


def eval_set(name: str):
    """Evaluation subsets used in the project.

    'val'  = train images from VAL_CAMERAS (images live in train/images)
    'test' = official test split
    'trainrest' = train images from the other train cameras (never used for training here: an extra unseen set)
    Returns (coco_dict_subset, image_dir).
    """
    from config import VAL_CAMERAS
    if name == "test":
        return load_coco("test"), split_dir("test") / "images"
    if name in ("val", "trainrest"):
        coco = load_coco("train")
        want = (lambda c: c in VAL_CAMERAS) if name == "val" else (lambda c: c not in VAL_CAMERAS)
        imgs = [im for im in coco["images"] if want(parse_fname(im["file_name"])[0])]
        ids = {im["id"] for im in imgs}
        sub = dict(coco, images=imgs, annotations=[a for a in coco["annotations"] if a["image_id"] in ids])
        return sub, split_dir("train") / "images"
    raise ValueError(name)


def to_frames(coco: dict, split: str):
    """Return (images_df, annotations_df) with camera / time-of-day columns."""
    imgs = pd.DataFrame(coco["images"])
    parsed = imgs["file_name"].map(parse_fname)
    imgs["camera"] = parsed.map(lambda t: t[0])
    imgs["tod"] = parsed.map(lambda t: t[1])
    imgs["split"] = split
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    anns = pd.DataFrame(coco["annotations"])
    anns["cls"] = anns["category_id"].map(cats)
    bb = pd.DataFrame(anns["bbox"].tolist(), columns=["x", "y", "w", "h"])
    anns = pd.concat([anns.drop(columns="bbox"), bb], axis=1)
    anns = anns.merge(imgs[["id", "file_name", "width", "height", "camera", "tod"]]
                      .rename(columns={"id": "image_id"}), on="image_id", how="left")
    return imgs, anns
