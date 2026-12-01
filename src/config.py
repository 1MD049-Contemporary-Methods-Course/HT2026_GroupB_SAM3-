"""Central configuration: paths, classes, seeds. Every script imports from here."""
import os
from pathlib import Path

# ---- paths ---------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]           # Code and saved results
STORAGE = Path(os.environ.get(
    "FISHEYE_STORAGE", PROJECT_ROOT / ".fisheye-work"
)).expanduser()
DATA_ROOT = Path(os.environ.get("FISHEYE_DATA_ROOT", STORAGE / "data" / "Fisheye8K")).expanduser()
HF_CACHE = STORAGE / "hf_cache"
RAW_OUT = STORAGE / "outputs"                                   # raw per-image predictions
RESULTS = PROJECT_ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

# ---- dataset ---------------------------------------------------------------
# FishEye8K COCO category ids (verified against the json in step 1)
CLASSES = ["Bus", "Bike", "Car", "Pedestrian", "Truck"]
TEST_CAMERAS = [1, 2, 4, 7]  # official split
# Validation = whole TRAIN cameras held out (chosen by user in step 2, option A):
#   cam 3 = only train camera with night frames; cam 10 = most Truck boxes among small cameras.
VAL_CAMERAS = [3, 10]
# Fine-tuned YOLOv8x is trained on the remaining train cameras only (no retrain on train+val).
TIME_OF_DAY = {"A": "afternoon", "E": "evening", "N": "night", "M": "morning"}

# Paper size thresholds (pixels^2): small <= 64^2, medium 64^2-192^2, large > 192^2
AREA_RNG = [[0, 1e10], [0, 64 ** 2], [64 ** 2, 192 ** 2], [192 ** 2, 1e10]]

SEED = 0

# Radial x size analysis (step 10). Rings chosen from the val GT distribution of r (~quartiles;
# almost no GT at r < 0.4, so equal-width rings would leave the inner rings empty). User-approved.
RING_EDGES = [0.0, 0.5, 0.65, 0.8, float("inf")]
RING_LABELS = ["<0.5", "0.5-0.65", "0.65-0.8", ">=0.8"]
SIZE_EDGES = [0, 32, 64, 128, float("inf")]          # sqrt(box area) in px
SIZE_LABELS = ["<32", "32-64", "64-128", ">128"]

# ---- SAM 3.1 inference -------------------------------------------------------
# All candidate prompts are run once on val; step 6 chooses the subset.
SAM_PROMPTS = ["car", "van", "bus", "truck", "person", "motorcycle", "scooter", "bicycle"]
SAM_SCORE_FLOOR = 0.0      # keep all 200 queries (boxes + scores)
SAM_MASK_FLOOR = 0.1       # store masks (RLE) only for score >= this (user decision, DECISIONS.md #9)
# (YOLOv8x baselines dropped by user decision, see DECISIONS.md #5)
