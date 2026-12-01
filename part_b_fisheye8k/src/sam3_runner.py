"""SAM 3.1 loading + single-image multi-prompt inference (image encoded once)."""
import os
import time

from config import HF_CACHE

os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE / "hub"))

import torch
from huggingface_hub import hf_hub_download
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

SAM3_REPO = "facebook/sam3.1"
SAM3_CHECKPOINT = "sam3.1_multiplex.pt"
SAM3_CHECKPOINT_REVISION = "daa63191845a41281374e725f4c9e51c7a824460"


def load_sam31(score_floor: float = 0.0):
    """Build the SAM 3 image model and load the SAM 3.1 checkpoint (detector weights).

    Returns (processor, load_report). score_floor = processor confidence threshold;
    keep it low so that all queries are saved and thresholds are applied offline.
    """
    ckpt = hf_hub_download(
        repo_id=SAM3_REPO, filename=SAM3_CHECKPOINT, revision=SAM3_CHECKPOINT_REVISION,
    )
    model = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False)
    # re-check the load explicitly (builder uses strict=False and only prints)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = sd.get("model", sd)
    det = {k.replace("detector.", ""): v for k, v in sd.items() if "detector" in k}
    own = model.state_dict()
    missing = sorted(set(own) - set(det))
    unexpected = sorted(set(det) - set(own))
    shape_mismatch = [k for k in set(own) & set(det) if own[k].shape != det[k].shape]
    report = dict(ckpt=ckpt, n_model_keys=len(own), n_ckpt_detector_keys=len(det),
                  missing=missing, unexpected=unexpected, shape_mismatch=shape_mismatch)
    processor = Sam3Processor(model, confidence_threshold=score_floor)
    return processor, report


@torch.inference_mode()
def run_image(processor, image, prompts, mask_floor=None):
    """Encode `image` (PIL RGB) once, run every text prompt on the cached features.

    Returns dict prompt -> {boxes (N,4 xyxy px, np), scores (N,), masks (H,W bool np),
    mask_idx, t_prompt_s}, plus 't_encode_s'. If mask_floor is given, only masks with
    score >= mask_floor are copied to CPU (masks[i] belongs to boxes[mask_idx[i]]).
    Note: SAM 3 requires bfloat16 (perflib addmm_act always casts to bf16), so pure fp32 is not possible.
    """
    out = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        state = processor.set_image(image)
        torch.cuda.synchronize(); out["t_encode_s"] = time.perf_counter() - t0
        for p in prompts:
            t0 = time.perf_counter()
            st = processor.set_text_prompt(state=state, prompt=p)
            scores = st["scores"].float()
            idx = (torch.nonzero(scores >= mask_floor).squeeze(1) if mask_floor is not None
                   else torch.arange(len(scores), device=scores.device))
            res = dict(boxes=st["boxes"].float().cpu().numpy(),
                       scores=scores.cpu().numpy(),
                       mask_idx=idx.cpu().numpy(),
                       masks=st["masks"].squeeze(1)[idx].cpu().numpy())
            torch.cuda.synchronize(); res["t_prompt_s"] = time.perf_counter() - t0
            out[p] = res
    return out
