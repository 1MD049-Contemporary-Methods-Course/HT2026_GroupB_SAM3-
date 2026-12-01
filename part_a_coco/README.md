# SAM 3 with text prompts: what breaks it and what doesn't

Task 2, Group B, 1MD049 (2026). We explore the text-prompt behaviour of
[SAM 3](https://github.com/facebookresearch/sam3) (Promptable Concept Segmentation)
on a 2,000-image subset of COCO val2017, using 45,970 prompts.

**Report / slides:** [SAM3_Task2_results.pdf](SAM3_Task2_results.pdf) (source: `report.html`)

Authors: Zihao YANG, Hsuan Chu CHAO, Ho Yu LAU

## Questions

1. How much does the wording of the prompt matter (plural, article, upper case, sentence, synonym, typo)?
2. Does SAM 3 stay silent when the prompted concept is not in the image?
3. Can the number of returned masks be trusted as a count?

Also measured: recall by object size, F1 by category, sensitivity to the score threshold, runtime and memory.

## Main results

Plain category name as prompt, masks with score above 0.5, mask IoU 0.5:

| Precision | Recall | F1 | Matched-mask IoU | IL_MCC | cgF1 |
|---|---|---|---|---|---|
| 0.71 | 0.76 | 0.73 | 0.82 | 0.91 | 46.2 |

| Property | Result |
|---|---|
| Upper case, article, plural | no measurable change in F1 |
| Synonym (38 of 80 categories) | −1.8 points F1 |
| Sentence ("the dog in the image") | −18.6 points F1 |
| Typo (two inner letters swapped) | −64.5 points F1 (0.73 to 0.09) |
| False alarms on absent concepts | 1.4% (related category present), 0.3% (unrelated) |
| Counting | instance F1 stays at 0.72 to 0.75; exact count falls from 74% (1 object) to 13% (11+) |
| Object size | recall 0.62 small, 0.85 medium, 0.87 large |
| Cost (RTX 5090, bfloat16) | 35 ms per image, 32 ms per prompt, 5.3 GB peak GPU memory |

cgF1 here is not comparable to the 54.1 the SAM 3 paper reports on SA-Co/Gold: the data and
the share of absent-concept prompts differ. COCO annotations are not exhaustive, so some
counted errors are label noise. See the limitations page of the report.

## Files

| File | What it does |
|---|---|
| `prompts.py` | Builds the wording variants for each COCO category |
| `run_inference.py` | Runs SAM 3 on the image subset, saves raw masks (COCO RLE) and scores as JSONL |
| `analyze.py` | Matching and metrics (F1, pmF1, IL_MCC, cgF1, bootstrap intervals, counting, size, per-category) |
| `make_figures.py` | Draws the figures in `figures/` from the compact results file |
| `viz.py` | Renders qualitative examples (image + predicted masks) |
| `results/results.min.json` | All numbers used in the report |
| `results/run_meta.json` | Run configuration, hardware and software versions |
| `figures/` | The six figures used in the report |

The 229 MB file of raw predictions is not in the repository.
`results/results.min.json` is a compact export of the `analyze.py` output (floats rounded to
4 decimals, per-category rows stored as arrays); the small export script is not included.

## Reproducing

Requirements: Python 3.12, PyTorch 2.7 or newer with CUDA, the `sam3` package from the official
repository, plus `einops`, `pycocotools`, `scipy`, `matplotlib`, `pillow`. The weights (`sam3.pt`)
are gated on [Hugging Face](https://huggingface.co/facebook/sam3); we used the
[ModelScope mirror](https://modelscope.cn/models/facebook/sam3).

```bash
python run_inference.py --ann annotations/instances_val2017.json --img-dir val2017 \
    --ckpt sam3.pt --out out/full.jsonl --num-images 2000 --seed 0

python analyze.py --ann annotations/instances_val2017.json --preds out/full.jsonl \
    --out out/full_results.json

python make_figures.py results/results.min.json figures
```

The full run took 28 minutes on one RTX 5090.

## Links

- Paper: Carion et al., "SAM 3: Segment Anything with Concepts", 2025. https://arxiv.org/abs/2511.16719
- Code: https://github.com/facebookresearch/sam3
- Dataset: https://cocodataset.org/#download
