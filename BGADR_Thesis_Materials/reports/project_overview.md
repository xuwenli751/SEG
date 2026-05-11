# Project Overview

This folder is a standalone thesis material package for the Potsdam RGB semantic segmentation experiments.

## Task

- Dataset/task: RGB visible-light remote-sensing semantic segmentation on Potsdam-style patches.
- Input/output: `1024 x 1024` RGB patches and 6 semantic classes.
- Main metrics: OA, per-class Precision/Recall/F1/IoU, mean F1, and mean IoU.
- Final test rows are reported with TTA where `test_metrics.csv` records `use_tta=True`.

## Current Method Name

Use `Ours` in figures and result tables.

The method is a clean detail-enhanced A2FPN variant:

```text
C2 + C3 detail fusion -> CBAM -> gated residual injection into P2
```

It removes the earlier building auxiliary loss, edge auxiliary loss, probability guidance, and final building logit correction. The historical implementation directory is still `A2FPN_BGADR`.

## Main Conclusion

Compared with the A2FPN-R34 baseline, `Ours` improves the overall segmentation metrics:

| Model | OA | mIoU 5cls | mIoU 6cls | Role |
| --- | ---: | ---: | ---: | --- |
| Baseline | 0.905860 | 0.762583 | 0.791211 | A2FPN-R34 baseline |
| Ours | 0.913303 | 0.772134 | 0.800535 | final proposed structure |

The mIoU6 gain is `+0.009324`, i.e. `+0.9324` percentage points.

The Building class does not exceed the original baseline in F1/IoU, so the thesis should claim overall segmentation improvement rather than a Building-specific improvement.

## Folder Map

- `reports/`: thesis-readable explanations and writing guidance.
- `tables/`: quantitative results, ablations, model summaries, and training settings.
- `figures/`: generated architecture and performance figures.
- `copied_curves/`: copied convergence curves from key experiments.
- `visualizations_best_improvement/`: top 8 Baseline-vs-Ours qualitative panels selected by per-sample mIoU gain.
- `visualizations/`: additional qualitative panels and class palette legend.
- `scripts/`: regeneration scripts.
