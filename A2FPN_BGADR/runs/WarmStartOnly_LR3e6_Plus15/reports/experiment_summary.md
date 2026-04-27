# WarmStartOnly LR3e-6 Plus15 Experiment Summary

## Task-Book Compliance

The task book requires a visible-light semantic segmentation method based on deep learning, with multi-scale feature fusion and attention mechanisms as the design direction, plus network-structure and parameter optimization. The technical targets are:

- mIoU >= 75.0
- OA >= 80.0

This experiment is compliant as a parameter-optimization continuation of the A2FPN/BGADR study, but it should not be described as the only structural contribution. In the thesis narrative, BGADR remains the structural exploration, while this low-learning-rate continuation is the final stable optimization strategy.

## Experiment Setup

- Start checkpoint: `SEG/A2FPN_BGADR/runs/WarmStartOnly/checkpoints/last.ckpt`
- Epoch range: 31-45
- Learning rate: `3e-6`
- TTA: enabled for final test
- Resume LR override: enabled for both optimizer and scheduler

## Validation Best Points

| Checkpoint | Epoch | Monitor | Score |
|---|---:|---|---:|
| best_global | 39 | val_mean_f1_5cls | 0.869642 |
| best_buildmix | 38 | buildmix_score | 0.828958 |
| last | 45 | buildmix_score | 0.825084 |

## Test Summary

| Checkpoint | OA | mIoU 5cls | mIoU 6cls | F1 5cls | F1 6cls |
|---|---:|---:|---:|---:|---:|
| best_global | 0.913033 | 0.771203 | 0.800058 | 0.860843 | 0.879264 |
| best_buildmix | 0.913341 | 0.772017 | 0.800830 | 0.861693 | 0.880022 |
| last | 0.913641 | 0.772396 | 0.801019 | 0.861808 | 0.880050 |

## Building Class Test Metrics

| Checkpoint | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| best_global | 0.745385 | 0.569225 | 0.645502 | 0.476562 |
| best_buildmix | 0.756290 | 0.570938 | 0.650672 | 0.482219 |
| last | 0.760656 | 0.565339 | 0.648612 | 0.479960 |

## Conclusion

Compared with the original A2FPN-R34 100-epoch baseline, the plus15 continuation improves global metrics clearly:

- OA: 0.905860 -> 0.913641
- mIoU 5cls: 0.762583 -> 0.772396
- mIoU 6cls: 0.791211 -> 0.801019

The best Building result is from `best_buildmix`:

- Building F1: 0.649023 -> 0.650672
- Building IoU: 0.480410 -> 0.482219

Recommended final checkpoint for overall performance: `last.ckpt`.

Recommended checkpoint if emphasizing Building metrics: `best_buildmix.ckpt`.
