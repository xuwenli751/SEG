# A2FPN Potsdam Baseline Report

## Training Config

| Key | Value |
| --- | --- |
| seed | 42 |
| epochs | 100 |
| input | RGB |
| patch | 1024 x 1024 |
| stride | train=768, val=1024, test=1024 |
| optimizer | Adam |
| lr | 0.0001 |
| weight_decay | 0.0 |
| scheduler | Constant(power=0.9) |
| train_batch_size | 8 |
| val_batch_size | 8 |
| test_batch_size | 8 |
| monitor_metric | val_mean_f1_5cls |
| tta_enabled | True |

## Dataset Split

- Train tiles: `2_11, 2_12, 3_10, 3_11, 3_12, 4_10, 4_11, 4_12, 5_10, 5_11, 5_12, 6_7, 6_8, 6_9, 6_10, 6_11, 6_12, 7_7, 7_8, 7_9, 7_11, 7_12`
- Val tiles: `2_10`
- Test tiles: `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13`

## Test Metrics

| checkpoint_tag | split | use_tta | loss | oa | mean_f1_5cls | mean_iou_5cls | mean_f1_6cls | mean_iou_6cls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| best | test | True | 0.303118 | 0.894120 | 0.832372 | 0.731916 | 0.852732 | 0.762100 |
| last | test | True | 0.300649 | 0.892066 | 0.826658 | 0.724645 | 0.848734 | 0.757443 |

## Curves

![Loss](../figures/loss_curve.png)

![OA](../figures/oa_curve.png)

![F1](../figures/f1_curve.png)

![mIoU](../figures/miou_curve.png)

![Summary](../figures/summary_curve.png)

## Best Per-Class F1

| Class | F1 | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| ImSurf | 0.917088 | 0.846873 | 0.913451 | 0.920755 |
| Building | 0.576515 | 0.405003 | 0.665840 | 0.508322 |
| LowVeg | 0.936794 | 0.881103 | 0.930713 | 0.942954 |
| Tree | 0.871734 | 0.772632 | 0.862981 | 0.880667 |
| Car | 0.859730 | 0.753970 | 0.848806 | 0.870938 |
| Clutter | 0.954533 | 0.913021 | 0.957486 | 0.951598 |

## Artifacts

- Checkpoints: `../checkpoints/best.ckpt`, `../checkpoints/last.ckpt`
- Config snapshot: `../checkpoints/train_config.json`
- Model summary: `../checkpoints/model_summary.md`
- Metrics log: `../logs/metrics.csv`
- Per-class metrics: `../logs/per_class_metrics_best.csv`, `../logs/per_class_metrics_last.csv`
- Test metrics: `../logs/test_metrics.csv`
