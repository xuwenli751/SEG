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
| best | test | True | 0.302596 | 0.893341 | 0.827311 | 0.726330 | 0.848537 | 0.757485 |
| last | test | True | 0.296873 | 0.893372 | 0.830170 | 0.730523 | 0.851746 | 0.762500 |

## Curves

![Loss](../figures/loss_curve.png)

![OA](../figures/oa_curve.png)

![F1](../figures/f1_curve.png)

![mIoU](../figures/miou_curve.png)

![Summary](../figures/summary_curve.png)

## Best Per-Class F1

| Class | F1 | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| ImSurf | 0.914106 | 0.841801 | 0.886016 | 0.944037 |
| Building | 0.556568 | 0.385586 | 0.755361 | 0.440610 |
| LowVeg | 0.937812 | 0.882905 | 0.934260 | 0.941390 |
| Tree | 0.870715 | 0.771032 | 0.900507 | 0.842831 |
| Car | 0.857354 | 0.750323 | 0.837347 | 0.878340 |
| Clutter | 0.954665 | 0.913262 | 0.958856 | 0.950511 |

## Artifacts

- Checkpoints: `../checkpoints/best.ckpt`, `../checkpoints/last.ckpt`
- Config snapshot: `../checkpoints/train_config.json`
- Model summary: `../checkpoints/model_summary.md`
- Metrics log: `../logs/metrics.csv`
- Per-class metrics: `../logs/per_class_metrics_best.csv`, `../logs/per_class_metrics_last.csv`
- Test metrics: `../logs/test_metrics.csv`
