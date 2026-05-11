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
| monitor_metric | buildmix_score |
| tta_enabled | True |

## Dataset Split

- Train tiles: `2_11, 2_12, 3_10, 3_11, 3_12, 4_10, 4_11, 4_12, 5_10, 5_11, 5_12, 6_7, 6_8, 6_9, 6_10, 6_11, 6_12, 7_7, 7_8, 7_9, 7_11, 7_12`
- Val tiles: `2_10`
- Test tiles: `2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13`

## Test Metrics

| checkpoint_tag | split | use_tta | loss | oa | mean_f1_5cls | mean_iou_5cls | mean_f1_6cls | mean_iou_6cls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| best_global | test | True | 0.282671 | 0.908045 | 0.851565 | 0.758355 | 0.871013 | 0.788373 |
| best_buildmix | test | True | 0.282671 | 0.908045 | 0.851565 | 0.758355 | 0.871013 | 0.788373 |
| last | test | True | 0.300893 | 0.911605 | 0.856600 | 0.765904 | 0.875286 | 0.794808 |

## Curves

![Loss](../figures/loss_curve.png)

![OA](../figures/oa_curve.png)

![F1](../figures/f1_curve.png)

![mIoU](../figures/miou_curve.png)

![Summary](../figures/summary_curve.png)

## Best Per-Class F1

| Class | F1 | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| ImSurf | 0.926541 | 0.863137 | 0.924523 | 0.928569 |
| Building | 0.592604 | 0.421064 | 0.694755 | 0.516641 |
| LowVeg | 0.945538 | 0.896701 | 0.932577 | 0.958863 |
| Tree | 0.876106 | 0.779527 | 0.885391 | 0.867013 |
| Car | 0.867212 | 0.765555 | 0.852944 | 0.881964 |
| Clutter | 0.962706 | 0.928094 | 0.952093 | 0.973559 |

## Artifacts

- Checkpoints: `../checkpoints/best.ckpt`, `../checkpoints/last.ckpt`
- Config snapshot: `../checkpoints/train_config.json`
- Model summary: `../checkpoints/model_summary.md`
- Metrics log: `../logs/metrics.csv`
- Per-class metrics: `../logs/per_class_metrics_best.csv`, `../logs/per_class_metrics_last.csv`
- Test metrics: `../logs/test_metrics.csv`
