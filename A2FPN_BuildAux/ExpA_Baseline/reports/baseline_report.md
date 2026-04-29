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
| best | test | True | 0.299726 | 0.895564 | 0.819282 | 0.718117 | 0.842704 | 0.752220 |
| last | test | True | 0.305422 | 0.892642 | 0.820226 | 0.719527 | 0.842794 | 0.752112 |

## Curves

![Loss](../figures/loss_curve.png)

![OA](../figures/oa_curve.png)

![F1](../figures/f1_curve.png)

![mIoU](../figures/miou_curve.png)

![Summary](../figures/summary_curve.png)

## Best Per-Class F1

| Class | F1 | IoU | Precision | Recall |
| --- | --- | --- | --- | --- |
| ImSurf | 0.920175 | 0.852152 | 0.897097 | 0.944472 |
| Building | 0.521253 | 0.352496 | 0.801047 | 0.386317 |
| LowVeg | 0.931185 | 0.871231 | 0.922857 | 0.939665 |
| Tree | 0.867175 | 0.765498 | 0.900307 | 0.836395 |
| Car | 0.856624 | 0.749205 | 0.834064 | 0.880438 |
| Clutter | 0.959814 | 0.922734 | 0.948947 | 0.970933 |

## Artifacts

- Checkpoints: `../checkpoints/best.ckpt`, `../checkpoints/last.ckpt`
- Config snapshot: `../checkpoints/train_config.json`
- Model summary: `../checkpoints/model_summary.md`
- Metrics log: `../logs/metrics.csv`
- Per-class metrics: `../logs/per_class_metrics_best.csv`, `../logs/per_class_metrics_last.csv`
- Test metrics: `../logs/test_metrics.csv`
