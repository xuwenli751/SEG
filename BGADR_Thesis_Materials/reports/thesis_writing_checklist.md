# Thesis Writing Checklist

## Method Chapter

Use:

- `figures/ours_architecture_schematic.png`

Describe:

- Baseline: A2FPN-R34 multi-scale segmentation network.
- Ours: C2/C3 detail fusion, CBAM attention, and gated residual injection into P2.
- Building/edge auxiliary losses are not active in the final method.
- WarmStartOnly is a training-strategy control, not the proposed method.

## Experiment Setup Chapter

Use:

- `reports/materials_index.md`
- `tables/main_test_results.md`
- `tables/validation_ablation_summary.md`

Describe:

- Dataset: Potsdam RGB patches, 1024 crop setting.
- Evaluation: OA, F1, IoU, mIoU with TTA in final test rows.
- Checkpoints: best_global, best_buildmix, and last.

## Quantitative Results Chapter

Use:

- `tables/main_test_results.md`
- `tables/per_class_key_models.md`
- `tables/building_class_summary.md`
- `tables/flops_fps_summary.md`
- `reports/efficiency_analysis.md`
- `figures/test_performance_bar_chart.png`

Recommended conclusion:

```text
Compared with the A2FPN-R34 baseline, Ours improves the overall segmentation metrics. The result indicates that low-level C2/C3 detail fusion with CBAM and gated P2 residual injection is effective for the overall semantic segmentation task. However, the Building class F1/IoU does not exceed the baseline, so Building-specific improvement remains a limitation.
```

Efficiency conclusion:

```text
Ours introduces a modest parameter increase and higher computation due to the C2/C3 detail branch and CBAM module. On an RTX 4090 with 1024x1024 input, batch size 1, fp32, and no TTA, Ours reaches 106.46 FPS, which remains practical for offline remote-sensing semantic segmentation.
```

## Ablation Chapter

Use:

- `tables/validation_ablation_summary.md`
- `figures/baseline_ours_convergence_comparison.png`

Recommended conclusion:

```text
Removing CBAM lowers performance, adding C4 into the P2 detail branch does not help, and moving the residual injection to P3 is weaker. Building-only and edge-only auxiliary supervision are close but do not outperform the clean final design. Therefore the final method adopts C2/C3 detail fusion, CBAM attention, and P2 residual injection without explicit building/edge auxiliary guidance.
```

## Qualitative Analysis Chapter

Use:

- `visualizations_best_improvement/rank*_baseline_vs_ours.png`
- `visualizations/*_comparison.png`
- `visualizations/class_palette_legend.png`

Describe:

- Areas where Ours corrects Baseline errors.
- Cases where global segmentation improves even when Building-specific metrics remain limited.
- The class palette is fixed across all qualitative figures.

## Cautions

- Do not call `BGADR full` the final method.
- Do not call `WarmStartOnly` the proposed method.
- Do not claim Building IoU improvement over the original baseline.
- In figure captions, name the proposed method as `Ours`.
