# BGADR Thesis Materials

This folder contains thesis-ready materials for the current experiment design. In tables and visualization figures, the final method is named `Ours`.

`Ours` means:

```text
C2 + C3 detail fusion -> CBAM -> gated residual injection into P2
```

The final method does not use building auxiliary loss, edge auxiliary loss, probability guidance, or final building logit correction.

## Main Entry Points

- `reports/materials_index.md`: generated index of key tables and figures.
- `reports/project_overview.md`: current method summary and main conclusion.
- `reports/model_architecture_catalog.md`: Baseline, Ours, and ablation structures.
- `reports/training_configuration_catalog.md`: current training and ablation settings.
- `reports/results_interpretation.md`: what can and cannot be claimed.
- `reports/experiment_lineage.md`: experiment history from early designs to Ours.
- `reports/thesis_writing_checklist.md`: recommended thesis placement.
- `tables/main_test_results.md`: primary quantitative table.
- `tables/validation_ablation_summary.md`: main ablation table.
- `tables/flops_fps_summary.md`: parameter, FLOPs, latency, and FPS comparison.
- `reports/efficiency_analysis.md`: efficiency interpretation.
- `visualizations_best_improvement/`: top 8 Baseline-vs-Ours improvement panels.
- `visualizations/`: qualitative Baseline-vs-Ours panels and class legend.

## Figures

- `figures/ours_architecture_schematic.png`: current Ours structure schematic.
- `figures/test_performance_bar_chart.png`: test OA/mIoU comparison.
- `figures/baseline_ours_convergence_comparison.png`: convergence comparison.
- `visualizations_best_improvement/rank*_baseline_vs_ours.png`: selected top 8 qualitative results.
- `visualizations/class_palette_legend.png`: label color legend used consistently by all qualitative figures.

## Regeneration

```bash
python /root/autodl-tmp/SEG/BGADR_Thesis_Materials/scripts/generate_tables_and_figures.py
CUDA_VISIBLE_DEVICES=0 python /root/autodl-tmp/SEG/BGADR_Thesis_Materials/scripts/generate_best_improvement_visuals.py --top-k 8
CUDA_VISIBLE_DEVICES=0 python /root/autodl-tmp/SEG/BGADR_Thesis_Materials/scripts/generate_prediction_visuals.py
```
