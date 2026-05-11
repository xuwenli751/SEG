# BGADR Thesis Materials Index

This folder collects thesis-ready result tables, copied training curves, generated comparison figures, and qualitative visualization assets for the current experiment design. In thesis figures and tables, the final method is named `Ours`.

## Start Here

- `reports/project_overview.md`: standalone project summary, method name, folder map, and main conclusion.
- `reports/model_architecture_catalog.md`: network structures for Baseline, Ours, controls, ablations, and exploratory models.
- `reports/training_configuration_catalog.md`: training settings, losses, warm-start/resume logic, and ablation configs.
- `reports/results_interpretation.md`: what can and cannot be claimed from the results.
- `reports/efficiency_analysis.md`: FLOPs/FPS and parameter-cost discussion.
- `reports/experiment_lineage.md`: experiment history from baseline to final structural method.
- `reports/thesis_writing_checklist.md`: where to place each table/figure in the thesis.
- `source_snapshots/`: copied model and config files for architecture/config review.

## Recommended Thesis Usage

- Use `Ours` as the final proposed method: C2/C3 detail fusion, CBAM attention, and gated residual injection into P2.
- Use `BGADR full` only as an early full design with building/edge auxiliary losses and probability guidance.
- Use `NoAttention`, `BuildAuxOnly`, `EdgeAuxOnly`, `C2C3C4`, and `C3C4-P3` as the main ablations.
- Use `WarmStartOnly` as a training-strategy control, not as the proposed structure.
- Avoid claiming that the method specifically improves Building IoU over the original baseline; the strongest claim is overall segmentation improvement.

## Main Test Results

| Model | Checkpoint | OA | mIoU 5cls | mIoU 6cls | F1 5cls | F1 6cls | Role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | clean_test_fixed_remap | 0.905860 | 0.762583 | 0.791211 | 0.855965 | 0.874314 | A2FPN-R34 baseline |
| BGADR full | best_buildmix | 0.912825 | 0.770884 | 0.799374 | 0.860476 | 0.878737 | early full design with build/edge auxiliary terms |
| Ours | best_buildmix | 0.913303 | 0.772134 | 0.800535 | 0.861461 | 0.879621 | final proposed structure |
| NoAttention | best_buildmix | 0.912443 | 0.769544 | 0.798136 | 0.859675 | 0.878005 | attention ablation |
| BuildAuxOnly | best_buildmix | 0.913017 | 0.771085 | 0.799605 | 0.860645 | 0.878912 | building auxiliary loss ablation |
| EdgeAuxOnly | best_buildmix | 0.913233 | 0.771966 | 0.800425 | 0.861341 | 0.879537 | edge auxiliary loss ablation |
| C2C3C4 | best_buildmix | 0.913702 | 0.770400 | 0.799155 | 0.859737 | 0.878219 | feature-level selection ablation |
| C3C4-P3 | best_buildmix | 0.912735 | 0.769751 | 0.798486 | 0.859757 | 0.878168 | injection-position ablation |
| NoBuildNoEdge LR3e-6 Plus15 | last | 0.913923 | 0.771848 | 0.800640 | 0.861166 | 0.879557 | optimization continuation, supplementary |
| WarmStartOnly | last | 0.913121 | 0.771206 | 0.800105 | 0.860963 | 0.879388 | training-strategy control |

## Building Class Summary

| Model | Class | Precision | Recall | F1 | IoU |
| --- | --- | --- | --- | --- | --- |
| Baseline | Building | 0.696460 | 0.607636 | 0.649023 | 0.480410 |
| BGADR full | Building | 0.739158 | 0.567931 | 0.642329 | 0.473111 |
| Ours | Building | 0.740414 | 0.572598 | 0.645782 | 0.476867 |
| NoAttention | Building | 0.745546 | 0.563471 | 0.641846 | 0.472587 |
| BuildAuxOnly | Building | 0.746448 | 0.564889 | 0.643100 | 0.473948 |
| EdgeAuxOnly | Building | 0.741239 | 0.571698 | 0.645522 | 0.476584 |
| C2C3C4 | Building | 0.767838 | 0.542219 | 0.635600 | 0.465846 |
| C3C4-P3 | Building | 0.745926 | 0.562446 | 0.641321 | 0.472018 |
| WarmStartOnly | Building | 0.753559 | 0.566615 | 0.646851 | 0.478034 |

## Validation Ablation Summary

| Experiment | Best global epoch | Best global score | Best buildmix epoch | Best buildmix score | Note |
| --- | --- | --- | --- | --- | --- |
| BGADR full | 9 | 0.873112 | 22 | 0.835307 | C2/C3 + CBAM + building aux + edge aux + probability guidance |
| Ours | 9 | 0.873903 | 22 | 0.834153 | C2/C3 + CBAM + gated residual P2 injection; no build/edge aux or guidance |
| NoAttention | 4 | 0.874031 | 4 | 0.833588 | removes CBAM from Ours |
| BuildAuxOnly | 17 | 0.873004 | 30 | 0.834181 | adds building auxiliary loss only |
| EdgeAuxOnly | 9 | 0.873775 | 22 | 0.834518 | adds edge auxiliary loss only |
| C2C3C4 | 27 | 0.872734 | 1 | 0.833392 | adds C4 to the P2 detail branch |
| C3C4-P3 | 21 | 0.874903 | 1 | 0.834701 | moves detail fusion and residual injection to P3 |
| BGADR FrozenBranch 30ep | 22 | 0.866676 | 27 | 0.827026 | baseline backbone/FPN frozen; only BGADR branch and gates train |

## Generated Assets

- `tables/main_test_results.csv` and `.md`
- `tables/per_class_key_models.csv` and `.md`
- `tables/building_class_summary.csv` and `.md`
- `tables/validation_ablation_summary.csv` and `.md`
- `tables/flops_fps_summary.csv` and `.md`
- `tables/model_parameter_inventory.csv` and `.md`
- `tables/training_config_inventory.csv` and `.md`
- `tables/all_test_results_inventory.csv` and `.md`
- `figures/test_performance_bar_chart.png`
- `figures/baseline_ours_convergence_comparison.png`
- `figures/ours_architecture_schematic.png`
- `copied_curves/` for original run curves
- `visualizations/` and `visualizations_best_improvement/` for qualitative Baseline-vs-Ours comparisons
- `source_snapshots/` for copied model/config source files
