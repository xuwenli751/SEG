# BGADR Ablation Comparison

Updated: 2026-05-11

## Test Metrics

| Experiment / Checkpoint | OA | mIoU 5cls | mIoU 6cls | F1 5cls | F1 6cls | Status |
|---|---:|---:|---:|---:|---:|---|
| A2FPN-R34 baseline | 0.905860 | 0.762583 | 0.791211 | 0.855965 | 0.874314 | completed |
| C2C3 Full best_global | 0.903092 | 0.749276 | 0.778525 | 0.844627 | 0.864008 | completed |
| C2C3 AuxOnly best_buildmix | 0.903041 | 0.745158 | 0.776721 | 0.842679 | 0.863260 | completed |
| BGADR full best_buildmix | 0.912825 | 0.770884 | 0.799374 | 0.860476 | 0.878737 | completed |
| BGADR full last | 0.913572 | 0.770492 | 0.799400 | 0.860295 | 0.878773 | completed |
| NoEdge last | 0.912477 | 0.770336 | 0.798974 | 0.860459 | 0.878753 | completed |
| Tversky08 last | 0.913893 | 0.771204 | 0.800077 | 0.860511 | 0.878997 | completed |
| BuildEdge Full30 last | 0.913095 | 0.770129 | 0.799061 | 0.859945 | 0.878462 | completed |
| NoBuildNoEdge Full30 best_buildmix | 0.913303 | 0.772134 | 0.800535 | 0.861461 | 0.879621 | completed |
| NoBuildNoEdge Full30 last | 0.913902 | 0.771352 | 0.800171 | 0.860955 | 0.879351 | completed |
| C2C3C4 NoBuildNoEdge Full30 best_global | 0.913262 | 0.770779 | 0.799542 | 0.860283 | 0.878711 | completed |
| C2C3C4 NoBuildNoEdge Full30 best_buildmix | 0.913702 | 0.770400 | 0.799155 | 0.859737 | 0.878219 | completed |
| C2C3C4 NoBuildNoEdge Full30 last | 0.912883 | 0.770791 | 0.799547 | 0.860597 | 0.878970 | completed |
| C3C4-P3 NoBuildNoEdge Full30 best_global | 0.912642 | 0.767782 | 0.797250 | 0.858384 | 0.877237 | completed |
| C3C4-P3 NoBuildNoEdge Full30 best_buildmix | 0.912735 | 0.769751 | 0.798486 | 0.859757 | 0.878168 | completed |
| C3C4-P3 NoBuildNoEdge Full30 last | 0.913623 | 0.770112 | 0.798954 | 0.859802 | 0.878294 | completed |
| BGADR LR3e-6 Plus15 last | 0.913407 | 0.770623 | 0.799492 | 0.860224 | 0.878705 | completed |
| WarmStartOnly best_global | 0.912508 | 0.771056 | 0.799792 | 0.861071 | 0.879378 | completed |
| WarmStartOnly last | 0.913121 | 0.771206 | 0.800105 | 0.860963 | 0.879388 | completed |
| NoAttention NoBuildNoEdge Full30 best_buildmix | 0.912443 | 0.769544 | 0.798136 | 0.859675 | 0.878005 | completed |
| NoAttention NoBuildNoEdge Full30 last | 0.913232 | 0.771222 | 0.799797 | 0.860743 | 0.879035 | completed |
| BuildAuxOnly NoGuidance Full30 best_buildmix | 0.913017 | 0.771085 | 0.799605 | 0.860645 | 0.878912 | completed |
| EdgeAuxOnly NoGuidance Full30 best_buildmix | 0.913233 | 0.771966 | 0.800425 | 0.861341 | 0.879537 | completed |
| EdgeAuxOnly NoGuidance Full30 last | 0.913803 | 0.771094 | 0.799959 | 0.860804 | 0.879227 | completed |
| NoBuildNoEdge LR3e-6 Plus15 best_buildmix | 0.913041 | 0.770417 | 0.799254 | 0.860088 | 0.878556 | completed |
| NoBuildNoEdge LR3e-6 Plus15 last | 0.913923 | 0.771848 | 0.800640 | 0.861166 | 0.879557 | completed |

## Building Metrics

| Experiment / Checkpoint | Precision | Recall | F1 | IoU | Status |
|---|---:|---:|---:|---:|---|
| A2FPN-R34 baseline | 0.730157 | 0.585762 | 0.649023 | 0.480410 | completed |
| BGADR full best_buildmix | 0.739158 | 0.567931 | 0.642329 | 0.473111 | completed |
| NoEdge last | 0.743436 | 0.572409 | 0.646808 | 0.477987 | completed |
| Tversky08 last | 0.761363 | 0.551955 | 0.639964 | 0.470549 | completed |
| BuildEdge Full30 last | 0.758184 | 0.555461 | 0.641181 | 0.471866 | completed |
| NoBuildNoEdge Full30 best_buildmix | 0.740414 | 0.572598 | 0.645782 | 0.476867 | completed |
| NoBuildNoEdge Full30 last | 0.758629 | 0.560157 | 0.644458 | 0.475425 | completed |
| C2C3C4 NoBuildNoEdge Full30 best_global | 0.754828 | 0.556613 | 0.640741 | 0.471390 | completed |
| C2C3C4 NoBuildNoEdge Full30 best_buildmix | 0.767838 | 0.542219 | 0.635600 | 0.465846 | completed |
| C2C3C4 NoBuildNoEdge Full30 last | 0.736598 | 0.573932 | 0.645170 | 0.476200 | completed |
| C3C4-P3 NoBuildNoEdge Full30 best_global | 0.771417 | 0.544541 | 0.638422 | 0.468884 | completed |
| C3C4-P3 NoBuildNoEdge Full30 best_buildmix | 0.745926 | 0.562446 | 0.641321 | 0.472018 | completed |
| C3C4-P3 NoBuildNoEdge Full30 last | 0.746550 | 0.557446 | 0.638286 | 0.468737 | completed |
| BGADR LR3e-6 Plus15 last | 0.753123 | 0.557581 | 0.640766 | 0.471417 | completed |
| WarmStartOnly best_global | 0.735207 | 0.582160 | 0.649794 | 0.481255 | completed |
| WarmStartOnly last | 0.753559 | 0.566615 | 0.646851 | 0.478034 | completed |
| NoAttention NoBuildNoEdge Full30 best_buildmix | 0.745546 | 0.563471 | 0.641846 | 0.472587 | completed |
| NoAttention NoBuildNoEdge Full30 last | 0.746017 | 0.565530 | 0.643355 | 0.474225 | completed |
| BuildAuxOnly NoGuidance Full30 best_buildmix | 0.746448 | 0.564889 | 0.643100 | 0.473948 | completed |
| EdgeAuxOnly NoGuidance Full30 best_buildmix | 0.741239 | 0.571698 | 0.645522 | 0.476584 | completed |
| EdgeAuxOnly NoGuidance Full30 last | 0.758656 | 0.560058 | 0.644403 | 0.475364 | completed |
| NoBuildNoEdge LR3e-6 Plus15 best_buildmix | 0.745770 | 0.561840 | 0.640869 | 0.471529 | completed |
| NoBuildNoEdge LR3e-6 Plus15 last | 0.757462 | 0.559776 | 0.643785 | 0.474692 | completed |

## Thesis Ablation Table

The thesis-facing table should use validation-selected checkpoints where possible. `last` rows can be kept as supplementary optimization records.

| Method / Variant | Detail Inputs | Attention | Auxiliary Loss / Guidance | Injection | OA | mIoU 6cls | Building F1 | Building IoU | Ablation Role |
|---|---|---|---|---|---:|---:|---:|---:|---|
| A2FPN-R34 baseline | none | none | none | none | 0.905860 | 0.791211 | 0.649023 | 0.480410 | baseline |
| BGADR full | C2+C3 | CBAM | build + edge + probability guidance | P2 | 0.912825 | 0.799374 | 0.642329 | 0.473111 | full early design |
| NoBuildNoEdge Full30 | C2+C3 | CBAM | none | P2 | 0.913303 | 0.800535 | 0.645782 | 0.476867 | final proposed structure |
| NoAttention NoBuildNoEdge | C2+C3 | none | none | P2 | 0.912443 | 0.798136 | 0.641846 | 0.472587 | verifies CBAM |
| BuildAuxOnly NoGuidance | C2+C3 | CBAM | build only | P2 | 0.913017 | 0.799605 | 0.643100 | 0.473948 | verifies building auxiliary loss |
| EdgeAuxOnly NoGuidance | C2+C3 | CBAM | edge only | P2 | 0.913233 | 0.800425 | 0.645522 | 0.476584 | verifies edge auxiliary loss |
| C2C3C4 NoBuildNoEdge | C2+C3+C4 | CBAM | none | P2 | 0.913702 | 0.799155 | 0.635600 | 0.465846 | verifies feature-level selection |
| C3C4-P3 NoBuildNoEdge | C3+C4 | CBAM | none | P3 | 0.912735 | 0.798486 | 0.641321 | 0.472018 | verifies injection position |
| WarmStartOnly | none | none | none | none | 0.913121 | 0.800105 | 0.646851 | 0.478034 | training-strategy control |

## Current Reading

1. `NoBuildNoEdge Full30` remains the cleanest and strongest validation-selected BGADR structural variant: best_buildmix mIoU6 is 0.800535.
2. Removing CBAM hurts the clean branch. `NoAttention NoBuildNoEdge` reaches 0.799797 at last and only 0.798136 at best_buildmix, below `NoBuildNoEdge Full30`.
3. Building auxiliary supervision alone does not help. `BuildAuxOnly NoGuidance` reaches 0.799605 mIoU6 and Building IoU 0.473948, both below the clean `NoBuildNoEdge Full30` best_buildmix.
4. Edge auxiliary supervision alone is the most useful auxiliary ablation. `EdgeAuxOnly NoGuidance` best_buildmix reaches 0.800425 mIoU6 and Building IoU 0.476584, close to `NoBuildNoEdge Full30`.
5. Adding C4 into the P2 detail branch does not improve the clean model. `C2C3C4 NoBuildNoEdge` reaches only 0.799155 mIoU6 at best_buildmix, below `NoBuildNoEdge Full30`.
6. Moving the detail enhancement to P3 is weaker. `C3C4-P3 NoBuildNoEdge` reaches 0.798486 mIoU6 at best_buildmix, supporting the C2/C3 -> P2 design.
7. `NoBuildNoEdge LR3e-6 Plus15` improves the last checkpoint to 0.800640 mIoU6, but the validation-selected best_buildmix checkpoint is only 0.799254. Use it cautiously: it is a useful continuation result, but checkpoint selection is unstable.
8. `WarmStartOnly` remains a training-strategy control. It should be reported as a control, not as the proposed method.
