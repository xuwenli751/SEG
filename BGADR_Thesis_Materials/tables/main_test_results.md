# Main Test Results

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
