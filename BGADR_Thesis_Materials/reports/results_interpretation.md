# Results Interpretation

Use `tables/main_test_results.md` as the primary quantitative table.

## Main Result

| Model | OA | mIoU 5cls | mIoU 6cls | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Baseline | 0.905860 | 0.762583 | 0.791211 | A2FPN-R34 baseline |
| Ours | 0.913303 | 0.772134 | 0.800535 | final proposed structure |

`Ours` improves mIoU6 by `+0.009324` over the baseline.

## Ablation Reading

| Variant | mIoU 6cls | Reading |
| --- | ---: | --- |
| Ours | 0.800535 | final validation-selected structural result |
| NoAttention | 0.798136 | removing CBAM weakens the clean branch |
| BuildAuxOnly | 0.799605 | building auxiliary loss alone is not better |
| EdgeAuxOnly | 0.800425 | edge auxiliary loss is close but still not better |
| C2C3C4 | 0.799155 | adding C4 into the P2 detail branch is not beneficial |
| C3C4-P3 | 0.798486 | moving residual injection to P3 is weaker |
| WarmStartOnly | 0.800105 | training control, not the proposed method |

## What Can Be Claimed

It is safe to claim:

- The final method improves overall OA, mIoU, and F1 over the A2FPN-R34 baseline.
- The effective design is C2/C3 low-level detail fusion with CBAM and P2 residual injection.
- CBAM is useful in the clean branch.
- C2/C3 is preferable to C2/C3/C4 for this low-level branch.
- P2 injection is preferable to P3 injection.
- Explicit building/edge auxiliary losses and probability guidance are exploratory components, not the final adopted design.

## What Should Not Be Claimed

Do not claim:

- `WarmStartOnly` is the proposed method.
- `BGADR full` is the final method.
- The final method consistently improves Building F1/IoU over the original baseline.
- Building auxiliary loss or edge auxiliary loss is necessary for the final result.

## Building Class Interpretation

Use `tables/building_class_summary.md` for Building-specific discussion.

| Model | Building F1 | Building IoU | Interpretation |
| --- | ---: | ---: | --- |
| Baseline | 0.649023 | 0.480410 | strongest Building F1/IoU among the main baseline-vs-final comparison |
| Ours | 0.645782 | 0.476867 | slightly below baseline on Building, but better globally |
| EdgeAuxOnly | 0.645522 | 0.476584 | close to Ours, not clearly better |
| C2C3C4 | 0.635600 | 0.465846 | adding C4 hurts Building metrics |
| C3C4-P3 | 0.641321 | 0.472018 | P3 injection is weaker |

The honest thesis conclusion is that `Ours` improves overall semantic segmentation quality, while Building-specific recall/IoU remains a limitation.
