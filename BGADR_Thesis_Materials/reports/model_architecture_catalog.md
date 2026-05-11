# Model Architecture Catalog

## Baseline

The baseline is A2FPN with a ResNet-34 encoder:

```text
Input RGB
  -> ResNet-34 encoder
  -> C2, C3, C4, C5
  -> FPN top-down path
  -> segmentation aggregation
  -> 6-class logits
```

Main source: `SEG/A2FPN_Potsdam_R34/models/A2FPN_R34.py`.

## Ours

Implementation source: `SEG/A2FPN_BGADR/models/a2fpn_bgadr.py`.

The final thesis-facing design is:

```text
C2 -> 1x1 ConvBNReLU -> 64 channels
C3 -> 1x1 ConvBNReLU -> 64 channels -> upsample to C2 size
concat(C2, C3)
  -> 3x3 ConvBNReLU
  -> 3x3 ConvBN
  -> detail feature
  -> CBAM
  -> residual detail refinement
  -> gated residual injection into P2
```

Effective final setting:

```text
use_build_aux = False
use_edge_aux = False
use_building_detail_guidance = False
use_edge_detail_guidance = False
use_building_logit_correction = False
detail_inputs = C2 + C3
detail_injection_target = P2
```

## Main Ablations

| Variant | Difference from Ours | Purpose |
| --- | --- | --- |
| BGADR full | adds building aux, edge aux, and probability guidance | tests the early full design |
| NoAttention | removes CBAM | verifies attention contribution |
| BuildAuxOnly | adds only building auxiliary loss | tests building auxiliary supervision |
| EdgeAuxOnly | adds only edge auxiliary loss | tests edge auxiliary supervision |
| C2C3C4 | adds C4 into the P2 detail branch | tests feature-level selection |
| C3C4-P3 | fuses C3/C4 and injects into P3 | tests injection position |
| WarmStartOnly | no added structure | training-strategy control |

## CBAM Role

CBAM is retained because removing it lowers the validation-selected test mIoU6 from `0.800535` to `0.798136`.

## Design Boundary

The final design should be described as low-level detail enhancement for overall semantic segmentation. Avoid describing it as a final building-supervised or edge-supervised model, because those auxiliary terms are not active in `Ours`.
