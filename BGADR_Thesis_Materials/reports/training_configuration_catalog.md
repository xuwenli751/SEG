# Training Configuration Catalog

The full discovered configuration inventory is in `tables/training_config_inventory.md`.

## Common Setup

- Input size: `1024 x 1024`.
- Dataset: Potsdam RGB patches with overlap setting.
- Classes: 6.
- Final test evaluation: TTA where `test_metrics.csv` records `use_tta=True`.
- Monitor: `buildmix_score` for the BGADR-family runs.
- Warm start: strong A2FPN-R34 checkpoint.

## Ours

- Directory: `SEG/A2FPN_BGADR/runs/NoBuildNoEdge_Full30`.
- Model source: `SEG/A2FPN_BGADR/models/a2fpn_bgadr.py`.
- Epochs: 30.
- Baseline/main-path LR: `1e-5`.
- New branch LR: `1e-4`.
- Effective structure: C2/C3 detail fusion + CBAM + gated residual P2 injection.
- Building auxiliary loss: off.
- Edge auxiliary loss: off.
- Probability guidance: off.
- Building logit correction: off.

## Main Ablation Settings

| Variant | Directory | Main Difference |
| --- | --- | --- |
| BGADR full | `SEG/A2FPN_BGADR` | building aux + edge aux + probability guidance |
| NoAttention | `SEG/A2FPN_BGADR/runs/NoAttention_NoBuildNoEdge_Full30` | removes CBAM |
| BuildAuxOnly | `SEG/A2FPN_BGADR/runs/BuildAuxOnly_NoGuidance_Full30` | building auxiliary loss only |
| EdgeAuxOnly | `SEG/A2FPN_BGADR/runs/EdgeAuxOnly_NoGuidance_Full30` | edge auxiliary loss only |
| C2C3C4 | `SEG/A2FPN_BGADR/runs/C2C3C4_NoBuildNoEdge_Full30` | C2/C3/C4 detail inputs, P2 injection |
| C3C4-P3 | `SEG/A2FPN_BGADR/runs/C3C4_P3_NoBuildNoEdge_Full30` | C3/C4 detail inputs, P3 injection |
| WarmStartOnly | `SEG/A2FPN_BGADR/runs/WarmStartOnly` | baseline architecture only |

## Optional Continuation

`NoBuildNoEdge LR3e-6 Plus15` is a supplementary optimization continuation. It should not replace `Ours` as the validation-selected structural result because its best validation-selected checkpoint is weaker, even though the last checkpoint has slightly higher mIoU6.

## Writing Rule

Describe the final method as a clean detail-enhancement structure. Do not describe the final method as using building/edge auxiliary supervision.
