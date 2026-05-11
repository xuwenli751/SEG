# Thesis Progress Summary

Updated: 2026-05-11

## 1. Directory Organization

The current project keeps the BGADR work under:

```text
/root/autodl-tmp/SEG/A2FPN_BGADR
```

Important subdirectories:

| Path | Role |
|---|---|
| `models/` | Proposed A2FPN-BGADR model implementation |
| `configs/` | Full BGADR, ablation, warm-start control, and continuation configs |
| `scripts/` | Training, smoke test, and evaluation scripts |
| `checkpoints/`, `logs/`, `figures/` | Main BGADR full run outputs |
| `runs/NoEdge` | Edge auxiliary loss ablation |
| `runs/Tversky08` | Stronger recall-oriented Tversky setting |
| `runs/WarmStartOnly` | Baseline-only warm-start control |
| `runs/NoBuildNoEdge_Full30` | Final clean detail-enhancement structure |
| `runs/C2C3C4_NoBuildNoEdge_Full30` | Feature-level selection ablation |
| `runs/C3C4_P3_NoBuildNoEdge_Full30` | Injection-position ablation |

No checkpoint or large historical output directory is moved in this organization pass.

## 2. Task-Book Alignment

The task book requires a deep-learning visible-light semantic segmentation method, with multi-scale feature fusion and attention mechanisms, and the following technical targets:

| Metric | Required | Current Best |
|---|---:|---:|
| OA | >= 80.0 | 91.3923 |
| mIoU 5cls | >= 75.0 | 77.2134 |
| mIoU 6cls | >= 75.0 | 80.0640 |

The current best structural result by mIoU6 is `NoBuildNoEdge LR3e-6 Plus15` last. The best validation-selected structural result remains `NoBuildNoEdge Full30` best_buildmix.

## 3. Completed Experiments

| Experiment | Status | Test OA | Test mIoU 5cls | Test mIoU 6cls | Thesis Role |
|---|---|---:|---:|---:|---|
| A2FPN-R34 baseline | completed | 0.905860 | 0.762583 | 0.791211 | Strong baseline |
| C2C3 full | completed/stopped | 0.903092 | 0.749276 | 0.778525 | Early unsuccessful structure |
| C2C3 AuxOnly | completed | 0.903041 | 0.745158 | 0.776721 | Early auxiliary-only control |
| BGADR full best_buildmix | completed | 0.912825 | 0.770884 | 0.799374 | Main structural innovation evidence |
| BGADR full last | completed | 0.913572 | 0.770492 | 0.799400 | Structure run final checkpoint |
| NoBuildNoEdge Full30 best_buildmix | completed | 0.913303 | 0.772134 | 0.800535 | Clean structure, best validation-selected structural result |
| EdgeAuxOnly NoGuidance best_buildmix | completed | 0.913233 | 0.771966 | 0.800425 | Best auxiliary-only result |
| NoAttention NoBuildNoEdge best_buildmix | completed | 0.912443 | 0.769544 | 0.798136 | Attention ablation |
| C2C3C4 NoBuildNoEdge best_buildmix | completed | 0.913702 | 0.770400 | 0.799155 | Feature-level selection ablation |
| C3C4-P3 NoBuildNoEdge best_buildmix | completed | 0.912735 | 0.769751 | 0.798486 | Injection-position ablation |
| NoBuildNoEdge LR3e-6 Plus15 last | completed | 0.913923 | 0.771848 | 0.800640 | Best structural mIoU6, but selected by last checkpoint |
| WarmStartOnly last | completed | 0.913121 | 0.771206 | 0.800105 | Training-strategy control, not final innovation |

## 4. Thesis Ablation Table

Use this table in the main thesis text. It uses validation-selected checkpoints except the baseline and the training-strategy control.

| Method / Variant | Detail Inputs | Attention | Auxiliary Loss / Guidance | Injection | OA | mIoU 6cls | Building F1 | Building IoU | Conclusion |
|---|---|---|---|---|---:|---:|---:|---:|---|
| A2FPN-R34 baseline | none | none | none | none | 0.905860 | 0.791211 | 0.649023 | 0.480410 | baseline |
| BGADR full | C2+C3 | CBAM | build + edge + probability guidance | P2 | 0.912825 | 0.799374 | 0.642329 | 0.473111 | explicit auxiliary/guidance is not optimal |
| NoBuildNoEdge Full30 | C2+C3 | CBAM | none | P2 | 0.913303 | 0.800535 | 0.645782 | 0.476867 | final proposed structure |
| NoAttention NoBuildNoEdge | C2+C3 | none | none | P2 | 0.912443 | 0.798136 | 0.641846 | 0.472587 | CBAM is useful |
| BuildAuxOnly NoGuidance | C2+C3 | CBAM | build only | P2 | 0.913017 | 0.799605 | 0.643100 | 0.473948 | building auxiliary loss does not help |
| EdgeAuxOnly NoGuidance | C2+C3 | CBAM | edge only | P2 | 0.913233 | 0.800425 | 0.645522 | 0.476584 | edge auxiliary loss is close but not better |
| C2C3C4 NoBuildNoEdge | C2+C3+C4 | CBAM | none | P2 | 0.913702 | 0.799155 | 0.635600 | 0.465846 | adding C4 is not beneficial |
| C3C4-P3 NoBuildNoEdge | C3+C4 | CBAM | none | P3 | 0.912735 | 0.798486 | 0.641321 | 0.472018 | P2 injection is preferable |
| WarmStartOnly | none | none | none | none | 0.913121 | 0.800105 | 0.646851 | 0.478034 | training control, not proposed model |

## 5. Current Technical Judgment

The thesis should not use `WarmStartOnly` as the main final model because it does not contain the proposed BGADR structure.

Recommended thesis line:

```text
A2FPN-R34 baseline
-> C2C3 early exploration
-> C2/C3 detail-enhancement structure with CBAM
-> attention, auxiliary loss, feature-level, and injection-position ablations
-> NoBuildNoEdge Full30 as the final validation-selected structural model
```

This keeps the final model tied to the user's own structure rather than to simple baseline continuation.

## 6. Next Step

Run BGADR LR3e-6 Plus15 from the completed BGADR `best_buildmix.ckpt`:

```text
resume checkpoint: /root/autodl-tmp/SEG/A2FPN_BGADR/checkpoints/best_buildmix.ckpt
config:            /root/autodl-tmp/SEG/A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_lr3e6_plus15_1024_overlap768.py
output dir:        /root/autodl-tmp/SEG/A2FPN_BGADR/runs/LR3e6_Plus15
```

Acceptance rules:

| Result | Decision |
|---|---|
| mIoU6 >= 0.799400 | Structure-preserving continuation is useful |
| mIoU6 near or above 0.800105 | Can exceed the visible WarmStartOnly training control |
| Building metrics improve while mIoU is similar | Use as building-detail enhancement evidence |
| Worse than BGADR full | Stop and keep BGADR full as final structural result |
