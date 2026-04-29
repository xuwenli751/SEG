# Thesis Progress Summary

Updated: 2026-04-28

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
| `runs/WarmStartOnly_LR3e6_Plus15` | Baseline-only low-lr continuation control |
| `runs/LR3e6_Plus15` | Planned BGADR structure-preserving low-lr continuation |

No checkpoint or large historical output directory is moved in this organization pass.

## 2. Task-Book Alignment

The task book requires a deep-learning visible-light semantic segmentation method, with multi-scale feature fusion and attention mechanisms, and the following technical targets:

| Metric | Required | Current Best |
|---|---:|---:|
| OA | >= 80.0 | 91.3641 |
| mIoU 5cls | >= 75.0 | 77.2396 |
| mIoU 6cls | >= 75.0 | 80.1019 |

The current best numeric result comes from `WarmStartOnly_LR3e6_Plus15`, but that run is a training-strategy control rather than the final structural innovation.

## 3. Completed Experiments

| Experiment | Status | Test OA | Test mIoU 5cls | Test mIoU 6cls | Thesis Role |
|---|---|---:|---:|---:|---|
| A2FPN-R34 baseline | completed | 0.905860 | 0.762583 | 0.791211 | Strong baseline |
| C2C3 full | completed/stopped | 0.903092 | 0.749276 | 0.778525 | Early unsuccessful structure |
| C2C3 AuxOnly | completed | 0.903041 | 0.745158 | 0.776721 | Early auxiliary-only control |
| BGADR full best_buildmix | completed | 0.912825 | 0.770884 | 0.799374 | Main structural innovation evidence |
| BGADR full last | completed | 0.913572 | 0.770492 | 0.799400 | Structure run final checkpoint |
| WarmStartOnly Plus15 last | completed | 0.913641 | 0.772396 | 0.801019 | Training-strategy control, not final innovation |

## 4. Current Technical Judgment

The thesis should not use `WarmStartOnly + Plus15` as the main final model because it does not contain the proposed BGADR structure.

Recommended thesis line:

```text
A2FPN-R34 baseline
-> C2C3 early exploration
-> A2FPN-BGADR structure proposal
-> BGADR ablations / training controls
-> BGADR structure-preserving low-lr continuation as final candidate
```

This keeps the final model tied to the user's own structure rather than to simple baseline continuation.

## 5. Next Step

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
| mIoU6 near or above 0.801019 | Can replace WarmStartOnly Plus15 as final main model |
| Building metrics improve while mIoU is similar | Use as building-detail enhancement evidence |
| Worse than BGADR full | Stop and keep BGADR full as final structural result |
