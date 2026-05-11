# A2FPN-BGADR Runs Inventory

Updated: 2026-05-04

This directory collects the BGADR model code, configs, and related experiment runs.

## Directory Layout

```text
A2FPN_BGADR/
  configs/                  # BGADR and related run configs
  models/                   # BGADR model implementation
  scripts/                  # train / evaluate / smoke scripts
  checkpoints/              # main BGADR full run checkpoints
  logs/                     # main BGADR full run logs
  figures/                  # main BGADR full run curves
  reports/                  # reports and run inventory
  runs/
    BuildEdge_Full30/        # BGADR full-control run with building+edge P2 guidance
    LR3e6_Plus15/           # BGADR low-lr continuation target run
    NoBuildNoEdge_Full30/   # BGADR full-control run without build/edge aux or probability guidance
    NoAttention_NoBuildNoEdge_Full30/
                              # pending attention ablation on the clean detail branch
    BuildAuxOnly_NoGuidance_Full30/
                              # pending building-aux-only ablation
    EdgeAuxOnly_NoGuidance_Full30/
                              # pending edge-aux-only ablation
    NoBuildNoEdge_LR3e6_Plus15/
                              # pending low-lr continuation of the clean detail branch
    NoEdge/                 # BGADR without edge auxiliary loss
    Tversky08/              # BGADR with stronger recall-oriented Tversky setting
    WarmStartOnly/          # baseline warm-start training control
```

The old top-level run paths have been removed. Use the `runs/` paths directly.

## Run Summary

| Run | Current Location | Status | Main Note |
|---|---|---|---|
| BGADR full | `/root/autodl-tmp/SEG/A2FPN_BGADR` | completed and tested | Main structure run: C2/C3 detail fusion + CBAM + building aux + edge aux |
| NoEdge | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/NoEdge` | completed and tested | Edge auxiliary loss ablation |
| Tversky08 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/Tversky08` | completed and tested | Stronger recall-oriented Tversky setting |
| BuildEdge Full30 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/BuildEdge_Full30` | completed and tested | Direct BGADR full-control ablation with building + edge probability jointly guiding P2 |
| NoBuildNoEdge Full30 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/NoBuildNoEdge_Full30` | completed and tested | Direct BGADR full-control ablation with building and edge auxiliary losses removed and probability guidance disabled |
| NoAttention NoBuildNoEdge Full30 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/NoAttention_NoBuildNoEdge_Full30` | completed and tested | Tests whether CBAM helps after removing auxiliary losses and probability guidance |
| BuildAuxOnly NoGuidance Full30 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/BuildAuxOnly_NoGuidance_Full30` | completed and tested | Tests Building Tversky aux without edge aux or probability guidance |
| EdgeAuxOnly NoGuidance Full30 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/EdgeAuxOnly_NoGuidance_Full30` | completed and tested | Tests edge aux without Building aux or probability guidance |
| NoBuildNoEdge LR3e-6 Plus15 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/NoBuildNoEdge_LR3e6_Plus15` | completed and tested | Structure-preserving continuation from NoBuildNoEdge Full30 |
| WarmStartOnly | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly` | completed and tested | Training-strategy control, not structural innovation |
| BGADR LR3e-6 Plus15 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/LR3e6_Plus15` | completed and tested | Structure-preserving continuation from BGADR `best_buildmix` |

## Tested Results

| Run / Checkpoint | OA | mIoU 5cls | mIoU 6cls | F1 5cls | F1 6cls |
|---|---:|---:|---:|---:|---:|
| BGADR full `best_global` | 0.912119 | 0.769416 | 0.798160 | 0.859458 | 0.877893 |
| BGADR full `best_buildmix` | 0.912825 | 0.770884 | 0.799374 | 0.860476 | 0.878737 |
| BGADR full `last` | 0.913572 | 0.770492 | 0.799400 | 0.860295 | 0.878773 |
| NoEdge `best_global` | 0.912109 | 0.769459 | 0.798191 | 0.859507 | 0.877932 |
| NoEdge `best_buildmix` | 0.912109 | 0.769459 | 0.798191 | 0.859507 | 0.877932 |
| NoEdge `last` | 0.912477 | 0.770336 | 0.798974 | 0.860459 | 0.878753 |
| Tversky08 `best_global` | 0.912100 | 0.769393 | 0.798142 | 0.859446 | 0.877884 |
| Tversky08 `best_buildmix` | 0.912100 | 0.769393 | 0.798142 | 0.859446 | 0.877884 |
| Tversky08 `last` | 0.913893 | 0.771204 | 0.800077 | 0.860511 | 0.878997 |
| BuildEdge Full30 `best_global` | 0.912113 | 0.769427 | 0.798168 | 0.859469 | 0.877902 |
| BuildEdge Full30 `best_buildmix` | 0.912113 | 0.769427 | 0.798168 | 0.859469 | 0.877902 |
| BuildEdge Full30 `last` | 0.913095 | 0.770129 | 0.799061 | 0.859945 | 0.878462 |
| NoBuildNoEdge Full30 `best_global` | 0.912397 | 0.769929 | 0.798730 | 0.859863 | 0.878306 |
| NoBuildNoEdge Full30 `best_buildmix` | 0.913303 | 0.772134 | 0.800535 | 0.861461 | 0.879621 |
| NoBuildNoEdge Full30 `last` | 0.913902 | 0.771352 | 0.800171 | 0.860955 | 0.879351 |
| NoAttention NoBuildNoEdge Full30 `last` | 0.913232 | 0.771222 | 0.799797 | 0.860743 | 0.879035 |
| BuildAuxOnly NoGuidance Full30 `best_buildmix` | 0.913017 | 0.771085 | 0.799605 | 0.860645 | 0.878912 |
| EdgeAuxOnly NoGuidance Full30 `best_buildmix` | 0.913233 | 0.771966 | 0.800425 | 0.861341 | 0.879537 |
| NoBuildNoEdge LR3e-6 Plus15 `last` | 0.913923 | 0.771848 | 0.800640 | 0.861166 | 0.879557 |
| BGADR LR3e-6 Plus15 `best_global` | 0.912621 | 0.769423 | 0.798299 | 0.859320 | 0.877849 |
| BGADR LR3e-6 Plus15 `best_buildmix` | 0.912621 | 0.769423 | 0.798299 | 0.859320 | 0.877849 |
| BGADR LR3e-6 Plus15 `last` | 0.913407 | 0.770623 | 0.799492 | 0.860224 | 0.878705 |
| WarmStartOnly `best_global` | 0.912508 | 0.771056 | 0.799792 | 0.861071 | 0.879378 |
| WarmStartOnly `last` | 0.913121 | 0.771206 | 0.800105 | 0.860963 | 0.879388 |

## Thesis Use

- Use `BGADR full` as the main structural-innovation evidence.
- Use `NoEdge` and `Tversky08` as completed test ablations for edge auxiliary supervision and recall-oriented Building loss.
- Use `BuildEdge Full30` as a direct BGADR full-control ablation. In this run, jointly using Building and edge probabilities to guide P2 does not improve over `BGADR full`.
- Use `NoBuildNoEdge Full30` as a direct BGADR full-control ablation. In this run, removing Building/edge auxiliary losses and disabling probability guidance improves test mIoU6 over `BGADR full` at the selected `best_buildmix` checkpoint, so the auxiliary/guidance design should be presented as not consistently beneficial under this training recipe.
- Use `NoAttention NoBuildNoEdge Full30` to support keeping CBAM in the clean detail branch, because removing CBAM lowers mIoU6.
- Use `BuildAuxOnly NoGuidance Full30` to show Building auxiliary loss alone does not improve the clean structure.
- Use `EdgeAuxOnly NoGuidance Full30` to show edge auxiliary loss is the most useful auxiliary-only variant, but its best result remains slightly below `NoBuildNoEdge Full30`.
- Use `NoBuildNoEdge LR3e-6 Plus15` as a continuation result. Its `last` checkpoint improves mIoU6 slightly, but validation-selected `best_buildmix` is weaker, so it should be discussed cautiously.
- Do not use `WarmStartOnly` as the main innovation model. It is a training-strategy control.
- If the final thesis needs "structure + optimization" as the main line, the next most relevant experiment is a completed and tested `BGADR LR3e-6 Plus15` continuation, because that optimizes the proposed structure rather than only the baseline.
