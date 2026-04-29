# A2FPN-BGADR Runs Inventory

Updated: 2026-04-28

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
    LR3e6_Plus15/           # BGADR low-lr continuation target run
    NoEdge/                 # BGADR without edge auxiliary loss
    Tversky08/              # BGADR with stronger recall-oriented Tversky setting
    WarmStartOnly/          # baseline warm-start training control
    WarmStartOnly_LR3e6_Plus15/
                              # low-lr continuation of WarmStartOnly control
```

The old top-level run paths have been removed. Use the `runs/` paths directly.

## Run Summary

| Run | Current Location | Status | Main Note |
|---|---|---|---|
| BGADR full | `/root/autodl-tmp/SEG/A2FPN_BGADR` | completed and tested | Main structure run: C2/C3 detail fusion + CBAM + building aux + edge aux |
| NoEdge | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/NoEdge` | trained, not final-tested | Edge auxiliary loss ablation |
| Tversky08 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/Tversky08` | trained, not final-tested | Stronger recall-oriented Tversky setting |
| WarmStartOnly | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly` | completed and tested | Training-strategy control, not structural innovation |
| WarmStartOnly LR3e-6 Plus15 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly_LR3e6_Plus15` | completed and tested | Best overall metrics, but baseline-only optimization control |
| BGADR LR3e-6 Plus15 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/LR3e6_Plus15` | retry scheduled | Structure-preserving continuation from BGADR `best_buildmix`; previous CPU attempt failed before producing metrics |

## Tested Results

| Run / Checkpoint | OA | mIoU 5cls | mIoU 6cls | F1 5cls | F1 6cls |
|---|---:|---:|---:|---:|---:|
| BGADR full `best_global` | 0.912119 | 0.769416 | 0.798160 | 0.859458 | 0.877893 |
| BGADR full `best_buildmix` | 0.912825 | 0.770884 | 0.799374 | 0.860476 | 0.878737 |
| BGADR full `last` | 0.913572 | 0.770492 | 0.799400 | 0.860295 | 0.878773 |
| WarmStartOnly `best_global` | 0.912508 | 0.771056 | 0.799792 | 0.861071 | 0.879378 |
| WarmStartOnly `last` | 0.913121 | 0.771206 | 0.800105 | 0.860963 | 0.879388 |
| WarmStartOnly LR3e-6 Plus15 `best_buildmix` | 0.913341 | 0.772017 | 0.800830 | 0.861693 | 0.880022 |
| WarmStartOnly LR3e-6 Plus15 `last` | 0.913641 | 0.772396 | 0.801019 | 0.861808 | 0.880050 |

## Thesis Use

- Use `BGADR full` as the main structural-innovation evidence.
- Use `NoEdge` and `Tversky08` as planned ablations after final evaluation is completed.
- Do not use `WarmStartOnly` as the main innovation model. It is a training-strategy control.
- If the final thesis needs "structure + optimization" as the main line, the next most relevant experiment is a completed and tested `BGADR LR3e-6 Plus15` continuation, because that optimizes the proposed structure rather than only the baseline.

## Next Run Protocol

The next run should use:

```text
config:     /root/autodl-tmp/SEG/A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_lr3e6_plus15_1024_overlap768.py
resume:     /root/autodl-tmp/SEG/A2FPN_BGADR/checkpoints/best_buildmix.ckpt
output:     /root/autodl-tmp/SEG/A2FPN_BGADR/runs/LR3e6_Plus15
log file:   /root/autodl-tmp/SEG/A2FPN_BGADR/runs/LR3e6_Plus15/logs/train_console_retry_cuda.log
```

This run keeps the proposed BGADR structure active:

- C2/C3 detail branch
- CBAM residual attention
- building auxiliary supervision
- edge auxiliary supervision
- gated residual injection into P2

It is therefore different from `WarmStartOnly`, which is only a baseline training-strategy control.
