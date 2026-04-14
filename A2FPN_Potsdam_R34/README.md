# A2FPN Potsdam R34

This experiment provides an independent `A2FPN + ResNet-34 + RGB` training pipeline for Potsdam.

## Features

- Independent experiment root and output directories
- Reuses existing `512x512` RGB Potsdam patches from the baseline experiment
- Keeps the stabilized A2FPN attention implementation
- Supports resume training from checkpoints
- Enables paper-style TTA during validation and test (`hflip`, `vflip`, `rot90`)

## Main Commands

Train from scratch:

```bash
python /root/autodl-tmp/SEG/A2FPN_Potsdam_R34/scripts/train.py
```

Resume from the last checkpoint:

```bash
python /root/autodl-tmp/SEG/A2FPN_Potsdam_R34/scripts/train.py \
  --resume /root/autodl-tmp/SEG/A2FPN_Potsdam_R34/checkpoints/last.ckpt
```

Smoke test:

```bash
python /root/autodl-tmp/SEG/A2FPN_Potsdam_R34/scripts/smoke_train.py
```
