# A2FPN-BGADR

This experiment adds a Building-Guided Attention Detail Refinement branch to the
A2FPN ResNet-34 Potsdam 1024-overlap768 baseline.

The BGADR branch fuses `c2` and `c3`, refines the detail feature with CBAM,
predicts building and edge auxiliary logits, and injects the refined detail into
`p2` through zero-initialized residual gates.

The config first tries to warm-start from the pure 1024-overlap A2FPN-R34
checkpoint path. If that checkpoint is not present in the local workspace, it
falls back to the available A2FPN-R34 continuation checkpoint.

## Organized Runs

BGADR-related run outputs are collected under:

```text
/root/autodl-tmp/SEG/A2FPN_BGADR/runs
```

Run configs now point directly to these `runs/` directories.

Run inventory:

```text
/root/autodl-tmp/SEG/A2FPN_BGADR/reports/bgadr_runs_inventory.md
```

## Smoke Test

```bash
python /root/autodl-tmp/SEG/A2FPN_BGADR/scripts/smoke_train.py
```

## Train

```bash
python /root/autodl-tmp/SEG/A2FPN_BGADR/scripts/train.py
```

## Evaluate

```bash
python /root/autodl-tmp/SEG/A2FPN_BGADR/scripts/evaluate.py \
  --checkpoint /root/autodl-tmp/SEG/A2FPN_BGADR/checkpoints/best_buildmix.ckpt \
  --tag best_buildmix \
  --tta
```
