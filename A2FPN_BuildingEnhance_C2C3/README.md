# A2FPN BuildingEnhance C2C3

This experiment keeps the original A2FPN ResNet-34 path intact and adds a
lightweight building enhancement branch from `c2` and `c3`.

The enhancement branch does two things:

1. Adds a small learned residual to `p2`.
2. Predicts a binary `building_logit` that corrects the final Building channel.

No existing experiment code is modified.

## Run

Smoke test:

```bash
python /root/autodl-tmp/SEG/A2FPN_BuildingEnhance_C2C3/scripts/smoke_train.py
```

Train:

```bash
python /root/autodl-tmp/SEG/A2FPN_BuildingEnhance_C2C3/scripts/train.py
```

Evaluate:

```bash
python /root/autodl-tmp/SEG/A2FPN_BuildingEnhance_C2C3/scripts/evaluate.py \
  --checkpoint /root/autodl-tmp/SEG/A2FPN_BuildingEnhance_C2C3/checkpoints/best_buildmix.ckpt \
  --tag best_buildmix \
  --tta
```
