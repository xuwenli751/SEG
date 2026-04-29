# A2FPN + AFEM@c3

This experiment keeps the original A2FPN FPN path intact, uses a `ResNet-34`
backbone, and inserts `AFEM` only after encoder feature `c3`:

`c1 -> c2 -> c3 -> AFEM -> original A2FPN encoder/FPN/segmentation head`

Default evaluation behavior:
- backbone: `ResNet-34`
- test-time augmentation: enabled by default via config `use_tta = True`
