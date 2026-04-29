# A2FPN + AFEM@c2+c3

This experiment keeps the original A2FPN deep branch intact, uses a `ResNet-34`
backbone, and fuses same-image `c2` and `c3` shallow features before sending
the fused 64-channel representation into `AFEM`.

Fusion path:
- `c2` stays at its native resolution
- `c3` is upsampled to `c2`
- `c2` and `c3` are projected to `64` channels
- `concat -> 1x1 fuse -> AFEM(64)`
- the fused output replaces `c2` only for the A2FPN shallow skip path

Default evaluation behavior:
- backbone: `ResNet-34`
- test-time augmentation: enabled by default via config `use_tta = True`
