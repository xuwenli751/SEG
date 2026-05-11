# FLOPs and FPS Summary

| Model | Params (M) | MACs (G) | FLOPs (G, 2xMACs) | Latency (ms/img) | FPS | Input | Device | Setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 22.268 | 91.390 | 182.779 | 6.93 | 144.37 | (1, 3, 1024, 1024) | NVIDIA GeForce RTX 4090 | batch=1, fp32, no TTA |
| Ours | 22.483 | 103.954 | 207.908 | 9.39 | 106.46 | (1, 3, 1024, 1024) | NVIDIA GeForce RTX 4090 | batch=1, fp32, no TTA |

Notes:

- FLOPs are estimated as `2 x MACs` for Conv2d/Linear layers.
- FPS is measured with batch size 1, single-scale forward, no TTA, fp32.
- Device: `NVIDIA GeForce RTX 4090`.
