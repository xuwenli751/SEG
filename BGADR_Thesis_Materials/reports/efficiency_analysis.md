# Efficiency Analysis

FLOPs measure theoretical computation per forward pass. FPS measures actual inference throughput on the current GPU.

| Model | Params (M) | MACs (G) | FLOPs (G, 2xMACs) | Latency (ms/img) | FPS | Input | Device | Setting |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 22.268 | 91.390 | 182.779 | 6.93 | 144.37 | (1, 3, 1024, 1024) | NVIDIA GeForce RTX 4090 | batch=1, fp32, no TTA |
| Ours | 22.483 | 103.954 | 207.908 | 9.39 | 106.46 | (1, 3, 1024, 1024) | NVIDIA GeForce RTX 4090 | batch=1, fp32, no TTA |

Use this table to discuss the computational cost of the added C2/C3 detail branch and CBAM module. `Ours` has a small parameter increase over `Baseline`; the actual FPS difference should be reported together with the hardware and no-TTA setting above.

Compared with Baseline, `Ours` increases parameters by `0.215M`, MACs by `12.564G`, and FLOPs by `25.129G`. The measured throughput changes from `144.37 FPS` to `106.46 FPS`.

The reported parameter count follows the current implementation file. The final C2/C3 setting does not use C4 in the forward pass; therefore the unused C4-compatible projection has no effect on the reported MACs/FLOPs/FPS.
