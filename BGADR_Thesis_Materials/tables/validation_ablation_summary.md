# Validation Ablation Summary

| Experiment | Best global epoch | Best global score | Best buildmix epoch | Best buildmix score | Note |
| --- | --- | --- | --- | --- | --- |
| BGADR full | 9 | 0.873112 | 22 | 0.835307 | C2/C3 + CBAM + building aux + edge aux + probability guidance |
| Ours | 9 | 0.873903 | 22 | 0.834153 | C2/C3 + CBAM + gated residual P2 injection; no build/edge aux or guidance |
| NoAttention | 4 | 0.874031 | 4 | 0.833588 | removes CBAM from Ours |
| BuildAuxOnly | 17 | 0.873004 | 30 | 0.834181 | adds building auxiliary loss only |
| EdgeAuxOnly | 9 | 0.873775 | 22 | 0.834518 | adds edge auxiliary loss only |
| C2C3C4 | 27 | 0.872734 | 1 | 0.833392 | adds C4 to the P2 detail branch |
| C3C4-P3 | 21 | 0.874903 | 1 | 0.834701 | moves detail fusion and residual injection to P3 |
| BGADR FrozenBranch 30ep | 22 | 0.866676 | 27 | 0.827026 | baseline backbone/FPN frozen; only BGADR branch and gates train |
