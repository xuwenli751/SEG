# Source Snapshots

This directory contains lightweight snapshots of key model and configuration files used by the current thesis experiments. These are copied for reading and documentation only; the runnable source of record remains in the original experiment directories under `SEG/`.

## Models

- `models/A2FPN_R34.py`: A2FPN-ResNet34 baseline.
- `models/a2fpn_bgadr.py`: current implementation used by `Ours` and the BGADR-family ablations.
- `models/a2fpn_building_enhance_c2c3.py`: early C2/C3 building enhancement attempt.
- `models/a2fpn_build_aux.py`: auxiliary-head pre-experiment family.
- `models/a2fpn_bgf.py`: BGF pre-experiment family.

## Current Configs

Key current configs include:

- `configs/potsdam_a2fpn_bgadr_nobuild_noedge_full30_1024_overlap768.py`: `Ours`.
- `configs/potsdam_a2fpn_bgadr_noattention_nobuild_noedge_full30_1024_overlap768.py`: NoAttention.
- `configs/potsdam_a2fpn_bgadr_buildaux_only_noguidance_full30_1024_overlap768.py`: BuildAuxOnly.
- `configs/potsdam_a2fpn_bgadr_edgeaux_only_noguidance_full30_1024_overlap768.py`: EdgeAuxOnly.
- `configs/potsdam_a2fpn_bgadr_c2c3c4_nobuild_noedge_full30_1024_overlap768.py`: C2C3C4.
- `configs/potsdam_a2fpn_bgadr_c3c4_p3_nobuild_noedge_full30_1024_overlap768.py`: C3C4-P3.

## Legacy Context

Older BGADR full, NoEdge, Tversky, FrozenBranch, WarmStartOnly, and C2C3 configs are retained only as experiment lineage context. They should not replace `Ours` as the final thesis method.
