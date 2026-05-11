# Experiment Lineage

## Stage 1: Baseline

The thesis baseline is the strong A2FPN-R34 test row:

```text
OA = 0.905860
mIoU6 = 0.791211
```

## Stage 2: Early C2/C3 Building Enhancement

The early `A2FPN_BuildingEnhance_C2C3` experiments tested C2/C3 detail fusion with building-oriented heads and logit correction. These runs were not competitive with the A2FPN-R34 baseline, so they should be treated as exploratory.

## Stage 3: BGADR Full

`BGADR full` added:

- C2/C3 detail fusion.
- CBAM attention.
- Building auxiliary loss.
- Edge auxiliary loss.
- Probability-guided detail injection.

It improved global metrics over baseline, but the auxiliary/guidance components did not become the best final design.

## Stage 4: Clean Final Design

The final thesis-facing method is `Ours`:

```text
C2/C3 detail fusion + CBAM + gated residual P2 injection
```

Inactive in `Ours`:

- Building auxiliary loss.
- Edge auxiliary loss.
- Building/edge probability guidance.
- Final Building logit correction.

## Stage 5: Final Ablations

The main ablation logic is:

- `NoAttention`: validates CBAM.
- `BuildAuxOnly`: tests whether building auxiliary loss helps.
- `EdgeAuxOnly`: tests whether edge auxiliary loss helps.
- `C2C3C4`: tests whether adding C4 helps.
- `C3C4-P3`: tests whether injecting into P3 helps.
- `WarmStartOnly`: training-strategy control without the proposed structure.

## Thesis Usage

Use `Ours` as the proposed model. Use `BGADR full` only as an early full design and ablation baseline. Do not present WarmStartOnly as a network contribution.
