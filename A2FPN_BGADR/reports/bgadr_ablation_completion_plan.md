# BGADR Ablation Completion Plan

Updated: 2026-05-10

## Objective

当前已有实验说明 BGADR 相对原始 A2FPN-R34 能提升整体 mIoU，但 Building 辅助、edge 辅助和概率引导并未稳定改善结果。下一轮消融的目标是把以下因素拆开：

1. C2/C3 detail residual branch 是否本身有效。
2. CBAM attention 是否贡献收益。
3. Building auxiliary Tversky loss 是否提升 Building recall。
4. Edge auxiliary loss 是否独立有益。
5. 干净结构版本在低学习率续训后能否作为最终结构候选。

## Completed Evidence

| ID | Experiment | Status | Role |
|---|---|---|---|
| A0 | A2FPN-R34 baseline | completed | 原始强基线 |
| A1 | C2C3 Full | completed | 早期结构探索，不作为最终结构 |
| A2 | C2C3 AuxOnly | completed | 早期辅助头对照 |
| B0 | WarmStartOnly | completed | 训练策略对照，不含 BGADR 结构 |
| B1 | BGADR full | completed | C2/C3 detail + CBAM + build aux + edge aux |
| B2 | NoEdge | completed | 原有 edge loss 权重消融 |
| B3 | Tversky08 | completed | Building Tversky recall 权重消融 |
| B4 | BuildEdge Full30 | completed | building + edge 概率共同引导 P2 |
| B5 | NoBuildNoEdge Full30 | completed | 去掉 building/edge aux 和概率引导，保留 detail + CBAM |
| B6 | FrozenBranch 30ep | completed | 冻结主干，仅训练新增分支 |
| B7 | BGADR LR3e-6 Plus15 | completed | BGADR 结构续训 |

## New Required Ablations

| ID | Experiment | Config | Output Dir | Purpose |
|---|---|---|---|---|
| C1 | NoAttention NoBuildNoEdge Full30 | `configs/potsdam_a2fpn_bgadr_noattention_nobuild_noedge_full30_1024_overlap768.py` | `runs/NoAttention_NoBuildNoEdge_Full30` | completed |
| C2 | BuildAuxOnly NoGuidance Full30 | `configs/potsdam_a2fpn_bgadr_buildaux_only_noguidance_full30_1024_overlap768.py` | `runs/BuildAuxOnly_NoGuidance_Full30` | completed |
| C3 | EdgeAuxOnly NoGuidance Full30 | `configs/potsdam_a2fpn_bgadr_edgeaux_only_noguidance_full30_1024_overlap768.py` | `runs/EdgeAuxOnly_NoGuidance_Full30` | completed |
| C4 | NoBuildNoEdge LR3e-6 Plus15 | `configs/potsdam_a2fpn_bgadr_nobuild_noedge_lr3e6_plus15_1024_overlap768.py` | `runs/NoBuildNoEdge_LR3e6_Plus15` | completed |

## Run Commands

```bash
cd /root/autodl-tmp/SEG

python A2FPN_BGADR/scripts/train.py \
  --config A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_noattention_nobuild_noedge_full30_1024_overlap768.py

python A2FPN_BGADR/scripts/train.py \
  --config A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_buildaux_only_noguidance_full30_1024_overlap768.py

python A2FPN_BGADR/scripts/train.py \
  --config A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_edgeaux_only_noguidance_full30_1024_overlap768.py

python A2FPN_BGADR/scripts/train.py \
  --config A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_nobuild_noedge_lr3e6_plus15_1024_overlap768.py \
  --resume A2FPN_BGADR/runs/NoBuildNoEdge_Full30/checkpoints/best_buildmix.ckpt
```

## Interpretation Rules

| Comparison | If Result | Interpretation |
|---|---|---|
| C1 vs NoBuildNoEdge Full30 | C1 lower | CBAM is useful in the clean detail branch |
| C1 vs NoBuildNoEdge Full30 | C1 similar or higher | C2/C3 detail branch is sufficient; CBAM can be removed |
| C2 vs NoBuildNoEdge Full30 | Building recall/F1 higher without global regression | Building aux is useful |
| C2 vs NoBuildNoEdge Full30 | Building lower or global mIoU lower | Building aux is not stable under this recipe |
| C3 vs NoBuildNoEdge Full30 | boundary/Building improves without mIoU drop | Edge aux is useful |
| C3 vs NoBuildNoEdge Full30 | no improvement | Edge aux should be described as ineffective |
| C4 vs NoBuildNoEdge Full30 | higher mIoU6 or Building IoU | Clean structure benefits from conservative continuation |
| C4 vs BGADR LR3e-6 Plus15 | higher | Final structural candidate should use NoBuildNoEdge continuation |

## Completed Results

| Experiment / Checkpoint | OA | mIoU 5cls | mIoU 6cls | Building F1 | Building IoU | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| NoAttention NoBuildNoEdge last | 0.913232 | 0.771222 | 0.799797 | 0.643355 | 0.474225 | CBAM removal weakens the clean branch |
| BuildAuxOnly NoGuidance best_buildmix | 0.913017 | 0.771085 | 0.799605 | 0.643100 | 0.473948 | Building aux alone is not beneficial |
| EdgeAuxOnly NoGuidance best_buildmix | 0.913233 | 0.771966 | 0.800425 | 0.645522 | 0.476584 | Edge aux alone is useful but only slightly below clean NoBuildNoEdge |
| NoBuildNoEdge LR3e-6 Plus15 last | 0.913923 | 0.771848 | 0.800640 | 0.643785 | 0.474692 | Continuation improves last checkpoint but validation-selected best is weaker |

## Thesis Recommendation

论文主线建议固定为：

```text
A2FPN-R34 baseline
-> C2C3 early exploration
-> BGADR full
-> controlled ablations
-> best structure-preserving BGADR variant
```

不要把 WarmStartOnly 作为创新模型；它只作为训练策略对照。
