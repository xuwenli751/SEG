# A2FPN-BGADR Experiment Design Report

## 0. Latest Ablation Summary for Thesis Writing

Updated: 2026-05-11

The current thesis-facing final structure is the clean detail-enhancement variant:

```text
C2 + C3 detail fusion -> CBAM -> gated residual injection into P2
```

This variant does not use building auxiliary loss, edge auxiliary loss, probability guidance, or final building logit correction in the effective forward loss/design.

| Method / Variant | Detail Inputs | Attention | Auxiliary Loss / Guidance | Injection | OA | mIoU 6cls | Building F1 | Building IoU | Thesis Role |
|---|---|---|---|---|---:|---:|---:|---:|---|
| A2FPN-R34 baseline | none | none | none | none | 0.905860 | 0.791211 | 0.649023 | 0.480410 | baseline |
| BGADR full | C2+C3 | CBAM | build + edge + probability guidance | P2 | 0.912825 | 0.799374 | 0.642329 | 0.473111 | early full design |
| NoBuildNoEdge Full30 | C2+C3 | CBAM | none | P2 | 0.913303 | 0.800535 | 0.645782 | 0.476867 | final proposed structure |
| NoAttention NoBuildNoEdge | C2+C3 | none | none | P2 | 0.912443 | 0.798136 | 0.641846 | 0.472587 | verifies CBAM |
| BuildAuxOnly NoGuidance | C2+C3 | CBAM | build only | P2 | 0.913017 | 0.799605 | 0.643100 | 0.473948 | verifies building auxiliary loss |
| EdgeAuxOnly NoGuidance | C2+C3 | CBAM | edge only | P2 | 0.913233 | 0.800425 | 0.645522 | 0.476584 | verifies edge auxiliary loss |
| C2C3C4 NoBuildNoEdge | C2+C3+C4 | CBAM | none | P2 | 0.913702 | 0.799155 | 0.635600 | 0.465846 | verifies feature-level selection |
| C3C4-P3 NoBuildNoEdge | C3+C4 | CBAM | none | P3 | 0.912735 | 0.798486 | 0.641321 | 0.472018 | verifies injection position |
| WarmStartOnly | none | none | none | none | 0.913121 | 0.800105 | 0.646851 | 0.478034 | training-strategy control |

Key conclusion for the thesis:

1. `NoBuildNoEdge Full30` improves mIoU6 over A2FPN-R34 by 0.009324, i.e. +0.9324 percentage points.
2. Removing CBAM lowers mIoU6 from 0.800535 to 0.798136, supporting the attention module.
3. Adding C4 into the P2 detail branch lowers mIoU6 to 0.799155, so C2/C3 is the better detail-source combination.
4. Moving the residual injection from P2 to P3 lowers mIoU6 to 0.798486, supporting P2 injection.
5. Building/edge auxiliary supervision and explicit guidance are not consistently better than the clean detail branch; they should be discussed as exploratory components rather than the final design.

## 1. Experiment Objective

This experiment aims to improve Potsdam RGB semantic segmentation on top of the existing A2FPN-ResNet34 baseline by adding a building-guided low-level detail refinement branch.

The proposed model is named:

```text
A2FPN-BGADR
Building-Guided Attention Detail Refinement A2FPN
```

The target is not to replace A2FPN. The target is to preserve the strong A2FPN-R34 representation and add a controlled residual branch that improves building completeness, boundary quality, and small-object recall.

## 2. Current Evidence and Motivation

The existing A2FPN-R34 1024-overlap768 baseline is strong:

| Model | Train Epochs | Test OA | Test mIoU 5cls | Test mIoU 6cls | Building F1 | Building IoU |
|---|---:|---:|---:|---:|---:|---:|
| A2FPN-R34 baseline | 100 | 0.905860 | 0.762583 | 0.791211 | 0.649023 | 0.480410 |
| C2C3 AuxOnly | 30 | 0.903041 | 0.745158 | 0.776721 | 0.607660 | 0.436430 |
| C2C3 Full | 51 running/stopped candidate | 0.903092 | 0.749276 | 0.778525 | 0.600601 | 0.429185 |

The existing C2C3 branch shows useful but insufficient behavior:

- It improves over weaker short-run baselines.
- It does not outperform the 100-epoch A2FPN-R34 baseline.
- Building precision is high, but recall is low.
- The full logit-correction version is unstable after epoch 24 and does not improve after epoch 50.
- AuxOnly has slightly better Building F1/IoU than the full version, suggesting direct final-logit correction is not the key.

Therefore, the next model should address three problems:

1. Start from the strong A2FPN-R34 baseline instead of retraining the whole model from scratch.
2. Make the new branch residual and gated so it cannot destroy the baseline representation.
3. Add building recall and boundary-oriented supervision instead of only region classification.

## 3. Proposed Network

### 3.1 Baseline Backbone

The baseline A2FPN-R34 encoder produces:

```text
C2: 64 channels, 1/4 resolution
C3: 128 channels, 1/8 resolution
C4: 256 channels, 1/16 resolution
C5: 512 channels, 1/32 resolution
```

The original FPN path is:

```text
P5 = Conv1x1(C5)
P4 = up(P5) + Conv1x1(C4)
P3 = up(P4) + Conv1x1(C3)
P2 = up(P3) + Conv1x1(C2)
```

The proposed branch only modifies the low-level P2 fusion stage.

### 3.2 Building-Guided Detail Fusion Branch

The detail branch fuses C2 and C3:

```text
C2 -> 1x1 Conv -> 64 channels
C3 -> 1x1 Conv -> 64 channels -> bilinear upsample to C2 size
concat(C2_proj, C3_proj) -> 3x3 Conv -> 3x3 Conv -> detail
```

Output:

```text
detail: [B, 64, H/4, W/4]
```

Rationale:

- C2 keeps texture and boundary detail.
- C3 provides stronger building semantics.
- Their fusion is more suitable for building boundary and small-building refinement than directly using high-level C5 context.

### 3.3 Attention Detail Refinement

The first recommended attention module is CBAM, because it is lightweight and stable:

```text
detail_att = CBAM(detail)
detail_refined = detail + gamma_att * detail_att
```

Recommended initialization:

```text
gamma_att = 0
```

Alternative attention modules for ablation:

- SE block
- AFEM
- No attention

AFEM should be used as a residual refinement module, not as a direct replacement for C2/C3 features:

```text
detail_refined = detail + gamma_afem * AFEM(detail)
```

### 3.4 Boundary Auxiliary Head

Add a boundary head:

```text
detail_refined -> 3x3 Conv -> Dropout -> 1x1 Conv -> edge_logits
```

The edge target is generated from the building mask:

```text
edge_target = dilate(building_mask) - erode(building_mask)
```

This target does not require extra annotation.

Rationale:

- Building segmentation errors are often located at object boundaries.
- The current models show low recall, implying incomplete building regions.
- Boundary supervision forces the C2/C3 detail branch to preserve shape and contour information.

### 3.5 Building Auxiliary Mask Head

Keep the building auxiliary head:

```text
detail_refined -> 3x3 Conv -> Dropout -> 1x1 Conv -> build_logits
```

The recommended first version is AuxOnly:

```text
use_building_logit_correction = False
```

Rationale:

- Existing AuxOnly results have slightly better Building F1/IoU than full logit correction.
- Directly adding build_logits to the final Building channel can increase instability.
- The auxiliary head should guide the detail branch during training, not override the final classifier.

### 3.6 Edge-Guided Gated Residual Injection

Inject the refined detail into P2:

```text
edge_prob = sigmoid(edge_logits)
detail_guided = detail_refined * (1 + gamma_edge * edge_prob)
p2 = p2_original + alpha * detail_guided
```

Recommended initialization:

```text
alpha = 0
gamma_edge = 0
```

or, if sigmoid gates are used:

```text
alpha_logit = -6.0
gamma_edge_logit = -6.0
```

Rationale:

- The original A2FPN P2 feature remains unchanged at initialization.
- The new branch only learns residual corrections.
- If the branch is not useful, the learned gate can remain small.

## 4. Loss Function

The total loss is:

```text
L = L_seg + lambda_build * L_build + lambda_edge * L_edge
```

### 4.1 Main Segmentation Loss

Use the original multiclass cross-entropy:

```text
L_seg = CrossEntropy(seg_logits, mask)
```

### 4.2 Building Auxiliary Loss

Use Tversky loss to improve building recall:

```text
L_build = Tversky(build_logits, building_mask, alpha=0.3, beta=0.7)
```

Rationale:

- The current C2C3 variants have higher precision but lower recall than the 100-epoch baseline.
- Setting beta larger than alpha penalizes false negatives more strongly.

Recommended initial weight:

```text
lambda_build = 0.2
```

### 4.3 Boundary Auxiliary Loss

Use BCE plus Dice:

```text
L_edge = BCEWithLogits(edge_logits, edge_target) + Dice(edge_logits, edge_target)
```

Recommended initial weight:

```text
lambda_edge = 0.05
```

The edge loss should be small. If it is too large, the model may overfit contours and hurt region consistency.

## 5. Training Strategy

### 5.1 Baseline-Safe Warm Start

Initialize the original A2FPN parts from:

```text
/root/autodl-tmp/SEG/A2FPN_Potsdam_R34/checkpoints/best.ckpt
```

Initialize all new BGADR modules randomly.

New residual gates are initialized to zero or near-zero, so the model starts as the original A2FPN-R34 baseline.

### 5.2 Two-Stage Optimization

Stage 1: branch warmup

```text
Epochs: 1-5
Frozen: A2FPN backbone, FPN, aggregation, final classifier
Trainable: BGADR branch, build head, edge head, residual gates
LR new modules: 1e-4
```

Stage 2: safe fine-tuning

```text
Epochs: 6-30
Trainable: all modules
LR baseline modules: 1e-5
LR new modules: 1e-4
```

Optional Stage 3:

Only continue to 50 epochs if validation improves:

```text
LR baseline modules: 5e-6
LR new modules: 5e-5
```

### 5.3 Early Stopping Rules

Use the 100-epoch A2FPN-R34 baseline as the main target:

```text
Test mIoU 6cls target: 0.791211
Test Building IoU target: 0.480410
```

Since test should not be overused during development, validation rules are:

- At epoch 15: stop if val_buildmix_score is clearly below the current C2C3 best trend.
- At epoch 30: continue only if best validation score exceeds the current C2C3/AuxOnly best or is very close to the 100-epoch baseline trend.
- At epoch 50: stop unless best_global or best_buildmix has been refreshed.

Practical threshold:

```text
continue after 30 epochs if:
  val_buildmix_score >= 0.8324
or
  val_mean_f1_5cls >= 0.8715
```

These are the current AuxOnly validation best values.

## 6. Ablation Study Design

The ablation must separate structure gain from training-strategy gain.

| ID | Experiment | Purpose |
|---|---|---|
| A0 | A2FPN-R34 100ep baseline | Main baseline |
| A1 | Current C2C3 Full | Existing full branch reference |
| A2 | Current C2C3 AuxOnly | Existing auxiliary-only reference |
| B0 | Warm-start A2FPN, no new branch | Check whether fine-tuning alone improves |
| B1 | C2/C3 detail + zero-init gate | Test detail residual branch |
| B2 | B1 + Tversky building aux | Test building recall supervision |
| B3 | B2 + CBAM residual attention | Test attention refinement |
| B4 | B3 + boundary auxiliary head | Test boundary supervision |
| B5 | B4 + final building logit correction | Test whether direct logit correction helps |
| B6 | B4 with AFEM instead of CBAM | Compare literature-inspired AFEM |
| B7 | B4 with SE instead of CBAM | Test simpler channel attention |

Recommended priority:

```text
A0, A2, B0, B1, B2, B3, B4
```

Run B5-B7 only if B4 is promising.

## 7. Evaluation Metrics

Main metrics:

- OA
- mean F1 5cls
- mean IoU 5cls
- mean F1 6cls
- mean IoU 6cls
- per-class F1
- per-class IoU

Building-specific metrics:

- Building precision
- Building recall
- Building F1
- Building IoU

Boundary-specific optional metrics:

- Boundary IoU
- Building boundary F1

The key model selection score should not rely only on global mIoU. Use a mixed score:

```text
buildmix_score = 0.5 * val_mean_f1_5cls + 0.5 * val_building_f1
```

or:

```text
buildmix_iou_score = 0.5 * val_mean_iou_5cls + 0.5 * val_building_iou
```

## 8. Expected Outcome

This design is not guaranteed to outperform the 100-epoch A2FPN-R34 baseline, but it is more likely to work than the current C2C3 Full version for the following reasons:

1. It starts from a strong baseline instead of relearning the whole model.
2. The residual gates make the new branch safe at initialization.
3. AuxOnly avoids unstable final-logit correction.
4. Tversky loss directly targets low Building recall.
5. Boundary supervision targets the main structural weakness of building segmentation.
6. Attention refinement is applied only to the detail branch, reducing the risk of disturbing high-level semantics.

Success criteria:

```text
Primary:
  Test mean_iou_6cls > 0.791211
  or Test mean_iou_5cls > 0.762583

Secondary:
  Building IoU > 0.480410
  Building F1 > 0.649023

Minimal useful improvement:
  no global metric regression
  and Building IoU improves by at least +0.005
```

## 9. Risks and Controls

Risk 1: The new branch overfits building boundaries.

Control:

- Keep lambda_edge small.
- Monitor LowVeg/Tree degradation.

Risk 2: Building precision increases but recall remains low.

Control:

- Increase Tversky beta from 0.7 to 0.8.
- Reduce direct logit correction.

Risk 3: Warm-start improvement is only caused by extra fine-tuning.

Control:

- Include B0 warm-start A2FPN without new branch.

Risk 4: Attention module adds instability.

Control:

- Use CBAM first.
- Keep AFEM as an ablation only.
- Use zero-init residual gates.

## 10. Recommended First Implementation

The first implementation should be:

```text
B4:
  C2/C3 detail fusion
  + CBAM residual attention
  + zero-init gated P2 residual
  + building Tversky auxiliary loss
  + boundary auxiliary loss
  + no final building logit correction
  + warm-start from A2FPN-R34 100ep best.ckpt
```

This is the best balance between novelty, stability, and task relevance.

## 11. Literature Rationale

The design follows these established ideas:

- CBAM uses channel and spatial attention for lightweight feature refinement.
- SE-style recalibration supports safe channel-wise feature enhancement.
- DeepLabv3+ shows that decoder-level refinement helps object boundary quality.
- Boundary-assisted building extraction shows that boundary cues are useful for building morphology.
- Boundary loss and related boundary-aware objectives support combining region and contour supervision.

References:

- CBAM: https://arxiv.org/abs/1807.06521
- SE: https://arxiv.org/abs/1709.01507
- DeepLabv3+: https://openaccess.thecvf.com/content_ECCV_2018/papers/Liang-Chieh_Chen_Encoder-Decoder_with_Atrous_ECCV_2018_paper.pdf
- Boundary-Assisted Learning for Building Extraction: https://www.mdpi.com/2072-4292/13/4/760
- Boundary Loss: https://arxiv.org/abs/1812.07032
