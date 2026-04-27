# 修复 A2FPN/AFEM 会话加载：阶段工作总结

更新时间：2026-04-27

## 1. 会话加载问题处理结论

最开始的问题是旧会话“分析 A2FPN 与 AFEM 融合方案”加载不出来，且该会话使用 GPT-5.5。

已完成处理：

- 确认这更可能是单个会话上下文过大、工具输出过长、客户端缓存或会话状态恢复失败导致。
- 给出的处理建议是：重启 IDE、用浏览器打开、清缓存/无痕窗口、换网络；如果仍无法打开，就在新会话中接续分析。
- 后续实际采用了“新会话接续”的方式，没有依赖旧会话内容继续推进。

## 2. 已完成的模型与实验设计工作

已基于 `A2FPN_BuildingEnhance_C2C3` 当前代码和已有结果，完成了 BGADR 第一版方案设计，并写成实验设计报告：

- 报告路径：`/root/autodl-tmp/SEG/A2FPN_BuildingEnhance_C2C3/reports/bgadr_experiment_design_report.md`
- 模型名称：`A2FPN-BGADR`
- 全称：`Building-Guided Attention Detail Refinement A2FPN`

核心设计结论：

- 保留 A2FPN-ResNet34 主干和原始 FPN/AAM 路径。
- 从 `C2/C3` 分出建筑细节增强分支。
- 使用低层纹理 `C2` 和中层语义 `C3` 进行 detail fusion。
- 在 detail feature 上加入轻量 CBAM 注意力。
- 增加 building auxiliary head。
- 增加 edge auxiliary head，边界标签由 building mask 的膨胀/腐蚀生成。
- 通过 zero-init residual gate 将 detail feature 注入 `P2`。
- 不再默认使用 final building logit correction，因为旧 C2C3 full 结果显示该路径不稳定。

推荐第一版结构：

```text
C2/C3 detail fusion
+ CBAM residual attention
+ zero-init gated P2 residual
+ building Tversky auxiliary loss
+ boundary auxiliary loss
+ no final building logit correction
+ warm-start from A2FPN-R34 100ep best.ckpt
```

## 3. 已完成的代码实现

已新建并实现完整 BGADR 实验目录：

- 主目录：`/root/autodl-tmp/SEG/A2FPN_BGADR`
- 模型文件：`/root/autodl-tmp/SEG/A2FPN_BGADR/models/a2fpn_bgadr.py`
- 主配置：`/root/autodl-tmp/SEG/A2FPN_BGADR/configs/potsdam_a2fpn_bgadr_1024_overlap768.py`
- 训练脚本：`/root/autodl-tmp/SEG/A2FPN_BGADR/scripts/train.py`
- 评估脚本：`/root/autodl-tmp/SEG/A2FPN_BGADR/scripts/evaluate.py`
- smoke test 脚本：`/root/autodl-tmp/SEG/A2FPN_BGADR/scripts/smoke_train.py`

实现内容包括：

- `BGADRBranch`：融合 `C2/C3`，输出 refined detail、building logits、edge logits。
- `CBAM`：作为 detail feature 的轻量注意力模块。
- `alpha/gamma_att/gamma_edge`：零初始化残差门控，避免初始化时破坏 baseline。
- `return_aux=True`：训练阶段返回 `{build_logits, edge_logits}`。
- 主分割输出保持普通 logits，评估阶段不受辅助头影响。
- 训练脚本支持：
  - warm-start 加载 baseline 权重；
  - baseline 参数和新增参数分组学习率；
  - building Tversky loss；
  - edge BCE + Dice loss；
  - TTA 测试；
  - `buildmix_score` 监控。

## 4. 已完成的消融/变体配置

已创建并运行过以下实验目录：

| 实验 | 目录 | 作用 |
|---|---|---|
| BGADR full | `/root/autodl-tmp/SEG/A2FPN_BGADR` | 完整结构：CBAM + building aux + edge aux |
| BGADR NoEdge | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/NoEdge` | 去掉 edge loss，用于验证边界监督作用 |
| BGADR Tversky08 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/Tversky08` | 调整 Tversky 偏 recall 权重 |
| WarmStartOnly | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly` | 不加新结构，只验证 warm-start/续训收益 |
| WarmStartOnly LR3e-6 Plus15 | `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly_LR3e6_Plus15` | 从 WarmStartOnly 继续低学习率训练 15 epoch |

## 5. 已完成训练与测试结果

原始强基线：

| 模型/ckpt | OA | mIoU 5cls | mIoU 6cls | Building F1 | Building IoU |
|---|---:|---:|---:|---:|---:|
| A2FPN-R34 100ep best | 0.905860 | 0.762583 | 0.791211 | 0.649023 | 0.480410 |

主要新结果：

| 模型/ckpt | OA | mIoU 5cls | mIoU 6cls | Building F1 | Building IoU |
|---|---:|---:|---:|---:|---:|
| BGADR full best_buildmix | 0.912825 | 0.770884 | 0.799374 | 0.642329 | 0.473111 |
| BGADR full last | 0.913572 | 0.770492 | 0.799400 | 未单独摘录 | 未单独摘录 |
| WarmStartOnly 30ep best | 0.912508 | 0.771056 | 0.799792 | 0.649794 | 0.481255 |
| Plus15 best_buildmix | 0.913341 | 0.772017 | 0.800830 | 0.650672 | 0.482219 |
| Plus15 last | 0.913641 | 0.772396 | 0.801019 | 0.648612 | 0.479960 |

Plus15 结果摘要已写入：

- `/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly_LR3e6_Plus15/reports/experiment_summary.md`

## 6. 当前技术判断

1. 当前最强整体结果是：

```text
/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly_LR3e6_Plus15/checkpoints/last.ckpt
```

它的测试结果：

```text
OA        = 0.913641
mIoU 5cls = 0.772396
mIoU 6cls = 0.801019
F1 5cls   = 0.861808
F1 6cls   = 0.880050
```

2. 当前 Building 指标最好的候选是：

```text
/root/autodl-tmp/SEG/A2FPN_BGADR/runs/WarmStartOnly_LR3e6_Plus15/checkpoints/best_buildmix.ckpt
```

它的 Building 结果：

```text
Building Precision = 0.756290
Building Recall    = 0.570938
Building F1        = 0.650672
Building IoU       = 0.482219
```

3. BGADR full 的结构实验是有价值的，但目前没有压过 WarmStartOnly/Plus15。

4. 论文表述上要区分两件事：

- `BGADR` 是结构创新探索：多尺度 C2/C3 融合 + 注意力 + 建筑/边界辅助监督。
- `WarmStartOnly + LR3e-6 Plus15` 是最终性能优化策略：属于参数设置和训练策略优化，不能单独包装成主要网络结构创新。

## 7. 代码状态提醒

当前工作区仍有未提交/未纳入版本管理的内容：

- `A2FPN_BGADR/` 是新增实验目录。
- `A2FPN_BuildingEnhance_C2C3/` 下已有新增文件。
- `A2FPN_BuildingEnhance_C2C3/models/a2fpn_building_enhance_c2c3.py` 还有一处未提交修改：给旧 C2C3 模型增加了 `use_building_logit_correction` 开关。

这不是错误，但后续写论文或继续实验前，建议先整理版本状态，避免把不同阶段的实验混在一起。

## 8. 下一步建议

下一步不建议马上继续大改网络。优先顺序如下：

1. 固定最终结果表。
   - 总体性能主结果用 `Plus15 last.ckpt`。
   - Building 类强调结果用 `Plus15 best_buildmix.ckpt`。

2. 补齐论文/报告需要的证据。
   - 导出最终 test 表。
   - 整理 per-class 指标。
   - 生成或挑选可视化预测图，对比 baseline、BGADR、Plus15。
   - 明确写出 BGADR full 为什么没有作为最终最优模型：结构有研究价值，但 warm-start 低学习率续训更稳。

3. 做一次轻量复核，而不是继续盲跑。
   - 检查 Plus15 的 `last.ckpt`、`best_buildmix.ckpt` 是否都能独立加载评估。
   - 确认 `resume_lr_override` 已写入配置，避免以后 resume 学习率回弹。
   - 确认没有后台训练进程。

4. 决定论文主线。
   - 推荐主线：A2FPN-R34 作为基础模型，BGADR 作为结构改进探索，最终通过 warm-start + 低学习率续训得到最优结果。
   - 不建议把 WarmStartOnly 单独说成网络创新。

5. 如果还要继续实验，只做小范围验证。
   - 优先验证 `Plus15 last` 的可视化质量和稳定性。
   - 其次可做一次固定 seed 的重复评估。
   - 暂不建议继续加 AFEM 或更复杂分支，除非论文明确需要结构消融补充。
