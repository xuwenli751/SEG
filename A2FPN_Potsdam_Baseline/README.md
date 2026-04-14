# A2FPN Potsdam Baseline 文档化与结果产物方案

## Summary
- 继续采用你已经选定的“**A2FPN 原版结构不动，训练口径偏 A2FPN/TANet，工具链复用 GeoSeg**”路线。
- 除了 baseline 训练本身，这次同时把“**计划文档保存、实验目录组织、模型权重保存、收敛曲线输出、指标表格输出**”一次性设计完整。
- 文档格式固定为 `Markdown`。
- 训练结果产物固定为 `MD + CSV + PNG`。
- 当前 baseline 仍以 [A2FPN.py](/root/autodl-tmp/SEG/A2-FPN/A2FPN.py:1) 为唯一核心网络来源，不改原文件，只动态导入使用。

## Implementation Changes
- 在 `SEG` 根目录新增一份顶层计划文档：
  - `SEG/A2FPN_Potsdam_Baseline_Plan.md`
  - 内容为当前完整方案，作为总入口文档
- 在 `SEG` 下新增一个实验专用文件夹：
  - `SEG/A2FPN_Potsdam_Baseline/`
- 在该文件夹内再保存一份同内容方案文档：
  - `SEG/A2FPN_Potsdam_Baseline/README.md`
- 新文件夹内的结构固定为：
  - `configs/`：baseline 配置文件
  - `scripts/`：训练、测试、绘图、汇总脚本
  - `checkpoints/`：模型参数与最优权重
  - `logs/`：训练过程 CSV 日志
  - `figures/`：收敛曲线与可视化图
  - `tables/`：逐类指标表、总指标表
  - `reports/`：最终实验汇总 Markdown
- baseline 配置中固定保存以下训练超参数：
  - `seed = 42`
  - `epoch = 100`
  - `input = RGB`
  - `patch = 512 x 512`
  - `stride = 512`
  - `optimizer = Adam`
  - `lr = 1e-4`
  - `weight_decay = 0`
  - `scheduler = Constant`
  - `train_batch_size = 16`
  - `val_batch_size = 16`
  - `test_batch_size = 16`
- 数据划分继续固定为论文/TANet 官方 Potsdam 划分：
  - `val = 2_10`
  - `test = 2_13, 2_14, 3_13, 3_14, 4_13, 4_14, 4_15, 5_13, 5_14, 5_15, 6_13, 6_14, 6_15, 7_13`
  - `train = 其余 22 张可用图，排除 7_10`
- 标签固定使用 `label_noBoundary / eroded` 版本，训练和评估都按 6 类组织，均值指标按前 5 类汇总。

## Outputs / Artifacts
- 模型参数保存策略固定为：
  - `checkpoints/best.ckpt`：最佳验证指标权重
  - `checkpoints/last.ckpt`：最后一个 epoch 权重
  - `checkpoints/train_config.json`：本次训练完整配置快照
  - `checkpoints/model_summary.md`：模型结构、参数量、输入输出形状摘要
- 日志保存策略固定为：
  - `logs/metrics.csv`：每 epoch 的 `train/val OA, F1, mIoU, loss`
  - `logs/per_class_metrics_best.csv`：best 模型的逐类 F1/IoU/OA 汇总
  - `logs/per_class_metrics_last.csv`：last 模型的逐类 F1/IoU/OA 汇总
  - `logs/test_metrics.csv`：test 集主结果
- 收敛曲线固定产出为 PNG：
  - `figures/loss_curve.png`
  - `figures/oa_curve.png`
  - `figures/f1_curve.png`
  - `figures/miou_curve.png`
  - `figures/summary_curve.png`
- “动态收敛曲线”定义固定为：
  - 每次完成验证 epoch 后，自动从最新 CSV 日志重绘并覆盖上述 PNG
  - 图中同时展示 `train` 与 `val` 曲线
  - 横轴为 epoch，纵轴分别为 loss / OA / F1 / mIoU
  - `summary_curve.png` 采用 2x2 子图统一展示
- 论文要求的“每类 F1 表格”固定输出两种形式：
  - `tables/per_class_f1_best.csv`
  - `tables/per_class_f1_best.md`
- 表格中固定列为：
  - `Class`
  - `F1`
  - `IoU`
  - `Precision`
  - `Recall`
- 类别顺序固定为：
  - `ImSurf`
  - `Building`
  - `LowVeg`
  - `Tree`
  - `Car`
  - `Clutter`
- 最终实验报告固定输出：
  - `reports/baseline_report.md`
- 该报告包含：
  - 训练配置摘要
  - best/last/test 总指标表
  - 每类 F1 Markdown 表格
  - OA/F1/mIoU 收敛曲线引用
  - 是否使用 TTA 的说明
  - 训练集、验证集、测试集 tile 列表

## RTX 4090 Batch/LR Recommendations
- 当前 baseline 默认配置已切换到保守稳定档：`patch=512`、`AMP=False`、`batch=16`、`lr=1e-4`
- 推荐表只针对当前这套 `A2FPN + Potsdam + patch=512 + AMP`
- `batch` 影响速度、梯度噪声、BatchNorm 统计、收敛稳定性和最终 `OA/F1/mIoU`
- `lr` 采用次线性放大，而不是线性翻倍
- 因为 `4090` 与 `3090` 都是 `24GB`，且你在 `3090 24GB` 上 `1024x1024, batch=8` 已接近 `80%` 显存，所以 `1024` 输入当前不建议盲目增大物理 batch

| Profile | Patch | Batch | LR | 用途 |
| --- | --- | --- | --- | --- |
| baseline-default | 512 | 16 | 1e-4 | 当前主配置，已切换到保守稳定档 |
| 4090-safe | 512 | 16 | 1e-4 | 推荐默认实验档，优先避免数值不稳定 |
| 4090-aggressive | 512 | 24 | 1e-3 | 推荐吞吐档，优先速度 |
| 4090-upper-bound | 512 | 32 | 1.25e-3 | 仅文档提示，不设为默认 |
| ref-1024 | 1024 | 8 | 5e-4 ~ 6e-4 | 参考 3090 上的经验，不做当前主配置 |

- 配置联动：
  - 默认配置文件：`configs/potsdam_a2fpn_baseline.py`
  - 4090-safe 配置文件：`configs/potsdam_a2fpn_baseline_4090_safe.py`
  - 4090-aggressive 配置文件：`configs/potsdam_a2fpn_baseline_4090_aggressive.py`
  - 三份配置除 `batch/lr` 外其余参数完全一致

## Stability Notes
- 当前默认目标是“先稳定跑通”，不是直接追论文最优结果。
- 默认训练口径已经切到：
  - `Adam`
  - `lr=1e-4`
  - `weight_decay=0`
  - `Constant LR`
  - `AMP=False`
  - `gradient clipping=1.0`
- 若某个 batch 出现 `non-finite loss/logits`，训练脚本会跳过该 batch，并把 `nonfinite/skipped` 计数写入 `metrics.csv`

## Test Plan
- 文档检查：
  - `SEG/A2FPN_Potsdam_Baseline_Plan.md` 与 `SEG/A2FPN_Potsdam_Baseline/README.md` 内容一致
  - 新建目录结构完整且命名统一
- 配置检查：
  - 配置快照能完整记录 seed、epoch、batch、lr、wd、scheduler、split、patch 规则
  - 动态导入的模型确实来自 `SEG/A2-FPN/A2FPN.py`
- 训练过程检查：
  - 每个 epoch 后 `metrics.csv` 追加一行
  - 每个验证周期后自动刷新 `loss / oa / f1 / miou` 四张曲线图
  - `best.ckpt` 能根据验证指标正确覆盖更新
- 评估结果检查：
  - `per_class_f1_best.csv` 与 `per_class_f1_best.md` 的数值一致
  - 总指标与逐类指标来自同一 best checkpoint
  - `reports/baseline_report.md` 中引用的图表和 CSV 路径都存在
- 基线完整性检查：
  - 跑完 100 epoch 后，至少能交付完整的 `checkpoint + logs + figures + tables + report`
  - 后续接入 `TAPP/TAM/AFEM` 时无需改动文档与结果产物接口，只新增模型配置和实验条目即可

## Assumptions
- 顶层计划文档与实验文件夹内 README 允许保存同一份内容，不再拆成长短两个版本。
- baseline 主监控指标默认使用 `val_mean_f1_5cls`，同时输出 6 类逐类结果。
- 收敛曲线以“每个验证 epoch 自动刷新 PNG”作为“动态”定义，不额外引入前端可交互可视化。
- 结果表格以 `CSV + Markdown` 双份保存，不再额外生成 Excel。
- 这次仍然只做 `A2FPN baseline`，不提前实现 `TAPP/TAM/AFEM`，但目录和报告结构预留扩展位。
