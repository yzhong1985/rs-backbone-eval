# T16 河北林草 AEF-only + UPerNet 40 epoch 探针预声明 — 2026-12-25

> 状态：运行前预声明（诊断，RTX 5090）。背景：`aef_t16_only_upernet` seed17（20 epoch，fixed64 AEF 2024，无 LIM/RGB）test mIoU **0.6883**（前景 0.5940 / 内丘 0.6568 / 张北 0.6676），validation mIoU ep5/10/15/20 = **0.6779 / 0.6785 / 0.6909 / 0.7038**，best epoch=20 且训练 loss 仍在下降（0.4766 → 0.2674）。需要判断提高训练预算到 40 epoch（cosine 周期同步改为 40）是否能带来可复现的 test 收益，而不是仅由 20 epoch cosine 末端退火造成。

## 固定条件（与 20 epoch 档完全一致，仅改预算）

- 任务/数据/划分：T16 manifest 固定
  `4f57240654542020051eb4254a6fe4e426e9e45f6f15b55c2fe69bda46fc51ed.jsonl`
  （6009 train / 1234 val / 1339 test）；6×6 瓦片空间块划分。
- 输入：`data_root/derived/t16-aef2024/` 固定 64×64 AEF 网格；`decode_aef` 解码、无效格置零；不读 RGB、不加载 LIM checkpoint。训练前照常执行 summary 来源校验与全量 `preflight_aef_grids`。
- 模型：`aef_annual_2024`（worker_id `lim`），共享 `UPerNetHead([64], num_classes=3, fpn_dim=256)` 单层 UPerNet（2,444,803 参数，全部可训练）；512 px 裁剪 → 32×32 logits → bilinear 上采样 512×512 与标签 CE；验证/测试用四个不重叠 512 窗口拼接。
- 配方：seed **17**，学习率 1e-3，AdamW wd 1e-4，有效 batch 8（micro 8 × accum 1），**40 epoch**，`warmup1-cosine` 的 cosine 周期按 **40 epoch** 重新开始；每 5 epoch 及最后 epoch 在 validation 上评估，按 validation mIoU 选 best checkpoint，test 只在选出的 checkpoint 上评一次。
- **不**从 20 epoch 的 `best_checkpoint.pt` 续训：头重新随机初始化，避免把 20 epoch 的 cosine 末端与 40 epoch 的调度混在一起；也不使用任何 20 epoch 结果调参。
- 新协议 `aef_t16_only_upernet_e40`，诊断轨道 `HA40`（`panel: diagnostic`），不进 headline / scorecard / Pareto / D1 / Portal 主表。
- 运行位置：**RTX 5090**（当前空闲），run id `aef_annual_2024-T16-aef_t16_only_upernet_e40-train-17`，tag `host=nvidia-geforce-rtx-5090`，`aef_year=2024`，`aef_grid=fixed64`，`epochs_budget=40`。成本预估：20 epoch 实测 11.6 min（峰值显存 190 MB），40 epoch 含 8 次验证预计约 **20–25 min**。

## 读数与判定

- 主读数：validation 曲线（每 5 epoch）、best epoch、test `mean_iou` / 前景 / 内丘 / 张北（对照 20 epoch seed17 test 0.6883、val 0.7038；以及 5090 同机 seed17 冻结 LIM B0 0.7106、冻结 LIM+AEF AdaLN 0.7232 的量级）。
- 诊断判定（单 seed 探针，不设正式晋级门）：
  - 若 40 epoch 的 test 相对 20 epoch 提升 **≥ +0.50 pt**（或 validation 仍在明显上升且各区域一致改善），说明 20 epoch 训练不足，再预声明补 seed42/73（或更长预算）做三 seed 复验；
  - 若 test 提升 **< +0.20 pt** 或 validation 已平台，则判定 20 epoch 对该头已足够，不另开正式 e40 轨；
  - 若 validation 升而 test 不升，仍按 test 为准，记录为“延长预算只抬高验证集”，不改用更长训练。
- 结果只作 AEF-only 直接头的预算敏感性诊断；不改变 4090 主表或 T16 其他档位的配方。
