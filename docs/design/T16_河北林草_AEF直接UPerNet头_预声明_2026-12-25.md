# T16 河北林草 AEF-only 直接 UPerNet 头预声明 — 2026-12-25

> 状态：运行前预声明（诊断，RTX 5090）。目的：新增一条 **只输入 AEF 2024 年度嵌入、不加载 LIM、不使用 RGB** 的直接输入分类头档位，测量 AEF 自身在 T16 三类（背景/乔木/灌木）上的可读水平，作为 AEF 内容贡献与 LIM+AEF 互补性的边界参照。

## 固定条件

- 任务/数据：T16 河北林草，manifest 固定
  `4f57240654542020051eb4254a6fe4e426e9e45f6f15b55c2fe69bda46fc51ed.jsonl`
  （6009 train / 1234 val / 1339 test）；沿用 6×6 瓦片空间块划分。
- AEF 输入：`data_root/derived/t16-aef2024/` 的固定 64×64 网格缓存；summary 记录 8582 块、`valid_share` 全 1.0、源 COG 7 个。训练/验证/测试前照常执行 `validate_aef_summary` 与逐块 `preflight_aef_grids`。
- 解码：`decode_aef`（`sign(q)*(|q|/127.5)^2`，无效格置零）；不再做 ImageNet RGB 归一化。按当前缓存实际 `valid_share=1.0`，无效格不会出现；若未来缓存有无效格，按零特征处理且标签像素全参与 loss/mIoU。
- 不使用 RGB 影像、不加载任何 LIM/预训练 checkpoint；模型配置为 `configs/models/aef_annual_2024.yaml`（worker_id `lim`，复用已装 torch/rasterio 的 lim worker 环境）。

## 头结构（UPerNet）

- 一个共享的 `rs_backbone_eval.heads.UPerNetHead([64], num_classes=3, fpn_dim=256)` 直接在 AEF 64 通道网格上工作：lateral 1×1 (64→256) + smooth 3×3 + PPM (bins 1/2/3/6) + fuse + 1×1 classifier；**2,444,803** 参数，全部可训练。
- 输入 512 px 训练裁剪对应 AEF 32×32 网格；UPerNet 在该网格输出 32×32 logits，再 **bilinear 上采样到 512×512** 与标签计算 CE（`ignore_index=255`，T16 标签全 0/1/2）。
- 验证/测试使用与 T16 其他档位完全相同的 4 个不重叠 512 窗口：每窗口取 AEF 32×32 子网格 → logits → bilinear 上采样 512×512 → 拼接 1024×1024 → argmax → 混淆矩阵；同时记录总体、前景、内丘、张北 mIoU。

## 协议、轨道与配方

- 新增 model `aef_annual_2024`：`AEF Annual Embedding (2024, T16 direct probe)`；无外部权重，run 的 `model_checkpoint_sha256` 记录校验后的 AEF 输入稳定标识（`year`/`grid_mode`/`aef_size`/`source_cog_ids`/`tiles` 的规范 JSON SHA-256；不含提取耗时等记账字段，tag 注明 `checkpoint_identity=aef2024_input_identity` 与 `aef_input_sha256`；review 2026-12-26 P2 修正）。
- 新增 protocol `aef_t16_only_upernet`：
  - `regime: frozen_probe`，`train_backbone: false`，`train_head: true`，`train_input_adapter: false`；
  - `aef_year: 2024`，`aef_grid: fixed64`（本档只支持固定 64 格；native10m 另议）；
  - `seeds: [17]`，`epochs: 20`，`learning_rate: 0.001`，`warmup1-cosine`，有效 batch 8（micro 8 × accum 1），AdamW wd 1e-4；
  - 数据增强：随机 512 px 裁剪（16 px 网格对齐）+ 水平/垂直翻转，标签与 AEF 同步翻转；不读取 RGB；
  - 每 5 epoch 及最后 epoch 在 validation 上评估，按 validation mIoU 选 best checkpoint；test 只在选出的 checkpoint 上评一次。
- 新诊断轨道 `HA`（TRACK_NAMES: 河北林草 AEF 2024 直接输入 + UPerNet 头，T16 AEF-only，无 LIM/RGB，诊断）；`panel: diagnostic`，不进入 headline / scorecard / Pareto / D1 / Portal 主表。
- 运行位置与 run id：**RTX 5090**（当前空闲；不占用 4090 的 FT residual/concat 队列），run id
  `aef_annual_2024-T16-aef_t16_only_upernet-train-17`，tag 记录 `host=nvidia-geforce-rtx-5090`、`aef_year=2024`、`aef_grid=fixed64`、`deploy_inputs=AEF only (no RGB, no LIM)`。先在 5090 smoke 校验前向/评测，再跑正式 20 epoch；结果不与 4090 结果混算。

## 读数与判定

- 主读数：test `mean_iou`（3 类，含背景）、前景 mIoU（乔木+灌木）、内丘/张北分区 mIoU，另记录 validation 曲线、best epoch、参数量与壁钟时间。
- 参照（仅作量级阅读，不混 cell）：
  - 5090 同机 seed17：冻结 LIM B0 `0.7106`、冻结 LIM+AEF AdaLN `0.7232`（历史消融 run；另有原生 10m AEF seed17 `0.7227`）。
  - 4090 三 seed 主结果：冻结 B0 `0.7087`、冻结 +AEF `0.7224`、FT +AEF `0.7295`。
- 本档为能力边界诊断，不设正式晋级门：若 AEF-only 明显低于 LIM B0，说明 AEF 主要提供粗先验、精细边界仍依赖高分辨率 RGB；若接近/超过，说明年度嵌入本身在该三类任务上已携带大量可分信息，应重新审视 AEF 注入的必要性。是否补 seed 42/73 以后续预声明为准。
- 成本预估：头仅 2.44M 参数、输入 64/32 网格，单 epoch 主要开销为读取 AEF/标签与缓存解压；预计 20 epoch 约为分钟级到十余分钟级（以实际 wall time 为准），显存占用远低于 LIM 档。
