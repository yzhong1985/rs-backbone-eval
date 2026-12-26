# T8 EO-DINO MSI 冻结探针预声明 — 2026-12-26

> 状态：运行前预声明（探索性诊断）。这是 EO-DINO（`~/rs_models/EO-DINO_extracted`）
> 接入仓库后的第一个任务：先在 T8（Five-Billion-Pixels / GF-2）上做冻结 MSI
> 四波段探针，不同时铺其它任务。

## 模型与输入口径

- 模型：`eodino_vitl16`（EO-DINO ViT-L/16，24 blocks，1024-d，patch 16）。
  模型代码 vendored 为 `workers/eodino/src/eodino_worker/EODINOModel.py`
  （sha256 `cf90065a...`），1.2 GB 权重 `eodino_vitl16.pt` 通过
  `EODINO_CHECKPOINT` 外置引用，不入库。
- checkpoint 是 bare `vit.*` state dict（404 keys）；`build_eodino(...,
  state_key=None, strict=True)` 加载，记录在 `model_checkpoint_sha256`
  （归为上游权重 identity，不当 run 产物）。
- **输入选择**：GF-2 16-bit 四波段（B, G, R, NIR，4 m，`Image_16bit_BGRNir`），
  走 EO-DINO 的动态波长 **MSI** patchify head（`force_msi` 不需要，因为
  4 通道；波长 480/560/660/830 nm）；不使用 RGB 3-band head，也不合成 SWIR。
- **归一化选择**：原始 GF-2 16-bit DN（典型 0–800）没有辐射定标/反射率
  元数据，不能直接套 S2 L2A 的 reflectance DN mean/std（S2 均值约
  1500–3200，会把 GF-2 压到 −4σ 量级）。本协议沿用其它 T8 冻结探针的
  train-scene per-channel mean/std（固定 draw：每景 4 chip、前 20 景、
  `VALIDATION_DRAW_SEED=20261026`），逐通道标准化后送入 MSI head。明确
  **不**做 S2 DN 重映射；这是需要随结果记录的 domain gap。
- 主干冻结：`return_hierarchical=True` 取 layers 4/11/17/23（1024-d），
  在 token 维拼接为 4096-d，stride 16（224 chip -> 14×14 token 网格）。
- 分割头：共享 `LiteSpatialHead(4096, 25)`（1x1 投影 + 两层 3x3 残差 +
  1x1 分类）；14×14 logits 双线性上采样到 224×224；CE `ignore_index=-1`。
  这是冻结主干 + 新头的 B2 式探针，不是全量微调。
- 标签与计分：FBP 24 类 + unlabeled；label 0 -> ignore(-1)，1..24 保留；
  沿用 T8 历史 25 列混淆 mIoU（`multiclass_metrics`，按已出现类别宏平均，
  含预测出的 ignore/0 列）。GID-5 不在此次范围。

## 协议与预算

- 新增 `configs/protocols/eodino_t8_msi_frozen.yaml`：
  `regime: frozen_probe`、`train_backbone: false`、`train_head: true`、
  `panel: diagnostic`、`seeds: [17]`、`learning_rate: 0.001`、`epochs: 50`、
  `workers: [eodino]`、`models: [eodino_vitl16]`、`tasks: [T8]`。
- 数据/抽样/评估：与其它 T8 冻结探针共享 `gf2_chips` 协议（GF-2 原始 TIFF
  为无压缩 YXS uint16 + 1 行 strip；worker 用 `tifffile.memmap` 按窗口切片，
  与 rasterio 读出的字节/波段序一致，仅避免整条 7300 列 strip 的 I/O 放大，
  记录 tag `chip_reader`；布局不符时回退 rasterio）——
  train 每 epoch 每景抽 32 chip（108 景 = 3456 chip/epoch）；validation
  12 景 × 64 chip 固定 draw；test 30 景全网格（28,800 chip）。有效 batch
  2，AdamW lr=1e-3、weight_decay=1e-4，常数学习率（无 scheduler）。
- 每个训练 epoch 后按 `validation_every()`（默认 5）在固定 validation
  上算 25 类 mIoU，只保存/恢复 `LiteSpatialHead` 的 best head state；训练
  50 epoch 后恢复 best head，test 只评一次。`best_checkpoint.pt` 只存
  head（`checkpoint_scope=head_only_frozen_backbone`），主干由外置权重
  重建。
- 轨道：`EODT8`（`DIAGNOSTIC_TRACKS`），不进 headline / scorecard /
  Pareto / D1 / Portal 主表。

## smoke 判据（先跑）

- 4090，协议同 `eodino_t8_msi_frozen`，设
  `EODINO_WORKER_LIMIT_BATCHES=4`、`EODINO_WORKER_EVAL_LIMIT=8`、
  `EODINO_WORKER_BATCH_SIZE=2`、`EODINO_WORKER_EVAL_BATCH=4`、
  `EODINO_WORKER_NUM_WORKERS=0`；run id 带 `-smoke` 后缀。
- 通过条件：`status=completed`、notes 含 `[SMOKE]`、tags 含预期
  `eodino_head=msi_dynamic_patchify` / `bands` / `wavelengths_nm` /
  `normalization` / `checkpoint_identity=upstream_pretrained`，
  loss/validation/test 有限且无 OOM/异常，`best_checkpoint.pt` 可读。
- smoke 数值只用于工程验证，不用于排名；通过后再跑 seed17 50 epoch 正式
  诊断。

## 正式运行与读数

- 运行位置：**RTX 4090**（当前空闲；权重与数据均在本机），run id
  `eodino_vitl16-T8-eodino_t8_msi_frozen-train-17`，固定 manifest
  `56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl`，
  `RS_EVAL_MANIFEST` 固定；tag 记 host、torch、归一化统计量、head 参数数。
- 主读数：test mean_iou（24 类 + ignore 列的 T8 历史口径），同时记录
  validation mIoU、selected epoch、macro F1 与逐类 IoU。参照只作同任务
  诊断对照：Clay/Prithvi 冻结基线与 LIM 冻结/GID5 等（注意头、输入波段、
  归一化、训练预算不同，不能直接排名或推出架构结论；本模型单 seed 先
  筛查）。
- 判定：本次只作为 EO-DINO 能否在 T8 上跑通并给出可用信号的首个探针；
  若 seed17 test 不显著低于简单基线且工程稳定，再预声明 seed42/73 与
  其它任务；不把单 seed 当正式结论，不进入主表。
