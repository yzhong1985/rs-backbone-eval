# EO-DINO MSI 全量微调（FT）预声明 — 2026-12-28

> 状态：运行前预声明（探索性诊断，seed17 单种子）。在冻结探针 T8/T13/T11P
> 之后，按用户指令接入 EO-DINO（`~/rs_models/EO-DINO_extracted`）的全量微调
> 档，用来和同任务既有主干的全量微调/冻结基线比较。三个任务保持原输入、
> 归一化、标签与评测口径不变，只把主干从冻结改为端到端微调。

## 共同设置

- 模型：`eodino_vitl16`（EO-DINO ViT-L/16，24 blocks，1024-d，patch 16），
  权重由 `EODINO_CHECKPOINT` 外置引用；vendored `EODINOModel.py` 保持上游原样
  （sha256 `cf90065a…`），梯度检查点通过 worker 侧
  `eodino_worker/hierarchical.py` 对每个 ViT block 包装 `torch.utils.checkpoint`
  （`use_reentrant=False`），输出与 `EODINO.return_hierarchical=True` 完全一致。
- 解冻范围：**全部 ViT-L blocks + LayerScale/norm + MSI 动态波长输入头 +
  任务头**；不使用末 k 块/只训头等折中。`train_backbone=true`、
  `train_head=true`、`train_input_adapter=false`。
- 优化：AdamW，weight_decay 1e-4，bf16 autocast（仅 CUDA；CPU 为 fp32），
  fp32 master weights，无 GradScaler；backbone 与 head 分参数组学习率。
- 有效 batch 与冻结档保持一致；显存不足时只允许 micro-batch × 梯度累积
  保持同一有效 batch（`EODINO_WORKER_BATCH_SIZE`/`EODINO_WORKER_MICRO_BATCH`
  与 `EODINO_WORKER_GRAD_ACCUM`），并在 tags 记录 micro/grad_accum/effective。
- 选模：T8/T13 在 validation 上选 `mean_iou` 最高的 epoch，保存**完整模型**
  （`checkpoint_scope=full_model`，含 backbone + MSI 头 + 任务头），test 只评
  一次；T11P 沿用 matched-pair raw 探针的最后一 epoch 读出，不做按验证集
  选 epoch，保存完整模型 `model.pt`。不实现续训。
- 轨道：新增 `EODT8F` / `EODW0F` / `EODB6F`（均列入 `DIAGNOSTIC_TRACKS`），
  不进 headline / scorecard / Pareto / D1 / Portal 主表；单 seed 诊断，不直接
  推出架构排名。

## T8（Five-Billion-Pixels / GF-2 四波段）

- 协议：`configs/protocols/eodino_t8_msi_ft.yaml`
  - `regime: full_finetune`、`train_backbone: true`、`train_head: true`、
    `panel: diagnostic`、`seeds: [17]`；
  - `epochs: 50`、`lr_schedule: warmup1-cosine`、`learning_rate: 0.001`
    （head）、`backbone_learning_rate: 0.00005`；对齐 `lim_t8_finetune_cos`
    的 50 epoch / warmup1-cosine / head 1e-3 / backbone 5e-5 配方；
  - 有效 batch 2（默认 micro 2 × accum 1）；默认不开启逐 block 梯度检查点
    （224 px 只有 14×14 token；若 smoke 显存不足可设
    `EODINO_WORKER_GRAD_CHECKPOINT=1`，tag 记录实际选择）。
- 输入/标签/划分/预处理：与 `eodino_t8_msi_frozen` 完全一致（GF-2 16-bit
  四波段 B/G/R/NIR，波长 480/560/660/830 nm 走 MSI head；train-scene
  20 景每通道 mean/std；label 0 -> ignore，1..24 保留；train 32 chips/scene/
  epoch、validation 12 景×64 固定 draw、test 30 景全网格 28,800 chips）。
- 选模与 checkpoint：每 `validation_every()`（默认 5）在 validation 上算
  25 类 mIoU，保存/恢复完整模型 best；50 epoch 后 test 只评一次；
  `best_checkpoint.pt` 为完整模型权重。
- 固定 manifest：
  `/geodata/rs-eval/data/manifests/T8/56bfce995f768c80ab600bf3bff95b9b48cd6f650baf1674d7e8235a154b4c85.jsonl`。
- 对照参考：LIM `lim_t8_finetune_cos` 3 seed 均值 test mIoU ~0.5965（同任务
  全量微调）；EO-DINO 冻结 seed17 0.4579。注意 LIM 有 4 波段扩展输入与
  UPerNet/LiteSpatialHead 差异，只作同任务诊断参照。

## T13（WHU-OPT-SAR 光学四波段，512 px）

- 协议：`configs/protocols/eodino_t13_msi_ft.yaml`
  - `epochs: 20`、`lr_schedule: warmup1-cosine`、`learning_rate: 0.001`
    （head）、`backbone_learning_rate: 0.00005`；对齐 `whu_b0` /
    `whu_ft_b0_4band` 的 20 epoch / warmup1-cosine / 有效 batch 8 配方；
  - 有效 batch 8，默认 micro 2 × 梯度累积 4（`EODINO_WORKER_MICRO_BATCH=2`
    为 FT 默认，`EODINO_WORKER_GRAD_ACCUM=4`）；默认开启逐 ViT block
    梯度检查点（512 px -> 32×32 token，24 层激活），可用
    `EODINO_WORKER_GRAD_CHECKPOINT=0` 关闭但 24 GB 卡上不建议。
- 输入/标签/评测：与 `eodino_t13_msi_frozen` 一致（512×512 uint8
  R/G/B/NIR -> 波长 660/560/480/830 nm；train-fold 有标签像元 z-score；
  背景 0 ignore 且评测置 -inf，mIoU 统计 1..7 类；h/v 翻转同步）。
- 选模与 checkpoint：每 5 epoch 在 validation 8 幅图算 mIoU，保存/恢复完整
  模型 best；20 epoch 后 test 20 幅图评估一次；`best_checkpoint.pt` 为完整
  模型权重。
- 固定 manifest：
  `/geodata/rs-eval/data/manifests/T13/93483483b9a7f8b29ad8896010eebe3b7963a78dd240c4512389a1b7fdfce91e.jsonl`。
- 对照参考：LIM `whu_b0` 冻结 3 seed 均值 0.5257（seed17 0.5265）；
  LIM `whu_ft_b0_4band` 全量微调 seed17 test 0.5723（既有 run
  `lim_mit_huge-T13-whu_ft_b0_4band-evaluate-17`）；EO-DINO 冻结 seed17
  0.5009。不同主干、不同输入适配，只作同任务参照。

## T11P（PASTIS-HD 六波段，4 帧，128 px）

- 协议：`configs/protocols/eodino_t11p_msi6_ft.yaml`
  - `epochs: 8`、常学习率（无 scheduler）、`learning_rate: 0.003`（head）、
    `backbone_learning_rate: 0.0001`；对齐 `clay_s2six_ft_last4` /
    `prithvi_t11p_ft_last4` 的 8 epoch / 3e-3 / 1e-4 配方；
  - 有效 batch 2 patches（每步 2×4=8 帧 128×128；默认 micro 2 × accum 1）；
    默认不开启逐 block 梯度检查点（8×8 token，显存小；可设
    `EODINO_WORKER_GRAD_CHECKPOINT=1`）。
- 输入/标签/评测：与 `eodino_t11p_msi6_frozen` 相同，manifest 必须使用
  pinned 日期帧清单（旧清单被 audit 拒绝）；PASTIS 原始 S2 六波段
  B02/B03/B04/B8A/B11/B12，4 个 2019 帧，train-split 40 patch mean/std；
  时间维取 token 均值后接 1×1 conv 头；void 19 ignore。
- 训练/保存：`randperm`（seed=1000×seed+epoch）重排训练 patch；8 epoch 后
  在同一完整模型上评估 validation 与 test 各一次（不按验证集选 epoch）；
  保存 `model.pt`（`checkpoint_scope=full_model`）。
- 固定 manifest：
  `/geodata/rs-eval/data/manifests/T11P/f5d10bed84e176e4f20e3b4a847683b8337493e9b0b15ae0869d637ad6d0f651.jsonl`。
- 对照参考：T11P matched-pair 的 Clay / Prithvi / AnySat 冻结与 FT 读出
  （`clay_s2six_probe_raw`、`prithvi_t11p_probe_raw`、`*_ft_last4` 等；注意
  AnySat 预训练含 PASTIS-HD、各模型 block 预算/头不同，只作同任务诊断参照）；
  EO-DINO 冻结 seed17 0.1681。

## Smoke 判据（正式前必须先跑）

- 运行位置：RTX 4090，固定 4090 host；部署 commit 干净（`git_commit` 无
  `-dirty`）；`RS_EVAL_MANIFEST` 固定到上面的 manifest。
- T8 smoke：`eodino_t8_msi_ft`，`EODINO_WORKER_LIMIT_BATCHES=4`、
  `EODINO_WORKER_EVAL_LIMIT=8`、`EODINO_WORKER_BATCH_SIZE=2`、
  `EODINO_WORKER_EVAL_BATCH=4`、`EODINO_WORKER_NUM_WORKERS=0`，run id 带
  `-smoke` 后缀。
- T13 smoke：`eodino_t13_msi_ft`，`EODINO_WORKER_LIMIT_BATCHES=8`、
  `EODINO_WORKER_EVAL_SHEETS=1`、`EODINO_WORKER_MICRO_BATCH=2`、
  `EODINO_WORKER_GRAD_ACCUM=4`、`EODINO_WORKER_NUM_WORKERS=0`，run id 带
  `-smoke` 后缀。
- T11P smoke：`eodino_t11p_msi6_ft`，`EODINO_WORKER_LIMIT_BATCHES=2`、
  `EODINO_WORKER_EVAL_LIMIT=16`、`EODINO_WORKER_TRAIN_LIMIT=16`、
  `EODINO_WORKER_BATCH_SIZE=2`，run id 带 `-smoke` 后缀。
- 通过条件（三项全部）：
  1. `status=completed`，notes 含 `[SMOKE]`，loss/validation/test 有限，
     无 OOM/NaN/异常；
  2. tags 含 `backbone_frozen=False`、`backbone_learning_rate` 期望值、
     `gradient_checkpointing`、`trainable_parameters_backbone > 0`、
     `checkpoint_scope=full_model`、`checkpoint_identity=upstream_pretrained`、
     正确 `bands`/`wavelengths_nm`/归一化/固定 manifest SHA；
  3. checkpoint 产物可读且 `state_dict` 含 backbone（`backbone.*`）与
     任务头键，`checkpoint_scope=full_model`；smoke 数值不用于排名。
- smoke 失败时修复代码/显存配置后重跑新 run id（不覆盖旧 run）；smoke
  checkpoint 不得续成正式预算。

## 正式运行与读数

- 队列串行在 4090 上运行 seed17（单卡单任务，队列持 GPU 锁）；顺序
  T8 → T13 → T11P，固定 manifest；run id：
  - `eodino_vitl16-T8-eodino_t8_msi_ft-train-17`
  - `eodino_vitl16-T13-eodino_t13_msi_ft-train-17`
  - `eodino_vitl16-T11P-eodino_t11p_msi6_ft-train-17`
- 主读数：各任务既有 test `mean_iou`（T8 25 列历史口径；T13 7 前景类；
  T11P 20 类含背景、void 19 ignore），同时记录 validation mIoU、selected
  epoch、macro F1、逐类 IoU、wall time、peak GPU memory。对照只作同任务
  诊断参考（不同主干/输入/头/预算），单 seed 不作架构排名；若 seed17 工程
  稳定且相对冻结档有明确方向，再单独预声明 seed42/73 复验。

## 运行记录与修订（2026-12-28）

- 正式 seed17：T8 `completed`（test mIoU 0.5970，87.0 min）；T11P `completed`
  （test mIoU 0.2636，5.0 min）。
- T13 首次正式 run `eodino_vitl16-T13-eodino_t13_msi_ft-train-17` 在 epoch 11
  报 `non-finite training loss` 失败（保留 failed 记录，无 checkpoint）。核对
  train manifest 10,800 个 tile 中有 38 个全背景窗口，micro batch 2 可能两个
  tile 都是纯背景；T13 的 `CrossEntropyLoss(ignore_index=0)` 在全 ignore 目标
  上返回 NaN。修复：训练循环跳过全 ignore micro-batch（与 T8 做法一致），
  配方/协议不变；用新 run id `-v2` 重跑 T13，旧 failed run 不覆盖。


## 复审失效标注（2026-12-29）

- `cf7dfa2` 把 T13 全量微调默认的 2×4 梯度累积从“各微批 mean 等权相加”改为
  “窗口 sum / 窗口有效像素”，后续又修正了全背景微批的窗口计数语义；因此 T13 FT
  旧 run `eodino_vitl16-T13-eodino_t13_msi_ft-train-17-v2` 的 **0.5464 / val 0.5943**
  以及对比表中的 +4.55 pp 均为修复前 stale 记录，待新 run id 重跑后替换。T8 FT 与
  T11P FT 默认 accumulation=1，不受该修复影响；T13 冻结档（micro 8）也不受影响。
