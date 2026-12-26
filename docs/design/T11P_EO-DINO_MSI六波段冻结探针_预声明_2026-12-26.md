# T11P EO-DINO MSI 六波段冻结探针预声明 — 2026-12-26

> 状态：运行前预声明（探索性诊断）。
> 审查修订（2026-12-26 第 5 轮）：旧 manifest `3155a8c5…jsonl` 缺少日期 pin 且无法证明未入选日期未改动，已核对全部 2,433 行的 sidecar 日期与 S2 stack 帧数（train 1,455 / validation 482 / test 496）后生成并固定新版清单 `f5d10bed84e176e4f20e3b4a847683b8337493e9b0b15ae0869d637ad6d0f651.jsonl`（仅新增 `frame_indices` 与 `dates_s2_sha256` 两个 aux 字段）。旧清单一律被 audit 拒绝；正式运行请显式 `RS_EVAL_MANIFEST` 指向新清单。
按用户指定顺序，在 T13（WHU-OPT-SAR）
> 之后接入的 PASTIS-HD 对比：T11P 六波段 matched pair，与现有 Clay / Prithvi /
> AnySat 的 `*_t11p_probe_raw` 冻结探针（8 epoch、lr 3e-3、seed 17/42/73）
> 对齐输入与读出定义；首轮先跑 seed17 诊断。

## 模型与输入口径

- 模型：`eodino_vitl16`（EO-DINO ViT-L/16），checkpoint 同 T8/T13，通过
  `EODINO_CHECKPOINT` 外置引用。
- 数据：T11P manifest `3155a8c5...jsonl`（2,433 patch：train 1,455 /
  validation 482 / test 496，Patch 即 group），PASTIS-HD 原始 S2 栈
  `S2_<patch>.npy`（43 dates × 10 bands × 128×128 int16）取列 0/1/2/7/8/9 =
  B02/B03/B04/B8A/B11/B12，按 sidecar `dates_source` 的 `dates_s2` 调用
  `select_2019_frames(dates, 4)` 取 4 个 2019 时相（与其它 T11P worker 共用
  同一规则，不用 2018 帧、不用 11–12 月缺失月份）。
- 归一化：沿用 T11P 参照，在固定 40 个 train patch 抽样（seed 17）上统计
  原始 DN 的逐波段 mean/std，6 波段统一标准化；统计量写入 run tags。
- 时间聚合：EO-DINO 是单帧 ViT；4 个时相各自过冻结主干（layers 4/11/17/23
  -> 1024 维拼接 4096 维，stride 16，128 px -> **8×8 token**，token 间距
  160 m），在 token 空间对 4 帧取平均，再过共享 1×1 conv 头
  `4096 -> 128 -> 20`（GroupNorm+GELU），logits 双线性上采样到 128×128。
  不把 token 上采样当成 10 m 观测；与 Clay/Prithvi/AnySat 的 temporal-mean
  raw 探针保持同一读出定义。
- 标签：`TARGET_<patch>.npy` 第 0 通道，0..18 类别保留，void 19 忽略。

## 协议与预算

- 新增 `configs/protocols/eodino_t11p_msi6_frozen.yaml`：
  `regime: frozen_probe`、`train_backbone: false`、`train_head: true`、
  `panel: diagnostic`、`seeds: [17]`、`learning_rate: 0.003`、`epochs: 8`、
  `workers: [eodino]`、`models: [eodino_vitl16]`、`tasks: [T11P]`；常学习率
  （无 scheduler）。
- 训练：batch 2 patch（每步 2×4=8 帧 128×128），AdamW weight_decay 1e-4，
  每 epoch 用 `randperm`（seed=1000×seed+epoch）重排 train patch；仅训练头；
  8 epoch 后在同一 checkpoint 上评估 validation 与 test 一次（与现有
  T11P raw 探针一致，不按验证集选 epoch）。
- 轨道：`EODB6R`（`DIAGNOSTIC_TRACKS`），不进 headline / scorecard /
  Pareto / D1 / Portal 主表。
- Smoke：`EODINO_WORKER_LIMIT_BATCHES=2`、`EODINO_WORKER_EVAL_LIMIT=16`、
  `EODINO_WORKER_TRAIN_LIMIT=16`、`EODINO_WORKER_BATCH_SIZE=2`，run id 带
  `-smoke`；notes `[SMOKE]`；检查完成、无 NaN/OOM、head checkpoint 可读。

## 正式读数与对照

- 主读数：test mIoU（20 类中已出现类集，含背景类 0，void 19 忽略），同时
  记录 validation mIoU、macro F1、逐类 IoU。seed17 诊断 run id
  `eodino_vitl16-T11P-eodino_t11p_msi6_frozen-train-17`。
- 既有对照：T11P matched pair 的 Clay / Prithvi / AnySat `*_t11p_probe_raw`
  （8 epoch，冻结主干，1×1 conv 头；见 `docs/reports/T11_完整结果_2026-12-14.md`
  与 `本周实验总结_2026-11-16_2026-11-20.md`）；注意各模型 token 网格/读出
  容量不同、AnySat 预训练含 PASTIS-HD，单 seed 诊断不构成架构排名；若 seed17
  有信号再预声明 seed42/73。
- 口径提醒：T11P 使用 PASTIS-HD 官方 Fold 1–3/4/5 划分（train/test 存在已知
  组重叠）；本模型只使用原始 S2 六波段，不读取 AEF/OlmoEarth 预计算特征。
