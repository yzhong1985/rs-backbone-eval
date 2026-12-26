# EO-DINO worker

独立 `uv` 环境，用于 `eodino_vitl16`（EO-DINO ViT-L/16）在仓库任务上的探针。
模型代码 `src/eodino_worker/EODINOModel.py` 原样取自用户提供的
`~/rs_models/EO-DINO_extracted/EODINOModel.py`（sha256
`cf90065a3d1d2b1c367cbda92fd069413d2edf63c8a943d598f620a36b6b1b57`）；
1.2 GB 权重 `eodino_vitl16.pt` 不入库，通过 `EODINO_CHECKPOINT` 指向。

当前已接：**T8（Five-Billion-Pixels / GF-2）冻结 MSI 四波段探针**。

- `probe`：校验 manifest、checkpoint、torch，用第一块 T8 train chip 做一次
  MSI 前向，落 `probe_report.json`。
- `train`：协议 `eodino_t8_msi_frozen`（frozen_probe，panel diagnostic，
  seed17，50 epoch，lr 1e-3，batch 2，warmup/constant 由协议决定，当前无
  schedule）。
- 输入：GF-2 16-bit B/G/R/NIR 四波段（4 m）；使用 EO-DINO 动态波长 **MSI**
  patchify head，波长 480/560/660/830 nm；按本 run 的 train-scene 每通道
  mean/std 标准化（与其它 T8 冻结探针一致），**不**把原始 16-bit DN 强行
  映射到 S2 reflectance DN；GF-2 无 SWIR、无采集日期。
- 主干冻结：`return_hierarchical=True` 取 layers 4/11/17/23，四层 1024-d
  在 token 维拼接为 4096-d，stride 16（224 chip -> 14×14 tokens）。
- 头：共享 `LiteSpatialHead(4096, 25)`，14×14 logits 双线性上采样到 224；
  label 0 -> ignore(-1)，1..24 保留；沿用 T8 历史 25 列混淆 mIoU 口径。
- 数据：共享 `rs_backbone_eval.gf2_chips` 协议——train 每 epoch 每景抽 32
  chip，validation 每景固定抽 64 chip，test 全网格；validation 每 5 epoch
  选 best head，test 只评一次。GF-2 原图为无压缩 pixel-interleaved YXS
  uint16 + 1 行 strip，worker 用 `tifffile.memmap` 直接切 224×224×4 窗口
  （与 rasterio 窗口字节一致；布局不符时回退 rasterio），避免每 chip 读
  224 条 7300 列 strip（约 13 MB）导致 I/O 成为瓶颈。
- Smoke 环境变量（仅 smoke，notes 会带 `[SMOKE]`）：
  `EODINO_WORKER_LIMIT_BATCHES=4`、`EODINO_WORKER_EVAL_LIMIT=8`、
  `EODINO_WORKER_BATCH_SIZE=2`、`EODINO_WORKER_EVAL_BATCH=4`、
  `EODINO_WORKER_NUM_WORKERS=0`。
- 预声明与口径：`docs/design/T8_EO-DINO_MSI冻结探针_预声明_2026-12-26.md`。

复现/测试（CPU 单测不加载 1.2 GB 权重）：

```bash
uv run --project workers/eodino --with pytest python -m pytest tests/test_eodino_t8.py -q
```

其余任务（T16 RGB 3-band、T13 4-band、T9/T10 RGB 等）尚未接入；下一步按
数据可用性与头类型逐个声明协议，复用同一 worker 的 backbone/head 适配。
