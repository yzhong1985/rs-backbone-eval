# M2Caps 重实现（T13 WHU-OPT-SAR，RGB + SAR）

状态：模型前向、数据读取和损失/指标已有 CPU 测试。训练循环和显存实测尚未完成。
没有接入 registry、configs 或 dispatch，也没有任何正式 run。

论文：Zhang et al., M2Caps, IJDE 2025，https://doi.org/10.1080/17538947.2024.2447347
论文没有公开训练代码，以下模块按论文正文和实施方案实现。

## 结构

| 模块 | 实现 | 位置 |
|---|---|---|
| 双编码器 | 两个 timm ResNeXt-50（`features_only`），输出 F1–F4，通道 256/512/1024/2048 | `model.py` |
| F4 交叉注意力 | RGB→SAR 与 SAR→RGB 两个 `MultiheadAttention`，8 头，输出逐元素相加，可学习位置嵌入 | `CrossFusion` |
| 胶囊路由 | F4 按通道切成 8 组，每组展平为一个向量（2048×16×16 时为 65,536 维）。2 轮：对输入组 softmax、加权和、squash、用 `u·v` 更新 logits | `CapsuleRouting` |
| 级联解码 | F3→F2→F1，每级先把同级 RGB 与 SAR 相加，再与上一级上采样结果拼接，进入残差块（512/256/128） | `M2Caps.forward` |
| 分割头 | Conv3×3-BN-ReLU → Dropout(0.1) → Conv1×1，输出 7 类 | `M2Caps.head` |

## 设计选择（论文或方案未规定）

- **BN 保留**：残差块和头都用 BatchNorm。微批 2 时统计不稳定，因此先用微批 4 测显存。不够时改 GroupNorm。
- **捷径分支带 BN**：方案只写了 1×1 投影，BN 是我加的。
- **SAR 复制为 3 通道**：单波段 SAR 复制三份，以便加载 ImageNet 的 stem。
- **路由在一个聚合胶囊上进行**：softmax 沿输入组（8 个）做，所以每轮都会改变加权。之前版本沿输出轴做 softmax 并对输出取平均，两轮结果完全相同，已修正。

## 输入尺寸契约

- `input_size` 必须是 32 的倍数，否则构造时报错。
- RGB 与 SAR 的尺寸必须都等于 `input_size`，否则前向报错。位置嵌入和 F4 网格都由它决定。

## 数据

- `sar_index.py` 与 `lim_worker/sar_index.py` 逐字相同。读取索引时校验 SHA-256 和文件身份。
- `data.py` 复制了 `lim_worker/t13_data.py` 中 RGB、标签和 SAR 的读取函数。SAR 配准平移为 `(2, -1)`，来自 lim 的弱证据估计。
- 标签：0 为忽略；1–7 映射为 0–6。

## 尚未做

- 加载 ImageNet 预训练权重（`download.py` 的 `*.bin` 过滤问题还需核对）。
- 训练循环：AdamW lr 8e-4、CE + 1.4 × Dice、按验证 mIoU 选模。
- 显存实测（微批 4，512 px，BF16）。
- 锁定配置在 2.9.1 的 lim 对齐环境中实跑。
