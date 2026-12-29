"""Track x model x task summary for the Portal matrix and the Markdown report.

Tasks and models are discovered from the run records, so new tasks or models
appear without code changes. Tracks are fixed by the design (B0-B3).
"""

from __future__ import annotations

import contextlib
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from .contracts import RunRecord

PROTOCOL_TRACKS = {
    "prithvi_repo_config": "B0",
    "prithvi_paper_protocol": "B0",
    "full_finetune": "B1",
    "frozen_probe": "B2",
    "frozen_adapter": "B2",
    "frozen_adapter_two_stage": "B2S",
    "upernet_frozen": "B2U",
    "upernet_finetune": "B1U",
    "rotated_frozen": "B2D",
    "rotated_finetune": "B1D",
    "native_input": "B3",
    # T11 tracks are split by input budget and decoder. A single track holding
    # both a one-frame and a 20-frame protocol let ``_rank`` pick one by name,
    # so the matrix showed the weaker single-frame number and hid the 20-bin
    # result (review 2026-11-04 round 10). One protocol per track per model
    # keeps both visible and makes the cell unambiguous.
    "aef_probe_upernet": "BA",
    "aef_probe_mlp": "BAM",
    # AEF budget-extension diagnostic (seed 17, 20 epochs). Separate tracks so
    # the 8-epoch BA/BAM cells keep the pre-declared budget; the pair answers
    # whether the AEF-OlmoEarth gap is a budget artefact.
    "aef_probe_upernet_20ep": "BA20",
    "aef_probe_mlp_20ep": "BAM20",
    # T11O is a second annual-embedding product, not another AEF variant: its
    # own tracks keep the two products from sharing a cell (plan 2026-11-06,
    # section 5.5).
    "olmoearth_v13_probe_upernet": "BOE",
    "olmoearth_v13_probe_mlp": "BOEM",
    "olmoearth_v13_probe_upernet_20ep": "BOE20",
    "olmoearth_v13_probe_mlp_20ep": "BOEM20",
    "olmoearth_v13_probe_upernet_128": "BOE128",
    "olmoearth_v13_probe_mlp_128": "BOEM128",
    "olmoearth_v13_probe_upernet_128_20ep": "BOE12820",
    "olmoearth_v13_probe_mlp_128_20ep": "BOEM12820",
    "lim_s2_single": "BB1",
    "lim_s2_median": "BBM",
    "lim_s2_20bin": "BBT",
    "lim_s2_20bin_finetune": "BBF",
    "lim_s2_20bin_finetune_lr5e5": "BBFL",
    "lim_s2_20bin_finetune_lr1e5": "BBFL",
    "lim_s2_20bin_finetune_20ep_lr5e5": "BBF20",
    "olmoearth_s2_single": "BB1",
    "olmoearth_s2_20bin": "BBT",
    "clay_s2_single": "BB1",
    "clay_s2_20bin": "BBT",
    "anysat_s2_single": "BB1",
    "anysat_s2_20bin": "BBT",
    # RGB+NIR four-band student (T11D, handoff 2026-11-11). Each readout gets
    # its own track: a shared track would let ``_rank`` pick one variant by
    # name and hide the others (the T11 single/20-bin regression).
    "clay_rgbn_distill_a64": "BRD",
    "clay_rgbn_distill_o64": "BRD",
    "clay_rgbn_distill_o128": "BRD",
    # MSE-vs-cosine control (diagnostic); the probe readouts get their own
    # tracks so they are never ranked against the cosine projectors.
    "clay_rgbn_distill_a64_mse": "BRD",
    "clay_rgbn_distill_o64_mse": "BRD",
    "clay_rgbn_probe_a64_mse": "BRA64M",
    "clay_rgbn_probe_o64_mse": "BRO64M",
    "clay_rgbn_distill_a64_nce": "BRD",
    "clay_rgbn_distill_o64_nce": "BRD",
    "clay_rgbn_probe_a64_nce": "BRA64N",
    "clay_rgbn_probe_o64_nce": "BRO64N",
    "clay_rgbn_probe_rand64_nce": "BRNC",
    "clay_rgbn_probe_raw_zscore": "BRZS",
    "clay_rgbn_probe_o64_nce_e20": "BRO64N20",
    "clay_rgbn_probe_a64_nce_e20": "BRA64N20",
    "clay_rgbn_probe_raw_zscore_e20": "BRZS20",
    "clay_rgbn_probe_pca64_e20": "BRP20",
    "clay_rgbn_probe_raw": "BR0",
    "clay_rgbn_probe_pca64": "BRP",
    "clay_rgbn_probe_s64": "BRS64",
    "clay_rgbn_probe_s128": "BRS128",
    "clay_rgbn_probe_a64": "BRA64",
    "clay_rgbn_probe_o64": "BRO64",
    "clay_rgbn_probe_o128": "BRO128",
    # Backbone adaptation (B stage): same trainable modules and budget in both
    # arms, the second adds the teacher cosine on E (handoff 2026-11-11, P2).
    "clay_rgbn_ft_last4": "BRF",
    "clay_rgbn_ft_last4_distill": "BRFD",
    # Locked-recipe formal pair (seed 17/42/73 on a clean commit). The dev
    # protocols above stay diagnostic so their seed-17 runs never mix in.
    "clay_rgbn_ft_last4_v1": "BRF1",
    "clay_rgbn_ft_last4_distill_v1": "BRFD1",
    # Adaptation-depth ablations (diagnostic, never formal cells).
    "clay_rgbn_ft_last8": "BRF8",
    "clay_rgbn_ft_last8_distill": "BRFD8",
    "clay_rgbn_ft_last4_raw1024": "BRF1024",
    # Budget-sensitivity controls (diagnostic, never formal cells).
    "clay_rgbn_ft_last4_e80": "BRF80",
    "clay_rgbn_ft_last4_distill_e80": "BRFD80",
    "clay_rgbn_probe_raw_e20": "BR20",
    "clay_rgbn_probe_s64_e20": "BRS64E20",
    "clay_rgbn_probe_o64_e20": "BRO64E20",
    # 80-epoch readout-saturation controls (diagnostic).
    "clay_rgbn_probe_raw_zscore_e80": "BRZS80",
    "clay_rgbn_probe_o64_nce_e80": "BRO64N80",
    "clay_rgbn_probe_s64_e80": "BRS64E80",
    # FBP/T8 migration: frozen Clay + a new local head (handoff P2). The three
    # readouts stay separate so the distilled projectors are not averaged with
    # the raw-feature control.
    "clay_rgbn_t8_raw": "BRT",
    "clay_rgbn_t8_a64": "BRTA",
    "clay_rgbn_t8_oe128": "BRTE",
    # EO-DINO ViT-L/16 frozen MSI four-band probe on FBP/T8 (domain-out diagnostic).
    "eodino_t8_msi_frozen": "EODT8",
    # EO-DINO ViT-L/16 full fine-tune on the same T8 track (diagnostic, seed17 first).
    "eodino_t8_msi_ft": "EODT8F",
    # Six-band matched pair (T11P, 4 frames). Clay and Prithvi use the same
    # readouts and budget, one track each so neither is averaged across models.
    "clay_s2six_probe_raw": "B6R",
    "clay_s2six_probe_s128": "B6S",
    "clay_s2six_probe_o128": "B6O",
    "clay_s2six_ft_last4": "B6F",
    "clay_s2six_ft_last4_distill": "B6D",
    # Wide-head T11P arm: no 128-d projector in front of the label head.
    "clay_s2six_ft_last4_raw1024": "B6F1024",
    "clay_s2six_ft_last4_raw1024_distill": "B6D1024",
    "prithvi_t11p_ft_last4_raw1024": "B6F1024",
    "prithvi_t11p_ft_last4_raw1024_distill": "B6D1024",
    "prithvi_t11p_probe_raw": "B6R",
    "prithvi_t11p_probe_s128": "B6S",
    "prithvi_t11p_probe_o128": "B6O",
    "prithvi_t11p_ft_last4": "B6F",
    "prithvi_t11p_ft_last4_distill": "B6D",
    # AnySat is the third student on the same six-band readout. Its probes
    # share the B6R/B6S/B6O readout tracks (one model column each); its B stage
    # adapts 3 of 6 blocks, a different declared budget from the last-four-of-24
    # recipe, so it gets its own tracks instead of being averaged with B6F/B6D.
    "anysat_t11p_probe_raw": "B6R",
    "anysat_t11p_probe_s128": "B6S",
    "anysat_t11p_probe_o128": "B6O",
    # Diagnostic readout controls on the same six-band cache.
    "clay_s2six_probe_pca128": "B6P",
    "prithvi_t11p_probe_pca128": "B6P",
    "anysat_t11p_probe_pca128": "B6P",
    "clay_s2six_probe_o128_mse": "B6OM",
    "clay_s2six_probe_o128_nce": "B6ON",
    "prithvi_t11p_probe_o128_nce": "B6ON",
    "anysat_t11p_probe_o128_nce": "B6ON",
    "clay_s2six_probe_o128_nce_e20": "B6ON20",
    "prithvi_t11p_probe_o128_nce_e20": "B6ON20",
    "anysat_t11p_probe_o128_nce_e20": "B6ON20",
    "clay_s2six_probe_s128_e20": "B6S20",
    "prithvi_t11p_probe_s128_e20": "B6S20",
    "anysat_t11p_probe_s128_e20": "B6S20",
    "clay_s2six_probe_raw_zscore": "B6ZS",
    "prithvi_t11p_probe_raw_zscore": "B6ZS",
    "prithvi_t11p_probe_o128_mse": "B6OM",
    "anysat_t11p_probe_o128_mse": "B6OM",
    "anysat_t11p_ft_last3": "B6FA",
    "anysat_t11p_ft_last3_distill": "B6DA",
    # Wide-head pair: the 128-d projector is removed from the label path after
    # the T11D ablation showed a stable +0.03 at the same block budget. Kept on
    # its own tracks so it is never averaged with the 128-d B6FA/B6DA runs.
    "anysat_t11p_ft_last3_wide": "B6FAW",
    "anysat_t11p_ft_last3_wide_distill": "B6DAW",
    # F/E_teacher fusion diagnostic (handoff 2026-11-13). Four separate tracks:
    # none of the arms may be averaged into BRF1024 or a formal B cell.
    "clay_rgbn_fusion_o128_fit": "BRFXF",
    "clay_rgbn_fusion_raw": "BRFX",
    "clay_rgbn_fusion_rand_o128": "BRFXR",
    "clay_rgbn_fusion_teacher_o128": "BRFXT",
    # T13 WHU-OPT-SAR image-only arms: one track per arm (the LR sweep shares one).
    "whu_b0": "W0",
    "whu_b0_lr1e4": "W0L",
    "whu_b0_lr3e3": "W0L",
    # EO-DINO frozen MSI four-band probe on WHU-OPT-SAR (T13 B0 diagnostic).
    "eodino_t13_msi_frozen": "EODW0",
    # EO-DINO full fine-tune on the same WHU-OPT-SAR arm (diagnostic, seed17 first).
    "eodino_t13_msi_ft": "EODW0F",
    # EO-DINO frozen MSI six-band temporal-mean probe on PASTIS-HD (T11P diagnostic).
    "eodino_t11p_msi6_frozen": "EODB6R",
    # EO-DINO full fine-tune six-band temporal-mean probe (diagnostic, seed17 first).
    "eodino_t11p_msi6_ft": "EODB6F",
    # EO-DINO S2 20-bin T11 main-table track (ten bands + LTAE2d, diagnostic).
    "eodino_t11_s2_20bin_frozen": "EODT11S",
    "eodino_t11_s2_20bin_ft": "EODT11F",
    "whu_r": "WR",
    "whu_r_null_zero": "WRN0",
    "whu_r_null_shuffle": "WRNS",
    "whu_d": "WD",
    "whu_bcap": "WBC",
    "whu_p": "WP",
    # Full fine-tune pair (2x2 with the frozen whu_b0 / whu_r). Own tracks: never
    # averaged into the frozen W0 / WR cells, and never a dependency of D / Bcap / P.
    "whu_ft_b0": "WF0",
    "whu_ft_r": "WFR",
    # T14 SpaceNet 7 change baseline: its own track. It is not part of the
    # Prithvi-suite D1 (D1 only reads the B1/B2 tracks), so it never shares
    # a cell or a mean with the Prithvi tasks.
    "t14_b0": "change",
    "t14_b0_wce": "change",
    # T16 Hebei forestry (out-of-domain RGB diagnostic): frozen/FT x B0/AEF
    # arms, one track per arm. Never part of the Prithvi-suite D1.
    "lim_t16_frozen": "H0",
    "lim_t16_frozen_e40": "H0E",
    "lim_t16_frozen_aef": "HR",
    "lim_t16_finetune": "HF0",
    "lim_t16_finetune_aef": "HFR",
    # Seed-17 T16 LR sweeps (diagnostic; never headline/D1).
    "lim_t16_frozen_lr1e4": "H0L",
    "lim_t16_frozen_lr3e3": "H0L",
    "lim_t16_finetune_lr1e5": "HFL",
    "lim_t16_finetune_lr1e4": "HFL",
    "lim_t16_finetune_lr2e4": "HFL",
    # T16 frozen AEF injection/level ablations (diagnostic, one track per arm
    # so none is averaged with the main AdaLN-real-stage3+4 cell HR or each other).
    "lim_t16_frozen_aef_zero": "HRAZ",
    "lim_t16_frozen_aef_mlp": "HRM",
    "lim_t16_frozen_aef_mlp_zero": "HRMZ",
    "lim_t16_frozen_aef_s3": "HRS3",
    # T16 AEF injection-mechanism variants (gate / direct residual / concat),
    # frozen and full fine-tune, one diagnostic track per arm (smoke 2026-12-24).
    "lim_t16_frozen_aef_gate": "HRG",
    "lim_t16_frozen_aef_residual": "HRR",
    "lim_t16_frozen_aef_concat": "HRC",
    "lim_t16_finetune_aef_gate": "HFRG",
    "lim_t16_finetune_aef_residual": "HFRR",
    "lim_t16_finetune_aef_concat": "HFRC",
    # T16 AEF native ~10m realignment (diagnostic; seed17 first).
    "lim_t16_frozen_aef10m": "HR10",
    "lim_t16_finetune_aef10m": "HFR10",
    # T16 AEF-only direct UPerNet head (no LIM/RGB; diagnostic, seed17 first).
    "aef_t16_only_upernet": "HA",
    "aef_t16_only_upernet_e40": "HA40",
}
# Declared input budget of every T11 protocol. Two protocols with different
# budgets must never share a cell; ``build_matrix`` enforces this instead of
# silently ranking one above the other (review 2026-11-04 round 10).
PROTOCOL_INPUT_BUDGETS = {
    "lim_s2_single": "single",
    "lim_s2_median": "median",
    "lim_s2_20bin": "20bin",
    "lim_s2_20bin_finetune": "20bin",
    "lim_s2_20bin_finetune_lr5e5": "20bin",
    "lim_s2_20bin_finetune_lr1e5": "20bin",
    "lim_s2_20bin_finetune_20ep_lr5e5": "20bin",
    "olmoearth_s2_single": "single",
    "olmoearth_s2_20bin": "20bin",
    "clay_s2_single": "single",
    "clay_s2_20bin": "20bin",
    "anysat_s2_single": "single",
    "anysat_s2_20bin": "20bin",
}
BUDGET_TRACKS = {"single": "BB1", "median": "BBM", "20bin": "BBT"}
TRACK_NAMES = {
    "B0": "Prithvi 参考复现",
    "B1": "全量微调（主结果）",
    "B2": "冻结表征（辅助）",
    "B2S": "两阶段冻结（adapter 先学）",
    "B1U": "UPerNet 全量微调（iSAID）",
    "B2U": "UPerNet 冻结主干（iSAID）",
    "B1D": "Rotated FRCNN 全量微调（FAIR1M）",
    "B2D": "Rotated FRCNN 冻结主干（FAIR1M）",
    "B3": "原生输入（能力上限）",
    "BA": "AEF 预计算特征 + UPerNet 头（T11）",
    "BAM": "AEF 预计算特征 + MLP 头（T11）",
    "BA20": "AEF 特征 + UPerNet，20 epoch 预算扩展（T11，诊断）",
    "BAM20": "AEF 特征 + MLP，20 epoch 预算扩展（T11，诊断）",
    "BOE": "OlmoEarth v1.3 年度 embedding + UPerNet 头（T11O）",
    "BOEM": "OlmoEarth v1.3 年度 embedding + MLP 头（T11O）",
    "BOE20": "OlmoEarth v1.3 embedding + UPerNet，20 epoch 预算扩展（T11O，诊断）",
    "BOEM20": "OlmoEarth v1.3 embedding + MLP，20 epoch 预算扩展（T11O，诊断）",
    "BOE128": "OlmoEarth v1.3 128 维 embedding + UPerNet 头（T11O128）",
    "BOEM128": "OlmoEarth v1.3 128 维 embedding + MLP 头（T11O128）",
    "BOE12820": "OlmoEarth v1.3 128 维 + UPerNet，20 epoch 预算扩展（诊断）",
    "BOEM12820": "OlmoEarth v1.3 128 维 + MLP，20 epoch 预算扩展（诊断）",
    "BB1": "原始 S2 单景（T11）",
    "BBM": "原始 S2 逐像素中值合成（T11，历史观测）",
    "BBT": "原始 S2 20-bin 时序（T11，LTAE2d）",
    "B6R": "六波段 S2 原始 token 读出（T11P，Clay/Prithvi 匹配对）",
    "B6S": "六波段 S2 标签监督 E128 读出（T11P 匹配对）",
    "B6O": "六波段 S2 OlmoEarth128 蒸馏读出（T11P 匹配对）",
    "B6OM": "六波段 S2 OlmoEarth128 MSE 蒸馏读出（T11P，诊断）",
    "B6P": "六波段 S2 train-only PCA128 读出（T11P，诊断）",
    "B6ON": "六波段 S2 OlmoEarth128 对比学习蒸馏读出（T11P，诊断）",
    "BRNC": "四波段 S2 无教师对比学习读出（T11D，诊断）",
    "BRZS": "四波段 S2 原始 F z-score 读出（T11D，诊断）",
    "BRO64N20": "四波段 S2 OE64 对比学习读出 20 epoch（T11D，诊断）",
    "BRA64N20": "四波段 S2 AEF64 对比学习读出 20 epoch（T11D，诊断）",
    "B6ON20": "六波段 S2 OlmoEarth128 对比学习读出 20 epoch（T11P，诊断）",
    "B6S20": "六波段 S2 标签监督 E128 读出 20 epoch（T11P，诊断）",
    "B6ZS": "六波段 S2 原始 token z-score 读出（T11P，诊断）",
    "BRZS20": "四波段 S2 原始 F z-score 读出 20 epoch（T11D，诊断）",
    "BRP20": "四波段 S2 train-only PCA64 读出 20 epoch（T11D，诊断）",
    "B6F": "六波段 S2 末 4 块适配（T11P 匹配对，仅标签）",
    "B6D": "六波段 S2 末 4 块适配 + 教师（T11P 匹配对）",
    "B6FA": "六波段 S2 末 3/6 块适配（T11P，AnySat，仅标签）",
    "B6DA": "六波段 S2 末 3/6 块适配 + 教师（T11P，AnySat）",
    "B6FAW": "六波段 S2 末 3/6 块 + 宽头（T11P，AnySat，无 128 维投影器）",
    "B6DAW": "六波段 S2 末 3/6 块 + 宽头 + 教师（T11P，AnySat）",
    "B6F1024": "六波段 S2 末 4 块 + 1024 维宽头（T11P，Clay/Prithvi，无投影器）",
    "B6D1024": "六波段 S2 末 4 块 + 1024 维宽头 + 教师（T11P，Clay/Prithvi）",
    "BRF8": "四波段 S2 末 8 块适配（T11D，诊断）",
    "BRFD8": "四波段 S2 末 8 块适配 + 教师（T11D，诊断）",
    "BRF1024": "四波段 S2 末 4 块 + 1024 维头（T11D，诊断）",
    "BRF80": "四波段 S2 10% 标签末 4 块 80 epoch（T11D，诊断）",
    "BRFD80": "四波段 S2 10% 标签末 4 块 80 epoch + 教师（T11D，诊断）",
    "BRZS80": "四波段 S2 原始 z-score 80 epoch 读出（T11D，诊断）",
    "BRO64N80": "四波段 S2 OE64 NCE 80 epoch 读出（T11D，诊断）",
    "BRS64E80": "四波段 S2 S64 80 epoch 读出（T11D，诊断）",
    "BRFXF": "四波段 S2 冻结 F 上训练 OE128 投影器（T11D，诊断）",
    "BRFX": "四波段 S2 冻结 F 新头，仅原始 1024 维（T11D，诊断）",
    "BRFXR": "四波段 S2 [F, 随机投影] 拼接新头（T11D，诊断）",
    "BRFXT": "四波段 S2 [F, 教师投影] 拼接新头（T11D，诊断）",
    "BR20": "四波段 S2 原始 F 20 epoch 读出（T11D，诊断）",
    "BRS64E20": "四波段 S2 S64 20 epoch 读出（T11D，诊断）",
    "BRO64E20": "四波段 S2 O64 20 epoch 读出（T11D，诊断）",
    "BBF": "原始 S2 20-bin 时序全量微调（T11，B1 轨）",
    "BBFL": "原始 S2 20-bin 时序全量微调 LR 探索（T11，B1 超参轨）",
    "BBF20": "原始 S2 20-bin 时序全量微调 20 epoch（T11，预算扩展轨）",
    "BRD": "RGB+NIR 教师蒸馏（T11D，诊断：无下游 primary metric）",
    "BR0": "RGB+NIR 冻结 F 1024 维 + MLP 头（T11D，无投影对照）",
    "BRP": "RGB+NIR train-only PCA64 + MLP 头（T11D）",
    "BRS64": "RGB+NIR 64 维任务监督 E + 头（T11D，无教师）",
    "BRS128": "RGB+NIR 128 维任务监督 E + 头（T11D，无教师）",
    "BRA64": "RGB+NIR AEF64 蒸馏投影 + MLP 头（T11D）",
    "BRO64": "RGB+NIR OlmoEarth64 蒸馏投影 + MLP 头（T11D）",
    "BRO128": "RGB+NIR OlmoEarth128 蒸馏投影 + MLP 头（T11D）",
    "BRO64M": "RGB+NIR OlmoEarth64 MSE 蒸馏投影 + MLP 头（T11D，诊断）",
    "BRA64M": "RGB+NIR AEF64 MSE 蒸馏投影 + MLP 头（T11D，诊断）",
    "BRO64N": "RGB+NIR OlmoEarth64 对比学习蒸馏投影 + MLP 头（T11D，诊断）",
    "BRA64N": "RGB+NIR AEF64 对比学习蒸馏投影 + MLP 头（T11D，诊断）",
    "BRF": "RGB+NIR 末 4 块主干适配，仅任务损失（T11D，B 层对照）",
    "BRFD": "RGB+NIR 末 4 块主干适配 + OE128 教师余弦（T11D，B 层）",
    "BRF1": "RGB+NIR 末 4 块主干适配，仅任务损失（T11D，正式三 seed）",
    "BRFD1": "RGB+NIR 末 4 块主干适配 + OE128 教师余弦（T11D，正式三 seed）",
    "BRT": "RGB+NIR 冻结 F + 新头迁移到 FBP/T8（T11D→T8，诊断）",
    "BRTA": "RGB+NIR AEF64 蒸馏投影 + 新头迁移到 FBP/T8（诊断）",
    "BRTE": "RGB+NIR OE128 蒸馏投影 + 新头迁移到 FBP/T8（诊断）",
    "EODT8": "EO-DINO ViT-L/16 冻结 MSI 四波段 + LiteSpatialHead 迁移到 FBP/T8（域外诊断）",
    "EODT8F": "EO-DINO ViT-L/16 全量微调 MSI 四波段 + LiteSpatialHead，FBP/T8（域外诊断）",
    "W0": "WHU 冻结 LIM + UPerNet 头，纯 CE（T13 B0，诊断）",
    "EODW0": "WHU 冻结 EO-DINO ViT-L/16 MSI 四波段 + UPerNet 头，纯 CE（T13 B0，诊断）",
    "EODW0F": "WHU 全量微调 EO-DINO ViT-L/16 MSI 四波段 + UPerNet 头，纯 CE（T13 FT，诊断）",
    "EODB6R": "六波段 S2 冻结 EO-DINO MSI + temporal-mean token 头（T11P，诊断）",
    "EODB6F": "六波段 S2 全量微调 EO-DINO MSI + temporal-mean token 头（T11P FT，诊断）",
    "EODT11S": "T11 S2 20-bin 冻结 EO-DINO MSI 十波段 + LTAE2d + UPerNet（诊断）",
    "EODT11F": "T11 S2 20-bin 全量微调 EO-DINO MSI 十波段 + LTAE2d + UPerNet（诊断）",
    "W0L": "WHU B0 学习率扫描（T13，诊断）",
    "WR": "WHU 真 AEF 2019 深层注入参考（T13 R，部署需 AEF，诊断）",
    "WRN0": "WHU R_null：AEF 置零（T13，诊断）",
    "WRNS": "WHU R_null：AEF 跨切片打乱（T13，诊断）",
    "WD": "WHU 纯 RGB 学生 + R 教师 KL（T13 D，诊断）",
    "WBC": "WHU 区域插件、随机字典、纯 CE（T13 Bcap，诊断）",
    "WP": "WHU 区域插件、AEF K-Means 字典 + 对齐（T13 P，诊断）",
    "WF0": "WHU 全量微调 LIM + UPerNet 头，RGB，纯 CE（T13 FT-B0，诊断）",
    "WFR": "WHU 全量微调 LIM + UPerNet 头 + AEF 注入器（T13 FT-R，部署需 AEF，诊断）",
    "change": "SpaceNet 7 建成区变化（T14 B0，诊断，单独一轨，不并入 Prithvi-suite D1）",
    "H0": "河北林草 冻结 LIM + UPerNet 头，RGB（T16 B0，诊断）",
    "H0E": "河北林草 冻结 LIM + UPerNet 头 40 epoch 预算探针（T16 B0，诊断）",
    "HR": "河北林草 冻结 LIM + AEF 2024 AdaLN 深层注入（T16 R，部署需 AEF，诊断）",
    "HF0": "河北林草 全量微调 LIM + UPerNet 头，RGB（T16 FT-B0，诊断）",
    "HFR": "河北林草 全量微调 LIM + AEF 2024 AdaLN 注入器（T16 FT-R，部署需 AEF，诊断）",
    "H0L": "河北林草 冻结 LIM 头学习率扫描（T16 B0，诊断）",
    "HFL": "河北林草 全量微调 LIM 学习率扫描（T16 FT，诊断）",
    "HRAZ": "河北林草 冻结 LIM + AEF 2024 AdaLN 零输入对照（T16 R，诊断）",
    "HRM": "河北林草 冻结 LIM + AEF 2024 MLP 残差注入（T16 R，诊断）",
    "HRMZ": "河北林草 冻结 LIM + AEF 2024 MLP 残差零输入对照（T16 R，诊断）",
    "HRS3": "河北林草 冻结 LIM + AEF 2024 AdaLN 仅 stage3 注入（T16 R，诊断）",
    "HRG": "河北林草 冻结 LIM + AEF 2024 gate 注入（T16 R，诊断）",
    "HRR": "河北林草 冻结 LIM + AEF 2024 直接残差注入（T16 R，诊断）",
    "HRC": "河北林草 冻结 LIM + AEF 2024 concat 注入（T16 R，诊断）",
    "HFRG": "河北林草 全量微调 LIM + AEF 2024 gate 注入（T16 FT-R，诊断）",
    "HFRR": "河北林草 全量微调 LIM + AEF 2024 直接残差注入（T16 FT-R，诊断）",
    "HFRC": "河北林草 全量微调 LIM + AEF 2024 concat 注入（T16 FT-R，诊断）",
    "HR10": "河北林草 冻结 LIM + AEF 2024 原生 10m 网格 AdaLN 注入（T16 R，诊断）",
    "HFR10": "河北林草 全量微调 LIM + AEF 2024 原生 10m 网格 AdaLN 注入（T16 FT-R，诊断）",
    "HA": "河北林草 AEF 2024 直接输入 + UPerNet 头（T16 AEF-only，无 LIM/RGB，诊断）",
    "HA40": "河北林草 AEF 2024 直接输入 + UPerNet 头 40 epoch 探针（T16 AEF-only，诊断）",
}
# T11 的 BA 仅跑 aef_annual_2019 单模型单轨（T11 不并入 Prithvi-suite D1：
# 全部输入是年度合成 64 维特征，交付时另列一枚）。排序在所有常规轨道之后，
# 主表不把年度合成轨插到参考复现之前（round-7 review）。BB 是 LIM 的原生
# T11 变体（single / median / 20-bin LTAE2d 三个协议），同为单任务轨。
TRACK_ORDER = [
    "B0",
    "B1",
    "B1D",
    "B1U",
    "B2",
    "B2S",
    "B2D",
    "B2U",
    "B3",
    "BA",
    "BAM",
    "BA20",
    "BAM20",
    "BOE",
    "BOEM",
    "BOE20",
    "BOEM20",
    "BOE128",
    "BOEM128",
    "BOE12820",
    "BOEM12820",
    "BB1",
    "BBM",
    "BBT",
    "BBF",
    "BBFL",
    "BBF20",
    "BRD",
    "BR0",
    "BRP",
    "BRS64",
    "BRS128",
    "BRA64",
    "BRO64",
    "BRO64M",
    "BRA64M",
    "BRO64N",
    "BRA64N",
    "BRO128",
    "BRF",
    "BRFD",
    "BRF1",
    "BRFD1",
    "BRF8",
    "BRFD8",
    "BRF1024",
    "BRF80",
    "BRFD80",
    "BRFXF",
    "BRFX",
    "BRFXR",
    "BRFXT",
    "BR20",
    "BRS64E20",
    "BRO64E20",
    "BRZS80",
    "BRO64N80",
    "BRS64E80",
    "B6R",
    "B6S",
    "B6O",
    "B6OM",
    "B6P",
    "B6ON",
    "B6F",
    "B6D",
    "B6FA",
    "B6DA",
    "B6FAW",
    "B6DAW",
    "B6F1024",
    "B6D1024",
    "BRT",
    "BRTA",
    "BRTE",
    "EODT8",
    "EODT8F",
    "EODT11S",
    "EODT11F",
    "EODB6R",
    "EODB6F",
    "BRNC",
    "BRZS",
    "BRO64N20",
    "BRA64N20",
    "BRZS20",
    "BRP20",
    "B6ON20",
    "B6S20",
    "B6ZS",
    "W0",
    "W0L",
    "WR",
    "WRN0",
    "WRNS",
    "EODW0",
    "EODW0F",
    "WD",
    "WBC",
    "WP",
    "WF0",
    "WFR",
    "change",
    "H0",
    "HR",
    "HF0",
    "HFR",
    "H0L",
    "HFL",
    "H0E",
    "HRAZ",
    "HRM",
    "HRMZ",
    "HRS3",
    "HRG",
    "HRR",
    "HRC",
    "HFRG",
    "HFRR",
    "HFRC",
    "HR10",
    "HFR10",
    "HA",
    "HA40",
]
# Authoritative admission budgets. Worker-declared limits are audit metadata,
# never the standard for admitting that worker's own run. T9 is step-based;
# no number of completed epochs can substitute for its optimizer-step count.
# T11 (AEF probe) is CPU-bound: the pre-declared budget is 8 epochs on the
# full Fold 1-3 (probe doc 2026-11-03 section 2), enforced like the paper-suite
# epoch tables before it.
OFFICIAL_EPOCHS = {
    "T1": 50,
    "T1S": 50,
    "T2": 50,
    "T3": 50,
    "T4": 50,
    "T5": 125,
    "T8": 50,
    "T11": 8,
    "T11O": 8,
    "T11O128": 8,
    # T11D is the four-band student: 8 epochs is the probe budget and also the
    # declared distillation budget (protocol.epochs), never an env override.
    "T11D": 8,
    "T11P": 8,
    # T13 arms all declare 20 epochs (protocol.epochs), warmup1-cosine.
    "T13": 20,
    # T14 change baseline (protocol t14_b0_wce declares 20 epochs, warmup1-cosine).
    "T14": 20,
    # T16 Hebei forestry arms all declare 20 epochs, warmup1-cosine.
    "T16": 20,
}
# Official test-fold sizes. Workers compare their evaluated sample count against
# this independent anchor (review 2026-11-04 round 2-5): a manifest that shrank
# must not self-attest its way into a formal cell.
OFFICIAL_TEST_SAMPLES = {"T11": 496, "T11O": 496, "T11O128": 496, "T11D": 496, "T11P": 496}
# Validation-fold sizes are diagnostic (no early stopping here), but a
# shrunken validation split is still a protocol deviation: the workers
# anchor on it too and matrix excludes mismatches (review round 6, P2).
OFFICIAL_VALIDATION_SAMPLES = {
    "T11": 482,
    "T11O": 482,
    "T11O128": 482,
    "T11D": 482,
    "T11P": 482,
}
# Step budgets are the declared fairness axis: one optimizer step is the unit,
# and a task is admitted only when its completed steps reach this table.
#
# T10 was deliberately absent until its throughput was measured (decision 4,
# 2026-10-29). Measured 2026-10-30 on an idle 4090 with the frozen detector:
# 0.447 s per optimizer step, 4.45 tile/s (two cold runs, 100 and 300 steps, so
# the difference isolates steady state). The registry keeps T9's 25,000 steps
# rather than the ~92,340 steps that 12 whole epochs would need (that would be
# 11.5 h per seed, ~4x a T9 cell); the trade-off is recorded in the design doc.
OFFICIAL_STEPS = {"T9": 25_000, "T10": 25_000}

# Runs whose wall time was measured while another job shared the GPU. The
# metrics stand, but the time is not comparable with the cell's other seeds, so
# D3 skips it and the run ledger marks the cell (review 2026-11-02: the G1
# reference inference ran on the 4090 next to Clay T4 seed 73, 13:05-13:33).
TIMING_EXCLUDED: dict[str, str] = {
    "clay_v1_5-T4-full_finetune-73-v1": "G1 参考推理共用 4090（2026-11-02 13:05-13:33）",
}

# Tracks whose runs are diagnostics regardless of a run.json tag. The tag is
# written by the worker, so a run started before the panel mechanism existed
# would otherwise slip into the matrix (review 2026-11-07, second round).
DIAGNOSTIC_TRACKS = {
    "BA20",
    "BAM20",
    "BOE20",
    "BOEM20",
    "BOE12820",
    "BOEM12820",
    # T11D development runs (seed 17, dirty worktree) must not form formal
    # cells. Promotion needs a clean commit, a locked recipe and a declared
    # primary protocol (review 2026-11-11, P1).
    "BRD",
    "BR0",
    "BRP",
    "BRS64",
    "BRS128",
    "BRA64",
    "BRO64",
    "BRO128",
    "BRO64M",
    "BRA64M",
    "BRO64N",
    "BRA64N",
    "BRF",
    "BRFD",
    "BRF8",
    "BRFD8",
    "BRF1024",
    "B6OM",
    "B6P",
    "B6ON",
    "BRF80",
    "BRFD80",
    "BR20",
    "BRS64E20",
    "BRO64E20",
    "BRNC",
    "BRZS",
    "BRO64N20",
    "BRA64N20",
    "BRZS20",
    "BRP20",
    "B6ON20",
    "B6S20",
    "B6ZS",
    # T13 image-only route (plan v3.4): diagnostic until a gate promotes it.
    "W0",
    "W0L",
    "WR",
    "WRN0",
    "WRNS",
    "EODW0",
    "EODW0F",
    "EODB6R",
    "EODB6F",
    "WD",
    "WBC",
    "WP",
    "WF0",
    "WFR",
    # T14 change baseline: diagnostic until a gate promotes it. Its runs stay in the
    # report's detail tables but not in the matrix, scorecard, Pareto or portal.
    "change",
    # EO-DINO T8/T11 are out-of-domain diagnostics; promoted only by a later gate.
    "EODT8",
    "EODT8F",
    "EODT11S",
    "EODT11F",
    # T16 Hebei forestry: out-of-domain RGB diagnostic (single sensor, single
    # worker). All four arms stay diagnostic and never feed headline/scorecard/D1.
    "H0",
    "HR",
    "HF0",
    "HFR",
    "H0L",
    "HFL",
    "H0E",
    "HRAZ",
    "HRM",
    "HRMZ",
    "HRS3",
    "HRG",
    "HRR",
    "HRC",
    "HFRG",
    "HFRR",
    "HFRC",
    "HR10",
    "HFR10",
    "HA",
    "HA40",
}
TASK_NAMES = {
    "T1": "洪水水体（Sen1Floods11）",
    "T2": "烧毁区（HLS Burn Scars）",
    "T5": "多时相作物（US Multi-temporal Crop）",
    "T11": "农作物品类（PASTIS-HD，AEF embedding）",
    "T11O": "农作物品类（PASTIS-HD，OlmoEarth v1.3 embedding）",
    "T11O128": "农作物品类（PASTIS-HD，OlmoEarth v1.3 128 维）",
    "T11D": "农作物品类（PASTIS-HD，RGB+NIR 四波段学生）",
    "T11P": "农作物品类（PASTIS-HD，六波段 Clay/Prithvi/AnySat 匹配对）",
    "T16": "河北林草林地多分类（乔木/灌木/背景，RGB 1024 瓦片，域外诊断）",
}


def track_of(record: RunRecord) -> str:
    return PROTOCOL_TRACKS.get(record.protocol_id, "?")


def model_names(config_root: Path) -> dict[str, str]:
    names: dict[str, str] = {}
    for path in sorted((config_root / "models").glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if data.get("model_id"):
            names[data["model_id"]] = data.get("display_name", data["model_id"])
    return names


def host_class(record: RunRecord) -> str:
    """GPU/host class recorded in the run tags; missing tags stay a distinct bucket.

    The T16 40-epoch decision run lives on the 5090 while the old seed-17 probe
    was trained on the 4090 (and predates the host tag). Treating missing as a
    separate class prevents a report/cell mean from mixing host classes before
    applying a predeclared threshold (review 2026-12-24 P2).
    """
    return str(record.tags.get("host") or "-").strip() or "-"


def aef_year_of(record: RunRecord) -> str:
    """AEF source year from the explicit tag, or legacy ``teacher_product`` text."""
    explicit = str(record.tags.get("aef_year") or "").strip()
    if explicit:
        return explicit
    match = re.search(r"AEF\s+(20\d{2})", str(record.tags.get("teacher_product") or ""))
    return match.group(1) if match else "-"


RUN_ARTIFACT_CHECKPOINT_IDENTITIES = frozenset({"trained_best_pt", "run_artifact"})


def checkpoint_is_run_artifact(record: RunRecord) -> bool:
    """Whether ``model_checkpoint_sha256`` is a per-run training artifact.

    LIM T8 workers attach each seed's validation-selected ``best.pt`` hash
    (and the evaluate gate verifies it), so it is a per-run output rather than
    an experimental condition.  Other T8 workers (Clay, AnySat, Prithvi) keep
    the loaded upstream pretrained checkpoint hash, which *is* an experimental
    condition and must not be merged across different upstream weights
    (review 2026-12-25 P2).  New LIM T8 records tag this explicitly; old LIM T8
    records are recognized from their task/model/protocol path.
    """
    explicit = str(record.tags.get("checkpoint_identity") or "").strip().lower()
    if explicit:
        return explicit in RUN_ARTIFACT_CHECKPOINT_IDENTITIES
    return (
        record.task_id == "T8"
        and record.model_id == "lim_mit_huge"
        and record.protocol_id.startswith("lim_t8_")
    )


def condition_checkpoint(record: RunRecord) -> str:
    """Checkpoint identity that belongs to a grouping key.

    Ignore a hash that identifies a run-produced checkpoint (LIM T8's
    validation-selected ``best.pt``), but keep the *initial* upstream weight
    identity when the worker records it (review 2026-12-26 P2) and keep
    upstream pretrained weights as an experimental condition axis so records
    with different loaded weights never share a cell (review 2026-12-24/25 P2).
    """
    if checkpoint_is_run_artifact(record):
        for key in ("init_checkpoint_sha256", "pretrained_checkpoint_sha256"):
            value = str(record.tags.get(key) or "").strip()
            if value:
                return value
        return "-"
    return record.model_checkpoint_sha256 or "-"


def variant_key(record: RunRecord) -> tuple[str, ...]:
    """Identity of one experimental condition (a retry is not a new condition).

    Everything that changes what the run *is* must be here, otherwise
    ``canonical_runs`` would treat a random-init or 10%-label run as a retry of
    the pretrained/100% run and drop one of them.

    The two-stage track appends its own condition axes (cache coverage, freeze
    point): two runs frozen at different epochs are different experiments.
    Other protocols keep the field count stable for existing consumers.

    Host/GPU class and AEF teacher year are condition axes too: a run on the
    5090 must never be averaged with a 4090 probe, and an AEF 2017 run must
    never be averaged with an AEF 2024 run under the same protocol/seed
    (review 2026-12-24 P2).
    """
    key = (
        record.training.head_id,
        record.input.preprocessing_id,
        record.tags.get("learning_rate", "-"),
        record.tags.get("encoder_input_px", "-"),
        record.tags.get("init", "pretrained"),
        record.tags.get("label_fraction", "1.0"),
        record.dataset.manifest_sha256,
        condition_checkpoint(record),
        record.tags.get("train_crop_px", "-"),
    )
    if record.protocol_id == "frozen_adapter_two_stage":
        key = key + (
            record.tags.get("feature_cache_rows", "-"),
            record.tags.get("stage_b_start", "-"),
        )
    metric = record.primary_metric()
    key = key + (
        host_class(record),
        aef_year_of(record),
        metric.split if metric is not None else "-",
    )
    # The training budget is a condition, not a detail: a 150-epoch run must
    # never be averaged with a 50-epoch one. Appended last so the older axes
    # keep their positions (decode_variant_tail reads it as variant[-1]).
    key = key + (record.tags.get("epochs_budget", "-"),)
    return key


def decode_variant_tail(key: tuple, protocol_id: str) -> dict[str, str]:
    """Decode the ``variant_key(record)`` tail of a composite group key.

    The leading five axes (task/track/model/protocol/metric, in either order)
    differ between ``build_matrix`` and ``build_markdown``, so this helper
    only names the variant tail. Its length grows for the two-stage track and
    the host/AEF-year/split condition axes; consumers must not unpack the tail
    at a fixed width — going through this accessor keeps the matrix and the
    markdown report robust (review P1: a single completed two-stage run
    crashed build_matrix with ``ValueError: too many values to unpack``).
    """
    variant = key[5:]
    fields = {
        "head": variant[0],
        "preprocessing": variant[1],
        "learning_rate": variant[2],
        "input_px": variant[3],
        "init": variant[4],
        "label_fraction": variant[5],
        "manifest": variant[6],
        "checkpoint": variant[7],
        "train_crop_px": variant[8],
    }
    index = 9
    if protocol_id == "frozen_adapter_two_stage" and len(variant) >= 12:
        fields["feature_cache_rows"] = variant[9]
        fields["stage_b_start"] = variant[10]
        index = 11
    if len(variant) >= index + 2:
        fields["host"] = variant[index]
        fields["aef_year"] = variant[index + 1]
        fields["metric_split"] = variant[index + 2] if len(variant) > index + 2 else "-"
    else:
        fields["host"] = "-"
        fields["aef_year"] = "-"
        fields["metric_split"] = "-"
    fields["epochs_budget"] = variant[-1]
    return fields


PANEL_FIELDS = ("init", "label_fraction")


def panel_of(record: RunRecord) -> tuple[str, str]:
    """The comparison panel: random vs pretrained, and the label budget."""
    return (record.tags.get("init", "pretrained"), record.tags.get("label_fraction", "1.0"))


def is_primary_panel(cell: dict[str, Any]) -> bool:
    """Whether a cell belongs to the default condition shown in the scorecard."""
    return (
        cell.get("init", "pretrained") == "pretrained"
        and cell.get("label_fraction", "1.0") == "1.0"
    )


def stopped_short_of_budget(
    task_id: str,
    *,
    epochs_completed: int | None,
    steps_total: int | None = None,
    total_steps: int | None = None,
) -> bool:
    """Reject incomplete or unregistered budgets using the shared authority.

    ``total_steps`` is retained for existing worker callers but is audit-only:
    a 400/400 diagnostic must not certify itself as a 25,000-step formal run.
    Missing/zero completion counters and tasks without a budget fail closed.
    """
    if task_id in OFFICIAL_STEPS:
        return (steps_total or 0) < OFFICIAL_STEPS[task_id]
    official = OFFICIAL_EPOCHS.get(task_id)
    return official is None or (epochs_completed or 0) < official


def is_reduced_run(record: RunRecord) -> bool:
    """Whether a run stopped short of the task's official budget.

    A one-epoch smoke often shares every variant axis with the official run
    (the ``epochs_budget`` tag is not always written), so the budget must be
    checked against the run's counters as well as the notes (review
    2026-10-22: a later smoke replaced the 50-epoch result, and review
    2026-10-29: step-budget runs need their own counter).
    """
    notes = record.notes or ""
    if "SMOKE" in notes or "REDUCED-BUDGET" in notes:
        return True
    # Review 2026-11-04 round 2: a batch-override run can complete the full
    # 8 epochs and still use an eighth of the effective batch (5.8k updates
    # instead of 1.4k), which the epoch/step counters cannot see. Overrides
    # exist only on the diagnostic path, so their presence alone means the
    # run is not formal.
    if (
        record.tags.get("epochs_override")
        or record.tags.get("batch_override")
        or record.tags.get("preprocessing_override")
    ):
        return True
    # Prefer the structured counter; older workers record it only in tags.
    # Neither path trusts the run's self-declared total_steps_budget, and the
    # legacy tag must be `optimizer_steps`: `train_steps` counts tiles (micro
    # batches), so reading it would inflate the count by the accumulation factor
    # and admit a run that did an eighth of its budget (review 2026-10-29).
    steps = record.training.optimizer_steps or None
    if steps is None:
        raw_steps = str(record.tags.get("optimizer_steps", ""))
        if raw_steps.isdigit():
            steps = int(raw_steps)
    return stopped_short_of_budget(
        record.task_id,
        epochs_completed=record.training.epochs_completed,
        steps_total=steps,
    )


def formal_candidates(records: list[RunRecord]) -> list[RunRecord]:
    """The formal results: completed runs meeting the authoritative task budget.

    Smoke/reduced-budget runs are diagnostics. They never enter the headline,
    the scorecard, Pareto or the portal matrix — not even when a cell has no
    official run at all (review 2026-10-22, fifth round). The report's detail
    table keeps them for diagnosis.
    """
    return [
        record
        for record in records
        if record.status == "completed"
        and not is_reduced_run(record)
        and not is_shrunken_eval(record)
    ]


def is_shrunken_eval(record: RunRecord) -> bool:
    """Whether the run evaluated fewer test samples than its test fold has.

    A run can train on the full dataset yet evaluate a shrunken test subset
    (an accidentally inherited eval cap); the metric then looks like a formal
    result (review 2026-11-04, reproduced). Workers record both counts; when
    both tags exist and the evaluated count is smaller, the run never enters
    the headline/scorecard/Pareto/portal. Runs without the tags (older
    workers) keep their previous admission so no historical number changes.
    """

    def _shrunk(prefix: str) -> bool:
        evaluated = record.tags.get(f"{prefix}_samples_evaluated", "")
        declared = record.tags.get(f"{prefix}_manifest_samples", "")
        expected = record.tags.get(f"{prefix}_expected_samples", "")
        evaluated_n = int(evaluated) if evaluated.isdigit() else None
        declared_n = int(declared) if declared.isdigit() else None
        # Workers record the task-official count independently of the manifest;
        # a shrunk manifest cannot self-attest because both the evaluated and
        # the declared counts must equal the official one (rounds 3-6).
        if expected.isdigit():
            official = int(expected)
            if evaluated_n is not None and evaluated_n != official:
                return True
            if declared_n is not None and declared_n != official:
                return True
            if evaluated_n is None and declared_n is None:
                return False
        if evaluated_n is None or declared_n is None:
            return False
        return evaluated_n < declared_n

    # The test fold is the formal metric; a shrunken validation split betrays
    # an unintended manifest change and blocks admission as well (round 6 P2).
    return _shrunk("test") or _shrunk("validation")


def canonical_runs(runs: list[RunRecord]) -> list[RunRecord]:
    """Keep one run per seed: a retry of a seed is not an extra observation.

    When a seed ran more than once the most recently updated official-budget
    run is canonical. Reduced-budget (smoke) runs are never returned, even when
    a seed has no official run: they are diagnostics, not experiment results
    (review 2026-10-22, third and fifth rounds).
    """
    by_seed: dict[int, RunRecord] = {}
    for record in runs:
        current = by_seed.get(record.seed)
        if current is None:
            by_seed[record.seed] = record
            continue
        current_reduced = is_reduced_run(current)
        record_reduced = is_reduced_run(record)
        if (
            current_reduced
            and not record_reduced
            or current_reduced == record_reduced
            and ((record.updated_at or "") >= (current.updated_at or ""))
        ):
            by_seed[record.seed] = record
    selected = [by_seed[seed] for seed in sorted(by_seed)]
    return [record for record in selected if not is_reduced_run(record)]


VALIDATION_TAGS = (
    "validation_value",
    "validation_mean_iou",
    "validation_water_iou",
    "validation_burn_scar_iou",
)


def validation_score(record: RunRecord) -> float | None:
    """Higher-is-better checkpoint-selection score, or None when not recorded.

    The workers use different tag names (``validation_mean_iou``,
    ``validation_water_iou``, ...) and B0 selects on validation loss, so the
    score and its direction are read here instead of assuming one tag name.
    """
    direction = record.tags.get("validation_direction", "maximize")
    value: float | None = None
    for tag in VALIDATION_TAGS:
        if record.tags.get(tag):
            value = float(record.tags[tag])
            break
    if value is None and record.tags.get("best_val_loss"):
        value = float(record.tags["best_val_loss"])
        direction = "minimize"
    if value is None:
        # Workers that evaluate a validation split store it as a metric, not a
        # tag (the T11 adapters do this). Without this fallback every T11 cell
        # looked like it had no selection signal, so the protocol-name
        # tiebreaker decided the headline (review 2026-11-04 round 10).
        primary = record.primary_metric()
        if primary is not None:
            for metric in record.metrics:
                if (
                    metric.name == primary.name
                    and metric.split in {"validation", "val"}
                    and not is_perturbation_split(metric.split)
                ):
                    value = metric.value
                    direction = primary.direction
                    break
    if value is None:
        return None
    return -value if direction == "minimize" else value


def mean_validation(runs: list[RunRecord]) -> float:
    """Mean higher-is-better validation score; -inf when no run recorded one."""
    scores = [score for record in runs if (score := validation_score(record)) is not None]
    return statistics.mean(scores) if scores else float("-inf")


def metric_direction(metric_name: str, records: list[RunRecord]) -> str:
    """Direction of a task metric, read from the run records (default maximize)."""
    for record in records:
        metric = record.primary_metric()
        if metric is not None and metric.name == metric_name:
            return metric.direction
    return "maximize"


def is_better(value: float, other: float, direction: str) -> bool:
    """Whether ``value`` beats ``other`` under the metric direction."""
    return value < other if direction == "minimize" else value > other


def ratio_to_best(value: float, best: float, direction: str) -> float | None:
    """Relative-to-best score in (0, 1]; 1 means best on that task, direction aware."""
    if direction == "minimize":
        return best / value if value else None
    return value / best if best else None


def _rank(candidate: dict[str, Any]) -> tuple:
    """Best recorded validation score wins, then the variant with most seeds.

    ``selected`` only means the track selected a checkpoint on validation;
    among candidates that all did, the recorded validation score decides, so
    the headline variant is not chosen by seed count or by input order.
    Ties are broken by variant identity (head, preprocessing, manifest,
    checkpoint), never by protocol name: using the protocol name as the final
    key made a one-frame protocol win over a 20-frame protocol just because
    "single" sorts after "20bin" (review 2026-11-04 round 10). Two protocols
    without a validation score are rejected before ranking instead of being
    silently ordered.
    """
    return (
        candidate["selected"],
        candidate["mean_validation"],
        candidate["n"],
        -len(candidate["runs"]),
        candidate["head"] or "",
        candidate["preprocessing"] or "",
        candidate["manifest"] or "",
        candidate["checkpoint"] or "",
    )


def is_superseded(record: RunRecord) -> bool:
    """A run replaced by a newer one (e.g. an unseeded pre-fix run).

    The mark lives in the run record's tags so the ledger carries its own
    history: superseded runs stay on disk for the audit trail but are excluded
    from the matrix, scorecard and report conclusions.
    """
    return bool(record.tags.get("superseded"))


def build_matrix(records: list[RunRecord], names: dict[str, str]) -> dict[str, Any]:
    """Pick one headline variant per cell: the one with the most distinct seeds."""
    groups: dict[tuple, list[RunRecord]] = defaultdict(list)
    tasks: dict[str, str] = {}
    candidates = [
        record
        for record in records
        if not is_superseded(record)
        and record.status == "completed"
        and record.tags.get("panel", "primary") == "primary"
        and track_of(record) not in DIAGNOSTIC_TRACKS
        and record.primary_metric() is not None
    ]
    for record in formal_candidates(candidates):
        metric = record.primary_metric()
        tasks.setdefault(record.task_id, metric.name)
        key = (track_of(record), record.model_id, record.task_id, record.protocol_id, metric.name)
        groups[key + variant_key(record)].append(record)

    # Guard: one cell must not mix input budgets or silently choose between
    # protocols that have no validation score to separate them. The BB tracks
    # are already split per budget; this catches a future misregistration
    # (a 20-bin protocol mapped onto the single-frame track) and multiple
    # no-selection protocols in any other track (review 2026-11-04 round 10).
    cell_protocols: dict[tuple, set[str]] = defaultdict(set)
    cell_has_validation: dict[tuple, bool] = defaultdict(bool)
    cell_key_of: dict[tuple, tuple] = {}
    for key, runs in groups.items():
        track, model_id, task_id, protocol_id, _metric = key[:5]
        v = decode_variant_tail(key, protocol_id)
        cell = (track, model_id, task_id, v["init"], v["label_fraction"])
        cell_key_of[key] = cell
        cell_protocols[cell].add(protocol_id)
        cell_has_validation[cell] = cell_has_validation[cell] or any(
            validation_score(run) is not None for run in runs
        )
    invalid_cells: list[dict[str, Any]] = []
    invalid: set[tuple] = set()
    for cell, protocols in cell_protocols.items():
        budgets = {PROTOCOL_INPUT_BUDGETS[p] for p in protocols if p in PROTOCOL_INPUT_BUDGETS}
        reason = None
        if len(budgets) > 1:
            reason = f"mixes input budgets {sorted(budgets)}; declare one track per input budget"
            # The budget guard is the hard one: if a 20-bin protocol is
            # registered on the single-frame track, any number prevents the
            # cell from being read as a single ranking. Keep the budgets in
            # the message so the fix is obvious.
        elif len(protocols) > 1 and not cell_has_validation[cell]:
            reason = (
                f"has protocols {sorted(protocols)} but no validation score to choose one; "
                "split them into separate tracks"
            )
        if reason is not None:
            invalid.add(cell)
            invalid_cells.append(
                {
                    "track": cell[0],
                    "model": cell[1],
                    "task": cell[2],
                    "init": cell[3],
                    "label_fraction": cell[4],
                    "protocols": sorted(protocols),
                    "reason": reason,
                }
            )

    cells: dict[tuple, dict[str, Any]] = {}
    variant_count: dict[tuple, int] = defaultdict(int)
    for key, runs in groups.items():
        if cell_key_of[key] in invalid:
            # Report/portal share this function; an invalid registration must
            # quarantine one cell, not crash every page (review 2026-11-05
            # round 13).
            continue
        track, model_id, task_id, protocol_id, metric_name = key[:5]
        v = decode_variant_tail(key, protocol_id)
        head_id = v["head"]
        preprocessing_id = v["preprocessing"]
        lr = v["learning_rate"]
        input_px = v["input_px"]
        init = v["init"]
        label_fraction = v["label_fraction"]
        manifest = v["manifest"]
        checkpoint = v["checkpoint"]
        crop = v["train_crop_px"]
        runs = canonical_runs(runs)
        seeds = sorted({r.seed for r in runs})
        values = [r.primary_metric().value for r in runs]
        candidate = {
            "protocol": protocol_id,
            "head": head_id,
            "preprocessing": preprocessing_id,
            "learning_rate": lr,
            "input_px": input_px,
            "init": init,
            "label_fraction": label_fraction,
            "manifest": manifest,
            "checkpoint": checkpoint,
            "train_crop_px": crop,
            "seeds": seeds,
            "values": {
                str(r.seed): r.primary_metric().value for r in sorted(runs, key=lambda r: r.seed)
            },
            "mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else None,
            "n": len(seeds),
            "runs": [r.run_id for r in runs],
            "selected": any(r.tags.get("selection") for r in runs),
            "mean_validation": mean_validation(runs),
            "direction": metric_direction(metric_name, runs),
        }
        candidate["epochs_budget"] = v["epochs_budget"]
        candidate["host"] = v.get("host", "-")
        candidate["aef_year"] = v.get("aef_year", "-")
        candidate["metric_split"] = v.get("metric_split", "-")
        if "feature_cache_rows" in v:
            candidate["feature_cache_rows"] = v["feature_cache_rows"]
            candidate["stage_b_start"] = v["stage_b_start"]
        cell_key = (track, model_id, task_id, init, label_fraction)
        variant_count[cell_key] += 1
        current = cells.get(cell_key)
        if current is None or _rank(candidate) > _rank(current):
            cells[cell_key] = candidate
            candidate["metric"] = metric_name
    for cell_key, value in cells.items():
        value["variants"] = variant_count[cell_key]

    models = sorted({key[1] for key in cells})
    rows = [
        {"track": track, "model": model, "name": names.get(model, model)}
        for track in TRACK_ORDER
        for model in models
        if any(key[0] == track and key[1] == model for key in cells)
    ]
    return {
        "tracks": [{"id": t, "name": TRACK_NAMES[t]} for t in TRACK_ORDER],
        "tasks": [
            {"id": task, "name": TASK_NAMES.get(task, task), "metric": metric}
            for task, metric in sorted(tasks.items())
        ],
        "rows": rows,
        "cells": [
            {"track": key[0], "model": key[1], "task": key[2], **value}
            for key, value in sorted(cells.items())
        ],
        "invalid_cells": invalid_cells,
    }


DIMENSIONS = [
    {
        "id": "D1",
        "name": "表征与迁移效果",
        "measure": "各任务相对最优模型的比例（方向感知，1 = 该任务最优），"
        "冻结与微调分列；辅以少标注曲线与监督基线增益",
    },
    {
        "id": "D2",
        "name": "泛化与输入鲁棒性",
        "measure": "扰动后的绝对成绩、下降幅度与保持率；缺波段/分辨率/时相，以及地理与时间 holdout",
    },
    {
        "id": "D3",
        "name": "使用效率",
        "measure": "分阶段的 GPU 小时、峰值显存、参数量与缓存体积；不做相对归零",
    },
    {
        "id": "D4",
        "name": "稳定性与可靠性",
        "measure": "各种子原始成绩、标准差、失败率与最差表现；不做相对归零",
    },
]


PERTURBATION_PREFIXES = ("test_band_drop", "test_resolution", "test_meta_date", "test_meta_gsd")


def is_perturbation_split(split: str) -> bool:
    """Whether a metric split is a D2 perturbation label.

    Validation, official-validation and holdout splits must never be read as a
    perturbation: a different split's natural difficulty is not the effect of a
    changed input on the same model.
    """
    return split.startswith(PERTURBATION_PREFIXES)


def perturbation_summary(records: list[RunRecord]) -> list[dict[str, Any]]:
    records = [r for r in records if not is_superseded(r)]
    """Paired perturbation results: absolute score, drop and retention.

    A perturbation run records the clean evaluation as its primary metric and
    each perturbation as a non-primary metric on the same run, so baseline and
    perturbed score come from the same trained model (a paired comparison).
    Direction is respected for minimize metrics such as RMSE.

    Runs are canonicalised per experimental variant first, so a retried seed
    does not add a duplicate observation, and the track, init and label budget
    are kept on every row instead of being collapsed into one model average.
    """
    by_variant: dict[tuple[str, ...], list[RunRecord]] = defaultdict(list)
    for record in records:
        # variant_key leaves out task/model/protocol: without them a B1 run of
        # the same model and lr could be canonicalised over the B2 run that
        # carries the perturbations, silently dropping its D2 rows.
        cell = (record.task_id, record.model_id, record.protocol_id)
        by_variant[cell + variant_key(record)].append(record)

    rows: list[dict[str, Any]] = []
    for variant, runs in by_variant.items():
        for record in canonical_runs(runs):
            if record.status != "completed":
                continue
            primary = record.primary_metric()
            if primary is None:
                continue
            for metric in record.metrics:
                if metric.is_primary or metric.name != primary.name:
                    continue
                if not is_perturbation_split(metric.split):
                    continue
                baseline, perturbed = primary.value, metric.value
                if primary.direction == "minimize":
                    drop = perturbed - baseline
                    retention = baseline / perturbed if perturbed else None
                else:
                    drop = baseline - perturbed
                    retention = perturbed / baseline if baseline else None
                rows.append(
                    {
                        "model": record.model_id,
                        "task": record.task_id,
                        "track": track_of(record),
                        "init": record.tags.get("init", "pretrained"),
                        "label_fraction": record.tags.get("label_fraction", "1.0"),
                        "variant": variant,
                        "seed": record.seed,
                        "run_id": record.run_id,
                        "perturbation": metric.split,
                        "metric": metric.name,
                        "direction": primary.direction,
                        "baseline": baseline,
                        "perturbed": perturbed,
                        "drop": drop,
                        "retention": retention,
                    }
                )
    return rows


def is_holdout_split(split: str) -> bool:
    """Whether an auxiliary metric split is an independent holdout (e.g. Bolivia)."""
    return split.endswith("_holdout") and not is_perturbation_split(split)


def holdout_summary(records: list[RunRecord]) -> list[dict[str, Any]]:
    """Per-cell holdout scores next to the same runs' headline score.

    A holdout is recorded as a non-primary metric on the run that produced the
    headline (``RS_EVAL_EXTRA_EVAL_SPLITS``), so both numbers come from the same
    trained models. Runs are canonicalised per experimental variant (one per
    seed) and only cells whose canonical runs all carry the holdout are kept,
    so the in-distribution and holdout means are over the same seeds.
    """
    records = [r for r in records if not is_superseded(r) and r.status == "completed"]
    by_variant: dict[tuple[str, ...], list[RunRecord]] = defaultdict(list)
    for record in records:
        # variant_key leaves out task/model/protocol; a B1 and a B2 run of one
        # model can share it, so they are part of the cell identity here.
        cell = (record.task_id, record.model_id, record.protocol_id)
        by_variant[cell + variant_key(record)].append(record)

    rows: list[dict[str, Any]] = []
    for variant, runs in by_variant.items():
        canonical = canonical_runs(runs)
        if not canonical:
            continue
        splits: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for record in canonical:
            primary = record.primary_metric()
            if primary is None:
                continue
            for metric in record.metrics:
                if metric.is_primary or metric.name != primary.name:
                    continue
                if is_holdout_split(metric.split):
                    splits[metric.split].append((primary.value, metric.value))
        first = canonical[0]
        primary = first.primary_metric()
        for split, pairs in sorted(splits.items()):
            if len(pairs) != len(canonical):
                continue  # some seeds lack the holdout; a partial mean is not paired
            headline = [pair[0] for pair in pairs]
            holdout = [pair[1] for pair in pairs]
            rows.append(
                {
                    "task": first.task_id,
                    "model": first.model_id,
                    "track": track_of(first),
                    "variant": variant,
                    "split": split,
                    "metric": primary.name if primary else "",
                    "direction": primary.direction if primary else "maximize",
                    "n": len(pairs),
                    "headline_mean": statistics.mean(headline),
                    "holdout_mean": statistics.mean(holdout),
                    "holdout_sd": statistics.stdev(holdout) if len(holdout) > 1 else None,
                    "seeds": sorted(record.seed for record in canonical),
                }
            )
    return rows


def _d2_by_model(perturbations: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Aggregate D2 per model, keeping track/panel/variant separate (review R7)."""
    buckets: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in perturbations:
        buckets[
            (
                row["model"],
                row["track"],
                row["task"],
                row["perturbation"],
                row["init"],
                row["label_fraction"],
                row["variant"],
            )
        ].append(row)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, items in sorted(buckets.items()):
        model, track, task, perturbation, init, label_fraction, _variant = key
        grouped[model].append(
            {
                "task": task,
                "track": track,
                "init": init,
                "label_fraction": label_fraction,
                "perturbation": perturbation,
                "baseline": round(statistics.mean(i["baseline"] for i in items), 4),
                "perturbed": round(statistics.mean(i["perturbed"] for i in items), 4),
                "drop": round(statistics.mean(i["drop"] for i in items), 4),
                "retention": (
                    round(statistics.mean(i["retention"] for i in items), 4)
                    if all(i["retention"] is not None for i in items)
                    else None
                ),
                "seeds": sorted({i["seed"] for i in items}),
            }
        )
    return grouped


def _mark_pareto(rows: list[dict[str, Any]]) -> None:
    """Flag accuracy-vs-cost Pareto-optimal models instead of a forced-zero score."""
    points = [
        (row["d1_b1"]["score"], row["d3"]["b1_wall_min_mean"])
        for row in rows
        if row["d1_b1"]["score"] is not None and row["d3"]["b1_wall_min_mean"] is not None
    ]
    for row in rows:
        accuracy, cost = row["d1_b1"]["score"], row["d3"]["b1_wall_min_mean"]
        if accuracy is None or cost is None:
            row["pareto"] = None
            continue
        row["pareto"] = not any(
            other_accuracy >= accuracy
            and other_cost <= cost
            and (other_accuracy > accuracy or other_cost < cost)
            for other_accuracy, other_cost in points
        )


def _incident_class(record: RunRecord) -> str:
    """Bucket a failed run by what actually went wrong.

    The failure rate mixes configuration guards, OOM probes, cache faults and
    interrupted runs; reporting them as one number reads as model instability
    (review 2026-10-21). The bucket comes from the recorded failure message.
    """
    note = (record.notes or "").lower()
    if any(
        word in note
        for word in (
            "does not implement",
            "only implements",
            "requires train_backbone",
            "cannot run here",
            "not supported",
            "misconfig",
        )
    ):
        return "配置拦截"
    if "out of memory" in note or "oom" in note:
        return "显存不足"
    if "micro-batch probe" in note or "probe:" in note:
        return "显存探针"
    if "badzipfile" in note or "crc" in note or "cache" in note:
        return "缓存故障"
    if any(word in note for word in ("interrupt", "sigint", "sigterm", "killed", "terminated")):
        return "人工中断"
    if "process death" in note or "vanished" in note or "silent" in note:
        return "进程异常退出"
    return "其他"


def scorecard(
    matrix: dict[str, Any], records: list[RunRecord], names: dict[str, str]
) -> dict[str, Any]:
    records = [r for r in records if not is_superseded(r)]
    """Quantify the four dimensions from the same cells the matrix shows.

    D1 is relative to the best model per task and changes when models are added,
    so it is only comparable inside one report. D3 and D4 report raw values (no
    "worst maps to zero" rescaling) and the accuracy-cost Pareto front is shown
    instead of a composite total.
    """
    by_id = {record.run_id: record for record in records}
    cells = [cell for cell in matrix["cells"] if is_primary_panel(cell)]
    models = sorted({cell["model"] for cell in cells})
    all_tasks = sorted({cell["task"] for cell in cells})
    perturbations = _d2_by_model(perturbation_summary(records))

    best: dict[tuple[str, str], tuple[float, str]] = {}
    for cell in cells:
        key = (cell["track"], cell["task"])
        direction = cell.get("direction", "maximize")
        current = best.get(key)
        if current is None or is_better(cell["mean"], current[0], direction):
            best[key] = (cell["mean"], direction)

    def track_cells(model: str, track: str) -> list[dict[str, Any]]:
        return [c for c in cells if c["model"] == model and c["track"] == track]

    def run_list(model: str, track: str) -> list[RunRecord]:
        found = []
        for cell in track_cells(model, track):
            found.extend(by_id[run_id] for run_id in cell["runs"] if run_id in by_id)
        return found

    def d1_ratios(model: str, track: str, common: set[str]) -> list[float]:
        out = []
        for cell in track_cells(model, track):
            if cell["task"] not in common:
                continue
            reference = best.get((track, cell["task"]))
            if reference and reference[0]:
                ratio = ratio_to_best(cell["mean"], reference[0], reference[1])
                if ratio is not None:
                    out.append(ratio)
        return out

    # Only tasks every model in the track ran are comparable; a model that ran
    # more tasks must not be scored on a different task set than a model that
    # ran fewer (review R8).
    common: dict[str, set[str]] = {}
    for track in TRACK_ORDER:
        per_model = [set(c["task"] for c in track_cells(model, track)) for model in models]
        per_model = [tasks for tasks in per_model if tasks]
        common[track] = set.intersection(*per_model) if per_model else set()

    rows = []
    for model in models:
        b1, b2 = track_cells(model, "B1"), track_cells(model, "B2")
        d1_b1 = d1_ratios(model, "B1", common["B1"])
        d1_b2 = d1_ratios(model, "B2", common["B2"])
        b1_runs, b2_runs = run_list(model, "B1"), run_list(model, "B2")
        wall = [
            r.training.wall_time_seconds
            for r in b1_runs
            if r.training.wall_time_seconds and r.run_id not in TIMING_EXCLUDED
        ]
        peak = [r.training.peak_gpu_memory_mb for r in b1_runs if r.training.peak_gpu_memory_mb]
        sds = [c["sd"] for c in b1 if c["sd"] is not None]
        gains = {}
        for cell in b1:
            match = [x for x in b2 if x["task"] == cell["task"]]
            if match:
                gains[cell["task"]] = round(cell["mean"] - match[0]["mean"], 4)
        # D3 describes the B1 cell (full fine-tune): the parameters a reader
        # compares with the wall time and peak memory must come from the same
        # runs. B2 (frozen head) parameters are reported separately — a 2.7M
        # trainable head next to a full fine-tune's memory reads as a 300M model
        # using 1.4GB (review 2026-10-22).
        trainable = [
            r.training.trainable_parameters for r in b1_runs if r.training.trainable_parameters
        ]
        total = [r.training.total_parameters for r in b1_runs if r.training.total_parameters]
        b2_trainable = [
            r.training.trainable_parameters for r in b2_runs if r.training.trainable_parameters
        ]
        model_runs = [r for r in records if r.model_id == model]
        # A failure rate is only defined over training runs that reached a
        # terminal state: a forward probe never trains, and a running run has
        # not finished, so neither belongs in failed/total (review R8).
        training_runs = [r for r in model_runs if r.training.head_id != "none"]
        terminal = [r for r in training_runs if r.status in {"completed", "failed"}]
        failed = [r for r in terminal if r.status == "failed"]
        incidents: dict[str, int] = {}
        for record in failed:
            bucket = _incident_class(record)
            incidents[bucket] = incidents.get(bucket, 0) + 1
        rows.append(
            {
                "model": model,
                "name": names.get(model, model),
                "d1_b1": {
                    "score": round(statistics.mean(d1_b1), 4) if d1_b1 else None,
                    "coverage": f"{len(b1)}/{len(all_tasks)}",
                    "common_tasks": sorted(common["B1"]),
                    "per_task": {c["task"]: c["mean"] for c in b1},
                },
                "d1_b2": {
                    "score": round(statistics.mean(d1_b2), 4) if d1_b2 else None,
                    "coverage": f"{len(b2)}/{len(all_tasks)}",
                    "common_tasks": sorted(common["B2"]),
                    "per_task": {c["task"]: c["mean"] for c in b2},
                },
                "d2": {
                    "results": perturbations.get(model, []),
                    "note": None if perturbations.get(model) else "未测：需要输入扰动实验",
                },
                "d3": {
                    "b1_wall_min_mean": round(statistics.mean(wall) / 60, 1) if wall else None,
                    "b1_peak_mem_mb": round(max(peak)) if peak else None,
                    "b1_trainable_params": max(trainable) if trainable else None,
                    "b1_total_params": max(total) if total else None,
                    "b2_trainable_params": max(b2_trainable) if b2_trainable else None,
                    "b2_total_params": max(total) if total else None,
                    "adaptation_gain": gains,
                },
                "d4": {
                    "mean_sd_b1": round(statistics.mean(sds), 4) if sds else None,
                    "per_task_sd": {c["task"]: c["sd"] for c in b1},
                    "training_runs": len(terminal),
                    "failed_runs": len(failed),
                    "failure_rate": (round(len(failed) / len(terminal), 4) if terminal else None),
                    "incident_classes": incidents,
                    "excluded_running": sum(1 for r in training_runs if r.status == "running"),
                    "excluded_probes": sum(1 for r in model_runs if r.training.head_id == "none"),
                },
            }
        )

    _mark_pareto(rows)
    return {"dimensions": DIMENSIONS, "models": rows}


def compatibility_matrix(records: list[RunRecord], names: dict[str, str]) -> list[dict[str, Any]]:
    records = [r for r in records if not is_superseded(r)]
    """Discrete input-compatibility matrix: sensor/bands/timesteps per model.

    ``support`` is "adapter" when a run trained an explicit input adapter
    (recorded ``adapter_parameters`` > 0), "native" when a completed run used
    the configuration directly, and "unknown" otherwise; forward execution
    alone is not treated as validated support.
    """
    buckets: dict[tuple, dict[str, Any]] = {}
    for record in records:
        key = (
            record.model_id,
            record.input.sensor,
            tuple(record.input.bands),
            record.input.time_steps,
        )
        entry = buckets.setdefault(
            key,
            {
                "model": record.model_id,
                "name": names.get(record.model_id, record.model_id),
                "sensor": record.input.sensor,
                "bands": list(record.input.bands),
                "time_steps": record.input.time_steps,
                "tasks": set(),
                "tracks": set(),
                "true_inputs": set(),
                "adapter_parameters": None,
                "declared_adapter": False,
                "completed": False,
                "evaluated": False,
                "failed": False,
            },
        )
        entry["tasks"].add(record.task_id)
        entry["tracks"].add(track_of(record))
        true_input = (record.tags.get("true_input") or "").strip()
        if true_input:
            entry["true_inputs"].add(true_input)
        adapter = record.tags.get("adapter_parameters")
        if adapter is not None:
            with contextlib.suppress(ValueError):
                entry["adapter_parameters"] = int(adapter)
        if record.tags.get("band_adapter") or record.tags.get("adapter_note"):
            # A fixed band adapter (constant fill / masked band-sets) is still an
            # adapter even when it has no trainable parameters: OlmoEarth is fed
            # 6 of its 12 bands, so calling that "native input" overstates what
            # the run validated (review 2026-10-22).
            entry["declared_adapter"] = True
        if record.status == "completed":
            entry["completed"] = True
            if record.primary_metric() is not None:
                entry["evaluated"] = True
        elif record.status == "failed":
            entry["failed"] = True

    rows = []
    for key in sorted(buckets):
        entry = buckets[key]
        entry["received"] = (
            "adapter" if entry["adapter_parameters"] or entry["declared_adapter"] else "native"
        )
        if entry["evaluated"]:
            entry["validated"] = "evaluated"
        elif entry["completed"]:
            entry["validated"] = "forward_only"
        elif entry["failed"]:
            entry["validated"] = "failed"
        else:
            entry["validated"] = "unknown"
        # A configuration only counts as supported once it was trained and
        # evaluated; a completed forward probe is not capability evidence.
        entry["support"] = entry["received"] if entry["validated"] == "evaluated" else "unknown"
        entry["tasks"] = sorted(entry["tasks"])
        entry["tracks"] = sorted(entry["tracks"])
        entry["true_input"] = "；".join(sorted(entry.pop("true_inputs")))
        rows.append(entry)
    return rows
