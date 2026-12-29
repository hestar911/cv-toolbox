# 局部对比度方法实测：LCM（Chen 2014）与 MPCM（Wei 2016）

本文件记录 `projects/ir_small_target/patch_contrast.py` 的两个经典局部对比度算子
在三个公开红外小目标数据集**官方测试划分**上的全量实测，与同仓库顶帽基线
（见 `RESULTS.md`）用**完全相同的后处理**（`mean + k·std` 阈值、8 连通域、
面积下限 4 px / 上限 1% 图像面积、目标级中心距 ≤ 4 px、像素级 IoU ≥ 0.5）。
差异只来自显著图本身。逐图明细见 `local_contrast_results.csv` 与
`local_contrast_results.per_image.csv`（12 行汇总按 `MPCM 统一 / MPCM 适配 /
LCM 统一 / LCM 适配` 顺序排列，每行 `k` 列即该配置的阈值系数）。

## 1. 统一超参对照（三数据集零调参）

| 方法 | 数据集 | Pd(%) | Fa(每图) | 精确率(%) | IoU(%) | nIoU(%) |
|---|---|---|---|---|---|---|
| 顶帽 `size=11, k=8` | NUAA-SIRST | **98.49** | **0.50** | **72.62** | **53.56** | **54.83** |
| MPCM `k=8` | NUAA-SIRST | 95.32 | 0.58 | 68.55 | 41.83 | 50.28 |
| LCM `k=3` | NUAA-SIRST | 90.78 | 65.41 | 1.82 | 3.09 | 12.08 |
| 顶帽 `size=11, k=8` | IRSTD-1k | 84.85 | 13.21 | 8.67 | 6.83 | 15.37 |
| MPCM `k=8` | IRSTD-1k | **89.56** | 14.71 | 8.25 | **10.79** | **18.98** |
| LCM `k=3` | IRSTD-1k | 80.47 | 149.43 | 0.79 | 0.51 | 6.36 |
| 顶帽 `size=11, k=8` | NUDT-SIRST | 66.67 | **1.83** | **34.20** | **17.18** | **26.23** |
| MPCM `k=8` | NUDT-SIRST | **79.68** | 6.64 | 14.60 | 9.40 | 16.01 |
| LCM `k=3` | NUDT-SIRST | 75.13 | 50.57 | 2.07 | 1.42 | 10.79 |

**实测结论**：

- **MPCM 在 Pd 上并不弱于顶帽**：统一 `k=8` 时 IRSTD-1k **+4.71 点**、NUDT-SIRST
  **+13.01 点**，NUAA 仅低 3.17 点；代价是 Fa 上升（NUDT 1.83→6.64）与框定位
  精度下降（NUDT IoU 17.18→9.40）。即 MPCM 更容易"看到"弱小暗目标，但框容易
  带进周围背景或虚警。
- **LCM 在真实复杂背景上没有可用工作点**：`k=3` 时 Pd 尚能到 75~91%，但每图
  虚警 **50~149 个**；提高 k 压虚警后 Pd 直接崩到 28~41%（见第 2 节）。原因是
  `C = L0² / max_i m_i` 在非均匀背景上的响应基线接近局部灰度本身，无法区分
  "目标亮"和"背景整体亮"。

## 2. 按数据集调阈值（说明 k 与尺度的耦合）

| 方法 | 数据集 | k | Pd(%) | Fa(每图) | IoU(%) | 顶帽适配基线（Pd / Fa / IoU） |
|---|---|---|---|---|---|---|
| MPCM | NUAA-SIRST | 8 | 95.32 | 0.58 | 41.83 | 98.49 / 0.50 / 53.56 |
| MPCM | IRSTD-1k | 20 | 79.46 | **3.31** | **20.88** | 70.71 / 3.29 / 14.46 |
| MPCM | NUDT-SIRST | 3 | 90.16 | 24.98 | 3.65 | **90.37 / 4.18 / 22.51** |
| LCM | NUAA-SIRST | 12 | 41.27 | 0.86 | 11.40 | 98.49 / 0.50 / 53.56 |
| LCM | IRSTD-1k | 8 | 28.62 | 2.50 | 4.45 | 70.71 / 3.29 / 14.46 |
| LCM | NUDT-SIRST | 5 | 37.78 | 5.05 | 4.61 | 90.37 / 4.18 / 22.51 |

- MPCM 在 IRSTD-1k 上把 `k` 提到 20 后，Fa 从 14.71 压到 **3.31**、IoU 从 10.79
  升到 **20.88**，三项综合优于顶帽适配基线（Pd 79.46 vs 70.71、Fa 3.31 vs 3.29、
  IoU 20.88 vs 14.46）；但在 NUDT-SIRST 上把 `k` 降到 3 换 Pd 90.16，虚警暴涨到
  **24.98/图**，而顶帽适配以 4.18 的 Fa 拿到 90.37 的 Pd——**阈值与尺度必须联合
  调，单独改 k 会顾此失彼**。
- LCM 无论如何调 k 都找不到 Pd/Fa 平衡点：压到 Fa≈1/图时 Pd 只剩 28~41%。

## 3. 与合成场景的对照：一条方法论教训

在 `projects/ir_small_target/demo_local_contrast.py` 的云杂波合成图上，MPCM 的
信杂比增益 **SCRG 28.69 dB** 远高于顶帽 **6.42 dB**，LCM 反而是 **−2.13 dB**。
真实数据集却给出更复杂的图景：MPCM 确实在 Pd 上有优势，但虚警与 IoU 未必赢；
而合成图上"看起来很差"的 LCM 在真实数据上也没有任何可用工作点。
**结论：合成场景可用于验证算子的物理性质（亮/暗对称、阶跃边缘抑制），不能
用来排序真实数据集上的方法优劣。**

## 4. 复现命令

```bash
# MPCM 统一超参 / 适配超参
python -m projects.ir_small_target.dataset_eval --method mpcm --k 8 --dataset all
python -m projects.ir_small_target.dataset_eval --method mpcm --k 20 --dataset IRSTD-1k
python -m projects.ir_small_target.dataset_eval --method mpcm --k 3  --dataset NUDT-SIRST

# LCM 统一 / 适配（高虚警与低检出率对照）
python -m projects.ir_small_target.dataset_eval --method lcm --k 3 --dataset all
python -m projects.ir_small_target.dataset_eval --method lcm --k 12 --dataset sirst_aug
```

理论公式与实现细节见 `projects/ir_small_target/patch_contrast.py`；
Chen C L P et al., *A local contrast method for small infrared target detection*,
IEEE TGRS 52(1): 574–581, 2014；Wei Y T, You X G, Li H,
*Multiscale patch-based contrast measure for small infrared target detection*,
Pattern Recognition 58: 216–226, 2016。
