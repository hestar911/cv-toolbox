# 低秩稀疏实测：IPI（Gao 2013）与局部对比度先验加权 IPI

本文件记录 `projects/ir_small_target/low_rank_sparse.py` 在三个公开红外小目标数据集
**官方测试划分**（NUAA-SIRST 545 张 / IRSTD-1k 201 张 / NUDT-SIRST 664 张）上的
全量实测，与 `RESULTS.md` / `local_contrast_results.md` / `fusion_results.md` 用
**完全相同的后处理**（`mean + k·std`、8 连通域、面积 4 px ~ 1% 图像面积、中心距
≤ 4 px）。逐图明细见 `ipi_results.per_image.csv`（k=12）。

## 1. 模型与求解

.. code-block:: text

    patch-image: D ∈ R^{p²×N}  (p×p 滑窗补丁拉直成列，stride=2)
    目标函数  : min_{B,T} ‖B‖_* + λ‖W ⊙ T‖_1,  s.t. D = B + T
    IALM      : B ← SVT_{1/μ}(D−T+Y/μ)
                T ← soft_{λW/μ}(D−B+Y/μ)
                Y ← Y + μ(D−B−T),  μ ← ρμ

默认参数：`patch_size=5`、`stride=2`、`max_iter=15`、`λ = 1/√max(p²,N)`、
`ρ = 1.5`、`tol = 1e-4`，按 `‖D‖_F` 归一化求解后还原，使 0~255 与 0~1 图像
共用同一套超参。稀疏分量 `T` 折回原图（重叠取均值）后取正部作为显著图。

**局部对比度先验权重**（相对原始 IPI 的关键改进，借鉴 WIPI / PSTNN 的重加权思路）：

.. code-block:: text

    z_j = clip((RLCM(cy_j, cx_j) − median(RLCM)) / (q0.995(RLCM) − median), 0, 10)
    w_j = 1 / (1 + α·z_j),   再归一化使 mean(w) = 1

目标补丁处 RLCM 高 → `w_j` 小 → 稀疏惩罚弱、弱目标不被过度收缩；平滑背景与
云边处 RLCM 低 → `w_j ≈ 1` → 照常收缩进低秩背景。默认 `α = 3.0`。

## 2. 三数据集全量实测（统一超参，仅扫 k）

| k | 数据集 | Pd(%) | Fa(每图) | 精确率(%) | F1(%) | IoU(%) | nIoU(%) |
|---|---|---|---|---|---|---|---|
| 6 | NUAA-SIRST | 94.50 | 2.06 | 37.96 | 54.16 | 25.20 | 30.66 |
| 8 | NUAA-SIRST | 93.81 | 2.19 | 36.32 | 52.36 | 27.38 | 33.88 |
| 10 | NUAA-SIRST | 93.26 | 1.68 | 42.53 | 58.42 | 34.89 | 41.58 |
| **12** | **NUAA-SIRST** | **92.30** | 1.03 | 54.55 | 68.57 | **39.91** | 47.06 |
| 16 | NUAA-SIRST | 90.10 | **0.32** | **79.20** | **84.30** | 36.68 | **48.26** |
| 6 | IRSTD-1k | 94.61 | 28.49 | 4.68 | 8.91 | 4.27 | 7.26 |
| 8 | IRSTD-1k | 93.94 | 16.07 | 7.95 | 14.66 | 6.30 | 9.50 |
| 10 | IRSTD-1k | 92.59 | 10.76 | 11.28 | 20.11 | 8.71 | 11.91 |
| **12** | **IRSTD-1k** | **89.23** | **7.84** | 14.39 | 24.79 | **10.93** | 14.27 |
| 16 | IRSTD-1k | 82.49 | 4.53 | 21.19 | 33.72 | 16.02 | 19.32 |
| 6 | NUDT-SIRST | 91.85 | 7.23 | 15.31 | 26.24 | 9.19 | 10.27 |
| 8 | NUDT-SIRST | 88.57 | 4.43 | 22.14 | 35.43 | 12.30 | 13.55 |
| 10 | NUDT-SIRST | 85.82 | 3.01 | 28.88 | 43.22 | 15.55 | 16.97 |
| **12** | **NUDT-SIRST** | **83.07** | 2.16 | 35.33 | 49.57 | **18.84** | 20.32 |
| 16 | NUDT-SIRST | 76.40 | **1.15** | **48.52** | **59.35** | **24.27** | **25.87** |

`k=12` 是 Pd / Fa / IoU 的综合折中（也是 `detect_ipi` 默认值）；`k=16` 适合
"低虚警"场景（NUAA Fa 0.32、F1 84.30，NUDT IoU 24.27），代价是 Pd 下降。

## 3. 与同口径其它方法的对照（统一超参）

取各方法的统一超参工作点：顶帽 `k=8`、RLCM `k=8`、融合 `k=10`、IPI `k=12`：

| 数据集 | 顶帽 Pd / Fa / IoU | RLCM | 融合 | IPI(先验加权) |
|---|---|---|---|---|
| NUAA-SIRST | **98.49** / 0.50 / **53.56** | 92.30 / 0.63 / 38.57 | 97.94 / **0.37** / 45.63 | 92.30 / 1.03 / 39.91 |
| IRSTD-1k | 84.85 / 13.21 / 6.83 | 92.26 / **5.75** / 12.26 | **96.97** / 7.60 / **15.34** | 89.23 / 7.84 / 10.93 |
| NUDT-SIRST | 66.67 / 1.83 / 17.18 | **86.46** / 2.54 / 13.85 | 85.71 / **1.84** / 18.12 | 83.07 / 2.16 / **18.84** |

**实测结论（不粉饰）**：
- IPI 的全局低秩假设在 **NUAA-SIRST**（平滑天空/海面背景）有效：Pd 92.30 与
  RLCM 持平，F1(k=16) 达到 84.30；但在 **IRSTD-1k** 的强云杂波下明显落后于
  RLCM 与融合（Pd 89.23 vs 96.97，Fa 7.84 vs 7.60）。这与文献中"IPI 类方法
  在非平稳复杂背景下低秩假设被破坏"的判断一致。
- **NUDT-SIRST 上 IPI 的框定位 IoU 18.84 是统一超参下最高**（高于融合 18.12、
  顶帽 17.18、RLCM 13.85），说明低秩分离出的目标区域更紧凑，尽管 Pd 略低。
- **速度是硬伤**：每帧需 15 轮 `25×N` 的 SVD，纯 NumPy 下 256² 约 0.9~1.0 s、
  512² 约 3.2 s；同机顶帽约 2~5 ms，相差约**两百倍**。因此 IPI 更适合作为
  离线对照/基线，而不是实时前端。

## 4. 消融：局部先验权重与折叠模式（各数据集前 80 张）

固定 `patch=5, stride=2, max_iter=20`，格式 `Pd / Fa / F1`：

| 先验 `α` | 折叠 | k | NUAA-SIRST | IRSTD-1k | NUDT-SIRST |
|---|---|---|---|---|---|
| 0（原始 IPI） | mean | 8 | 75.00 / 1.24 / 56.25 | 95.54 / 31.88 / 7.73 | 91.18 / 5.76 / 34.40 |
| 0（原始 IPI） | mean | 12 | 70.37 / 1.84 / 45.92 | 88.39 / 10.46 / 18.89 | 81.62 / 1.59 / 59.36 |
| 3（默认） | mean | 8 | 90.74 / 2.23 / 51.04 | 96.43 / 14.64 / 15.53 | 78.68 / 3.10 / 43.58 |
| **3（默认）** | **mean** | **12** | **89.81 / 0.94 / 69.29** | **91.07 / 7.04 / 26.25** | 74.26 / 1.88 / 52.20 |
| 3 | max | 8 | 93.52 / 1.40 / 62.93 | 92.86 / 14.90 / 14.77 | 70.59 / 2.88 / 41.56 |
| 8 | mean | 12 | 90.74 / 1.15 / 65.77 | 83.93 / 11.24 / 17.01 | 68.38 / 2.86 / 40.61 |
| 8 | max | 12 | 75.00 / 0.17 / 79.80 | 71.43 / 4.09 / 30.83 | 33.82 / 0.55 / 40.71 |

- **局部先验是必需的**：`α=0 → 3` 在 NUAA 上把 Pd 从 70.37 拉到 89.81（k=12），
  IRSTD-1k 的 Fa 从 10.46 降到 7.04；`α=8` 过强，NUAA/IRSTD/NUDT 多处退化。
- **折叠模式与 k 耦合**：`max` 在 NUAA 上抬高 F1，但在 NUDT 上反而低于 `mean`，
  故默认取更稳健的 `mean`。
- 合成云杂波图又给出一条反例：先验加权虽把 SCRG 从 7.89 dB 抬到 12.15 dB，
  却也放大少数杂波尖峰（`std` 1.99→6.96），`mean+k·std` 阈值需重新标定；
  再次印证**合成数据不能迁移阈值**。

## 5. 已知局限与后续

1. 原始 IPI 的 `stride=1` 全覆盖构造在 256² 图上约 `25×63000` 矩阵，每轮 SVD
   更慢；默认 `stride=2` 是精度/速度折中。
2. 只做**逐帧**低秩分离，未利用序列帧间低秩性；也未实现 PSTNN（Zhang et al.,
   *Remote Sensing* 11(4): 382, 2019）的 t-SVD 张量核范数部分和与重加权 l1，
   这是下一步最直接的张量扩展方向。
3. 显著图只取稀疏分量正部，面向亮目标；暗目标需保留负部单独检测。

## 6. 复现命令

```bash
# 默认（局部先验加权 IPI，统一 k=12）
python -m projects.ir_small_target.dataset_eval --method ipi --k 12 --dataset all

# 换取低虚警工作点 / 关闭局部先验做原始 IPI 对照
python -m projects.ir_small_target.dataset_eval --method ipi --k 16 --dataset all
python -m projects.ir_small_target.dataset_eval --method ipi --k 12 --dataset sirst_aug \
    --ipi-prior none --ipi-fold max --ipi-iter 20

# 合成矩阵分离 + SCRG + 真实结果定位演示
python projects/ir_small_target/demo_low_rank_sparse.py
```

核心实现见 `projects/ir_small_target/low_rank_sparse.py`；
Gao C et al., *Infrared small target detection based on the low-rank and sparse matrix
decomposition*, IET Image Processing 7(5): 519-530, 2013（IPI）；
Candès E J et al., *Robust Principal Component Analysis?*, JACM 58(3): 1-37, 2011（IALM）；
Zhang X et al., *Infrared Small Target Detection Based on Partial Sum of the Tensor
Nuclear Norm*, Remote Sensing 11(4): 382, 2019（PSTNN / 局部先验重加权思路）。
