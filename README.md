# cv-toolbox

[![CI](https://github.com/hestar911/cv-toolbox/actions/workflows/ci.yml/badge.svg)](https://github.com/hestar911/cv-toolbox/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/deps-NumPy%20only-013243?logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

**计算机视觉算子工具箱** —— 用纯 NumPy 手写实现传统 CV、目标检测后处理与多目标跟踪的核心算子。

这个仓库的定位是**求职作品集**：不是为了替代 OpenCV，而是把视觉流水线里每个环节的
数学原理落到代码上，证明"我理解算法内部在做什么"，而不只是会调 API。

---

## 为什么手写而不是调 OpenCV

| 只用 OpenCV | 本仓库 |
|-------------|--------|
| `cv2.GaussianBlur(img, (5,5), 1.0)` | 能解释核怎么构造、为什么可分离、边界怎么补 |
| `cv2.Canny(...)` | 能写出 NMS 的方向量化与双阈值滞后连接 |
| `cv2.HoughLines(...)` | 能推导 (ρ,θ) 点—线对偶、实现参数空间投票 |
| `cv2.dnn.NMSBoxes(...)` | 能手推 IoU、实现抑制逻辑与 Soft-NMS 衰减 |
| `cv2.cornerSubPix(...)` | 能写出"梯度正交"的法方程，解释为什么不能用二次曲面拟合鞍点 |
| `cv2.calibrateCamera(...)` | 能推导绝对二次曲线约束、从单应分解位姿、手写 LM 最小化重投影误差 |
| `cv2.findFundamentalMat(...)` | 能写出归一化 8 点法的设计矩阵、解释为什么要强制秩 2、实现 Sampson 距离与自适应 RANSAC |
| `cv2.recoverPose(...)` | 能推导 `E=[t]×R` 的 4 组分解，并用 cheirality 而非残差来选解 |
| `cv2.solvePnP(...)` | 能写 6 点 DLT 的线性方程、说清代数误差与像素误差的差别、接 LM 与 RANSAC |
| `cv2.stereoRectify(...)` | 能推导"极点在无穷远"的共同朝向，解释右相机为什么是 `A·Rᵀ`、以及 `Z=fB/d` 的误差传播 |
| `cv2.calibrateHandEye(...)` | 能用 Kronecker 积把 `AX=XB` 化成齐次线性方程，并指出单轴运动时的不可观方向 |
| 各类 SORT 实现 | 能手写匈牙利算法做二分图匹配，并推导卡尔曼预测/更新与马氏门控 |

面试时这两种能力的差别，通常就是"用过"和"懂"的差别。

## 能力覆盖

按岗位技能点组织（对应视觉算法工程师常见 JD）：

| 技能点 | 对应模块 | 关键函数 |
|--------|---------|---------|
| 图像滤波 | `vision.filters` | 均值/高斯（可分离）/中值/双边/锐化 |
| **二值化阈值** | `vision.threshold` | Otsu 大津法、局部均值、Sauvola（积分图 O(1)） |
| 形态学处理 | `vision.morphology` | 腐蚀、膨胀、开闭运算 |
| 轮廓检测 | `vision.morphology` | 连通域标记（并查集两遍扫描）+ 外接框 |
| 边缘检测 | `vision.edges` | Sobel 梯度、Canny（**可接 Otsu 自动阈值**）、LoG |
| **角点检测** | `vision.corners` | Harris / Shi-Tomasi、X 角点四象限校验、**亚像素精化（梯度正交）** |
| **相机标定** | `projects/camera_calib` | 归一化 DLT 单应、张正友内参、LM 重投影优化、**5 参数 Brown–Conrady 畸变（k1,k2,p1,p2,k3）**、牛顿法去畸变 |
| **多视图几何** | `vision.geometry` | 归一化 8 点法、本质矩阵分解、三角化、PnP（DLT/LM/RANSAC）、立体矫正、AX=XB |
| **最小配置求解器** | `vision.minimal_solvers` | **5 点法本质矩阵**（10 阶 action matrix）、**P3P**（Grunert 四次多项式）、**EPnP**（4 个控制点 + O(n) 零空间 + 批量 GN）、**广义相机 gP3P**（非共点射线 + 消元到 8 次多项式 + RANSAC）、**已知旋转轴 2 点 PnP**（重力先验 `R w = c` + 深度线性/二次方程 + RANSAC）、**广义相机 6 点相对位姿**（15 个六次式 + 150×165 Macaulay → 64 维商环） |
| **光束法平差与 SfM** | `vision.sfm` | **Schur 补 LM + 解析 Jacobian + Huber IRLS**、多视图三角化、Umeyama 相似对齐、**增量式 SfM**（5 点法初始化 + P3P 注册 + 联合 BA） |
| **Hough 变换** | `vision.hough` | 直线投票、**圆检测（含梯度约束）**、峰值提取、线段还原 |
| **模板匹配** | `vision.matching` | NCC 响应图（FFT / 直接卷积双路径）、多尺度、峰值抑制 |
| 目标检测后处理 | `vision.detection` | IoU 矩阵、NMS、Soft-NMS |
| 检测评测 | `vision.detection` | AP / mAP（COCO 风格 all-point 插值） |
| 多目标跟踪 | `vision.tracking` + `projects/motion_detect` | 匈牙利匹配、IoU Tracker、**卡尔曼滤波 + 完整 SORT + 外观级联（DeepSORT）+ 128 维 ReID 可插拔特征与 λ 加权混合代价** |
| 跟踪评测 | `projects/motion_detect` | MOTA / IDSW / Frag / MT / ML |
| 图像质量指标 | `vision.metrics` | MSE / MAE / PSNR / SSIM（超分、去噪评测） |
| 基础算法功底 | `algobox.*` | 并查集、堆、排序、二分、图算法、DP |

> `algobox` 子包是配套的通用算法集合（零依赖），服务于"笔试/面试手撕"场景；
> `algobox.vision` 是本仓库的主线。

## 快速开始

```bash
git clone https://github.com/hestar911/cv-toolbox.git
cd cv-toolbox
pip install numpy        # 唯一必需的依赖

# 跑测试（377 个用例）
python -m unittest discover -s tests -t .
# 或：pytest tests -q
# CI 用 scripts/run_tests.py：失败时把用例名写成 check-run 注解，便于定位

# 跑完整视觉流水线演示
python examples/demo.py
```

`demo.py` 会在一张合成图上依次演示：加噪 → 去噪 → 阈值分割 → 形态学清洗 →
连通域定位 → Canny → Hough 直线 → NMS → AP 评测 → 多帧跟踪，并打印每一步的
量化结果（例如中值滤波把 PSNR 从 18.1 dB 提到 28.7 dB）。

```bash
# 光照不均下的定位：阈值怎么选、模板匹配怎么抗曝光、圆检测怎么加速
python examples/demo_measure.py
```

`demo_measure.py` 用一张"左暗右亮"的零件图直观测出全局 Otsu 的失效方式
（左半前景 1.6% / 右半 98.9%），再对比局部阈值、NCC 定位与 Hough 圆的精度。

## 在真实数据集上的实测结果

合成数据只能证明"算子在理想条件下正确"，真实数据才能说明"方法能不能用"。
`projects/ir_small_target/dataset_eval.py` 把检测器接到三个公开红外小目标数据集
的**官方测试划分**上，用统一口径评测。完整数据与分析方法见
[`projects/ir_small_target/results/RESULTS.md`](projects/ir_small_target/results/RESULTS.md)。

| 数据集 | 测试图数 | 方法 | Pd(%) | Fa(每图虚警) | 精确率(%) | IoU(%) | nIoU(%) |
|---|---|---|---|---|---|---|---|
| NUAA-SIRST | 545 | 全局阈值（基线） | 54.06 | 0.38 | 65.61 | 28.55 | 22.58 |
| NUAA-SIRST | 545 | **顶帽 + CFAR** | **98.49** | 0.50 | 72.62 | **53.56** | **54.83** |
| IRSTD-1k | 201 | 全局阈值（基线） | 43.10 | 7.30 | 8.03 | 2.59 | 7.64 |
| IRSTD-1k | 201 | **顶帽 + CFAR（多尺度）** | **70.71** | **3.29** | 24.11 | **14.46** | **25.30** |
| NUDT-SIRST | 664 | 全局阈值（基线） | 27.41 | 2.78 | 12.32 | 2.94 | 7.88 |
| NUDT-SIRST | 664 | **顶帽 + CFAR** | **90.37** | 4.18 | 23.55 | **22.51** | **32.50** |

只看 Pd 会误判：**Fa 与 Pd 在传统算子上是强耦合的**，因此报告里给出完整的
Pd–Fa 曲线（5 个工作点 × 3 个数据集），而不是挑一个"最优数字"。几条实测结论：

- 顶帽把检测率从 54%/43%/27% 提到 **98%/71%/90%**——"先压掉低频背景"这件事
  比换阈值算法重要得多；
- 结构元尺寸必须与目标尺度匹配：NUDT-SIRST 的目标中位仅 20 px，`size` 从 11 缩到 5
  让 Pd 涨 24 个点；IRSTD-1k 目标跨度 1~1065 px，必须用多尺度，Fa 因此降 75%；
- **这是形态学方法相对深度学习的结构性劣势**——尺寸这个超参只能靠人对着验证集调。

```bash
# 复现（需要 numpy + pillow，数据集路径用 --data-root 指定）
python -m projects.ir_small_target.dataset_eval --dataset all --preset adapted --baseline
```

## 八个完整项目 `projects/`

算法算子之外，仓库里还有八个**端到端小项目**，把算子串成能解决实际问题的流水线，
并用带真值的合成数据 / 公开数据集给出可验证指标。详见 [`projects/README.md`](projects/README.md)。

| 项目 | 解决的问题 | 客观指标 | 对照方法 |
|---|---|---|---|
| [`ir_small_target`](projects/ir_small_target/) | 红外图像中只有几个像素的弱小目标检测 | 合成：云杂波下 **Pd 100% / Fa 0**；真实：NUAA-SIRST **Pd 98.5% / Fa 0.5** | 全局阈值法（NUAA Pd 54%，真实数据见上表） |
| [`doc_scan`](projects/doc_scan/) | 手机拍文档拍成梯形，自动掰正 | 角点误差 **0.04 px**，PSNR 23.4 dB / SSIM 0.91 | 极值角点法 PSNR 14.5 dB |
| [`motion_detect`](projects/motion_detect/) | 固定机位视频的运动目标检测与跨帧关联 | 背景误差 0.70 灰度级，**2 目标 2 轨迹无跳变** | 滑动平均背景（鬼影，虚警 3.2）、帧差法 |
| [`motion_detect/demo_sort`](projects/motion_detect/demo_sort.py) | 遮挡导致检测中断时，跟踪 ID 跳变 | 遮挡 5 帧后 **IDSW 1→0、Frag 1→0** | 纯 IoU 关联（无卡尔曼预测） |
| [`motion_detect/demo_deepsort`](projects/motion_detect/demo_deepsort.py) | 目标在遮挡期间**减速**，位置线索完全失效 | 遮挡 24 帧后 **IDSW 1→0**（IoU 与 SORT 各断 1 次） | 纯 IoU 关联、SORT（无外观特征） |
| [`motion_detect/demo_reid`](projects/motion_detect/demo_reid.py) | 同色不同布局的目标、以及相向交叉时位置线索互换 | 128 维空间特征把同色目标距离 **0.0→1.0**；交叉场景 λ=1 的 IDSW **4→2**，λ 不是越大越好 | 48 维全局 HSV（分不开同色布局）、λ=0 纯位置 |
| [`camera_calib`](projects/camera_calib/) | 相机内参与镜头畸变未知，像素不能当尺子用；广角镜头还有切向畸变与高阶径向项 | 角点 **0.15 px**，内参误差 **fx 0.08% / fy 0.06%**，重投影 RMS **0.165 px**，去畸变 PSNR **21.5→33.4 dB**；广角 5 参数（精确角点，四角偏移 61 px）：**5 个系数全对，RMS 4.6e-14**，仅径向留 0.067 px，理想图 PSNR **17.8→33.3 dB / SSIM 0.866→0.991** | 线性张正友（RMS 0.47 px）、假设无畸变（RMS 0.44 px）、广角只解 k1,k2（残留系统性角点偏差最大 0.50 px）、0.3 px 噪声下 full 的 k3 从 -0.02 跑到 +0.90 |
| [`pose_estimate`](projects/pose_estimate/) | 两视图相对位姿、已知三维点的绝对位姿、相机与机械臂的外参 | 位姿旋转误差 **0.03°**（0.5 px 噪声）、三角化 PSNR 级精度、双目矫正行坐标差 **1.7e-13 px**、手眼 **0.25°/1.6 mm** | 未归一化 8 点法（2 px 噪声下旋转差 4.6 倍）、纯 DLT（噪声下差一个量级）、无 RANSAC（30% 外点直接崩） |
| [`minimal_solver`](projects/minimal_solver/) | 误匹配多时把 RANSAC 采样点数从 8/6 压到 5/4/3；内点够多时换 EPnP 用全部点平均噪声；非共点射线（多相机 rig）怎么用 3 点定位姿；有重力先验时怎么用 **2 点**定位姿；两台 rig 之间没有共同光心时怎么用 **6 对射线**求相对位姿 | 5 点法 E 误差 **2.6e-14**、P3P 旋转误差 **6.8e-08°**、EPnP 无噪声 **1e-11°**；**外点 70% 时 8 点法崩（113°）、5 点法仍 0.19°；外点 70% 时 6 点 DLT 崩（162°）、P3P 仍 0.000°**；EPnP 1 px 噪声下 **4 点 0.64° → 200 点 0.039°**；gP3P 3 条非共点射线无噪声旋转误差 **2.9e-13°**，RANSAC 外点 60% 仍 **0.13°**；已知轴 P2P 无噪声候选 **1e-11°**、P3P 4 解按先验筛后只剩真解（先验角 8e-12° vs 32–60°）、RANSAC 外点 70% **0.06° / 28 ms**（P3P 0.24° / 124 ms）；广义相对位姿 6 点无噪声 **~1e-12°**，精确 180° 可解，单次 ~40–60 ms | 8 点法 / 6 点 DLT（采样成本 w⁸ / w⁶）；EPnP 的外点 ≥70% 档不如 P3P；把非共点射线当中心相机（垂距 0.55 vs 1e-16）；把先验当硬约束、先验偏 2° 时位姿也偏 2.0°（P3P 仍 0.19°） |
| [`sfm`](projects/sfm/) | 多视图位姿与结构各自局部估计、误差互相累积；缺观测与粗差下怎么联合优化 | BA 无噪声扰动 **cost 1.5e5 → 7e-21（10 轮）**、位姿误差 **1.4e-10°**；增量式 SfM（0.5 px 噪声，6 相机×200 点，5 种子）加 BA：**重投影 0.745→0.607 px、旋转 0.21°→0.13°、点 0.0149→0.0108**；无噪声 SfM 拍到机器精度；10% 40 px 粗差下线性 **3.4°**、Huber δ=2 **1.16°**、剔除后 **0.32°** | 不加 BA 的增量式 SfM；线性最小二乘 vs Huber IRLS；缺失观测 0~50% 对照 |

```bash
python projects/ir_small_target/demo.py    # 顶帽 + CFAR 阈值
python projects/doc_scan/demo.py           # 单应变换 + 直线拟合求交
python projects/motion_detect/demo.py      # 背景建模 + IoU 跟踪
python projects/motion_detect/demo_sort.py # 卡尔曼预测 + SORT 两阶段匹配
python projects/motion_detect/demo_deepsort.py # 外观级联（HSV 直方图）+ DeepSORT
python projects/motion_detect/demo_reid.py     # 128 维 ReID + λ 加权混合代价 + 可插拔 CNN 接口
python projects/camera_calib/demo.py       # 角点检测 + 张正友标定 + 5 参数畸变去畸变
python projects/pose_estimate/demo.py      # 对极几何 + PnP + 双目测距 + 手眼标定
python projects/minimal_solver/demo.py     # 5 点法 / P3P / EPnP / gP3P / 已知轴 P2P / 广义相对位姿 6 点 + 采样成本与全点平均对照
python projects/sfm/demo.py                # BA 收敛 / 加不加 BA / 噪声与相机数 / 缺失观测 / Huber
```

## 目录结构

```
cv-toolbox/
├── algobox/
│   ├── vision/           # ★ 主线：视觉算子
│   │   ├── filters.py      滤波（可分离卷积、双边）
│   │   ├── threshold.py    Otsu / 局部均值 / Sauvola
│   │   ├── morphology.py   形态学 + 连通域 + 外接框
│   │   ├── edges.py        Sobel / Canny（含 Otsu 自动阈值）/ LoG
│   │   ├── corners.py      Harris / Shi-Tomasi + X 角点校验 + 亚像素精化
│   │   ├── geometry.py     基础/本质矩阵、三角化、PnP、立体矫正、手眼标定
│   │   ├── minimal_solvers.py 5 点法本质矩阵、P3P、EPnP、广义相机 gP3P、已知旋转轴 P2P、广义相机 6 点相对位姿（最小配置求解器）
│   │   ├── sfm.py          光束法平差（Schur 补 LM）、多视图三角化、增量式 SfM
│   │   ├── hough.py        Hough 直线 + 圆检测
│   │   ├── matching.py     NCC 模板匹配（FFT/直接双路径）+ 多尺度
│   │   ├── detection.py    IoU / NMS / AP / mAP
│   │   ├── metrics.py      PSNR / SSIM
│   │   └── tracking.py     匈牙利匹配 + IoU Tracker
│   ├── structures/       # 并查集、LRU、二叉堆
│   ├── sorting/          # 五种排序
│   ├── search/           # 二分及变体
│   ├── graphs/           # Dijkstra、拓扑排序
│   └── dp/               # 动态规划题解
├── projects/             # ★ 八个端到端项目（详见 projects/README.md）
│   ├── ir_small_target/    红外小目标检测：顶帽 + CFAR 阈值
│   │   ├── dataset_eval.py   真实数据集评测（NUAA / IRSTD-1k / NUDT）
│   │   └── results/          实测结果与 Pd–Fa 曲线
│   ├── doc_scan/           文档透视矫正：单应变换 + 直线拟合
│   ├── motion_detect/      运动目标检测：背景建模 + IoU / SORT / DeepSORT / ReID 跟踪
│   │   ├── kalman.py         8 维线性卡尔曼（常量速度模型）
│   │   ├── sort_tracker.py   SORT：预测 + 两阶段匹配 + 马氏门控
│   │   ├── appearance.py     48 维全局 HSV 直方图 + Bhattacharyya + 特征库
│   │   ├── reid.py           128 维可插拔 ReID + 余弦距离 + λ 加权混合代价
│   │   ├── deepsort.py       外观级联 + IoU 兜底（二选一）
│   │   └── track_metrics.py  MOTA / IDSW / MT / ML / Frag
│   ├── camera_calib/       相机标定：张正友 + 5 参数畸变矫正
│   │   ├── calib.py          DLT 单应 / 内参线性解 / LM 精修 / 5 参数 Brown–Conrady + 牛顿法去畸变
│   │   ├── synthetic.py      逆向光线追踪渲染棋盘格（提供真值）
│   │   └── demo.py           六节演示（角点 / 三档标定 / 畸变可辨识性 / 去畸变 / 噪声 / 广角 5 参数）
│   ├── pose_estimate/      多视图几何：对极约束 + PnP + 立体测距 + 手眼标定
│   │   ├── scene.py          带真值的合成场景（两视图 / 深度层 / AX=XB）
│   │   └── demo.py           六节演示（每节都有真值指标与对照方法）
│   ├── minimal_solver/     最小配置求解器：5 点法 + P3P + EPnP + gP3P + 已知轴 P2P + 广义相对位姿 6 点
│   │   └── demo.py           九节演示（采样成本 / 四解歧义 / 外点率扫描 / EPnP / gP3P / 已知轴 P2P / 广义相对位姿 6 点）
│   └── sfm/                增量式 SfM：5 点法初始化 + P3P 注册 + 联合 BA
│       ├── scene.py          带真值的环绕场景 / 缺失观测 / 粗差注入
│       └── demo.py           五节演示（收敛 / 加不加 BA / 噪声与相机数 / 缺失 / Huber）
├── tests/                # 377 个单元测试（含指标、卡尔曼性质、标定精度、几何解析解、SfM 断言、ReID 特征与 λ 混合代价）
├── scripts/
│   └── run_tests.py         CI 用测试入口：失败时把用例名写成 check-run 注解
├── examples/
│   ├── demo.py             端到端流水线演示
│   └── demo_measure.py     光照不均下的定位演示（阈值 / 模板匹配 / 圆检测）
└── .github/workflows/    # CI（2 OS × 3 Python，共 6 个 job）
```

## 模块细节

### 滤波 `vision.filters`

| 函数 | 说明 | 复杂度 |
|------|------|--------|
| `convolve2d` | 通用二维卷积，反射填充，向量化累加 | O(HWk²) |
| `gaussian_blur` | 高斯模糊，**可分离**实现 | O(HWk) |
| `median_filter` | 中值滤波，抗椒盐噪声，保边 | O(HWk log k) |
| `bilateral_filter` | 双边滤波，空间核 × 值域核，保边去噪 | O(HWk²) |
| `unsharp_mask` | 非锐化掩模锐化 | O(HWk) |

### 形态学 `vision.morphology`

腐蚀/膨胀通过 `sliding_window_view` 做零拷贝滑窗，分别取 `all` / `any`；
连通域标记用**两遍扫描 + 并查集**（复用 `algobox.structures.UnionFind`），
支持 4/8 邻域，`bounding_boxes` 输出与 OpenCV `boundingRect` 一致的 `(x, y, w, h)`。

### 边缘 `vision.edges`

Canny 四步齐全：高斯平滑 → Sobel 梯度 → 沿梯度方向的非极大值抑制（按 0/45/90/135°
四个方向量化）→ 双阈值 + BFS 滞后连接。另有 LoG 用于跨尺度斑点检测。

双阈值可以手动给，也可以 `auto_threshold=True` 让 **Otsu 在 NMS 后的幅值图上**
自动定高阈值、低阈值取 `high × low_ratio`。局限写在函数 docstring 里：Otsu 假定
"边缘/非边缘"是两个峰，纹理丰富的图上幅值分布是长尾而不是双峰，自动阈值会偏松。
另外平坦图的幅值只剩浮点残差（~1e-14），Otsu 会把阈值定在残差上导致"满屏边缘"，
代码里显式挡掉了这个退化分支（测试里有对应用例）。

### 角点 `vision.corners`

| 函数 | 说明 |
|------|------|
| `harris_response` | `det(M) − k·trace(M)²`，一个标量打分，带经验常数 `k` |
| `shi_tomasi_response` | `min(λ1, λ2)`，少一个超参，对棋盘格这类对称角点更稳 |
| `corner_peaks` | 相对阈值 + 邻域极大 + 最小间距贪心抑制，按响应降序返回 |
| `filter_x_corners` | 四象限极性校验，剔除棋盘格外边界上的 **T 型交点** |
| `refine_subpixel` | 梯度正交迭代（`cornerSubPix` 同款），全部点批量解 2×2 方程 |

三处值得说的细节：

- **响应函数不是"越大越准"**。棋盘格外边界上有一圈 T 型交点（三格同色、一格异色），
  Shi-Tomasi 响应和真正的 X 角点几乎一样大。按响应取前 N 个必然混进它们，
  而网格标号只要错一个点就整张图作废。结构上的区别只有**极性**：X 角点两条对角线
  同色、相邻异色；T 型交点做不到。所以用四个象限的相对灰度做校验，对旋转/透视/缩放
  都不敏感。
- **亚像素不能靠二次曲面拟合**。角点处灰度是鞍点，二次拟合会退化。`cornerSubPix`
  的做法是解"窗口内所有梯度都垂直于到角点的连线"，这是一个 2×2 线性方程组，
  迭代 3~5 次收敛。实测把 2.4 px 的像素级偏差压到 **0.01~0.05 px**。
- **退化处理**。梯度矩阵秩不足（平坦区/纯边缘）时方程组奇异，这类点保持原坐标不动，
  判据是行列式相对 `trace²` 过小——直接 `solve` 会得到几百像素的乱跳。

### 相机标定 `projects/camera_calib`

张正友标定法手写实现，四步对应四个模块函数：

| 步骤 | 函数 | 关键点 |
|---|---|---|
| 每视角单应 | `homography_dlt` | **Hartley 归一化**：不平移缩放的话设计矩阵条件数上 10⁶，SVD 解不可信 |
| 内参线性解 | `zhang_intrinsics` | 绝对二次曲线 `v_ij` 约束 → 6 元 `B` → 闭式反解 `fx,fy,cx,cy` |
| 外参分解 | `extrinsics_from_homography` | `K⁻¹h` 的三列不正交，SVD 投影回 SO(3)，`det=+1` |
| 重投影优化 | `calibrate` (LM) | 数值雅可比；阻尼项在"高斯-牛顿"与"梯度下降"间自动切换 |

去畸变用**逆向映射**（遍历目标像素 → 反算源坐标 → 双线性取值），正向映射会留空洞。
畸变模型是 **5 参数 Brown–Conrady**：`dist = (k1, k2, p1, p2, k3)`（与 OpenCV 顺序一致，
旧的两参数 `(k1, k2)` 写法仍然接受）。径向因子 `d_r = 1 + k1r² + k2r⁴ + k3r⁶`，
切向项 `2p1xy + p2(r²+2x²)` / `p1(r²+2y²) + 2p2xy` 描述镜头与传感器不平行的一阶效应：

```text
x_d = x·d_r + 2p1xy + p2(r² + 2x²)
y_d = y·d_r + p1(r² + 2y²) + 2p2xy
```

`calibrate(dist_mode=...)` 可选 `"radial2"`（默认，只解 k1,k2）、`"tangential"`
（k1,k2,p1,p2）、`"full"`（全部 5 项）或 `"none"`，未估计的项恒为 0。
模型没有解析反函数：只有径向项时可把径向因子提到左边做不动点迭代
`x ← x_d / d_r`，但加入切向项后 `x_d` 同时依赖 `x,y`，这种迭代会震荡；
`undistort_points` 改用**二维牛顿法**（2×2 解析 Jacobian + 残差回溯），
常规广角 4~6 次迭代到机器精度。

实测（合成数据，有真值，见 `camera_calib/demo.py`）：

| 方法 | fx | fy | cx | cy | RMS/px |
|---|---|---|---|---|---|
| 真值 | 800.0 | 760.0 | 318.0 | 243.0 | — |
| 线性张正友 | 808.6 | 770.1 | 316.6 | 243.5 | 0.473 |
| +LM（不含畸变） | 810.1 | 771.5 | 317.4 | 243.7 | 0.435 |
| **+LM（解 k1,k2）** | **800.6** | **760.5** | **318.5** | **244.3** | **0.165** |

去掉畸变项，RMS 就降不下去——残差里剩下的全是畸变，这就是"为什么必须做非线性精修"。
去畸变后与理想渲染图相比 PSNR 从 21.5 dB 升到 33.4 dB、SSIM 0.911→0.991。

**广角镜头**（`fx=560, fy=540`，`k1=-0.35, k2=0.12, p1=0.0015, p2=-0.0012, k3=-0.02`，
画面四角偏移约 61 px，精确角点 8 视角，见 demo 第六节）：

| `dist_mode` | RMS/px | 结果 |
|---|---:|---|
| `none` | 1.19 | 针孔模型连焦距都被畸变拉偏（fx 577.9 vs 560） |
| `radial2` | 0.067 | 切向与 k3 没建模，残留系统残差；反解到理想角点最大偏 **0.50 px** |
| `tangential` | 2.1e-4 | k1,k2,p1,p2 解到 1e-4 精度，k3 未建模 |
| **`full`** | **4.6e-14** | **5 个系数全部恢复，RMS 回到机器精度** |

去畸变后与无畸变渲染图比：未矫正 PSNR 17.8 dB / SSIM 0.866，径向模型 32.3 dB / 0.988，
全 5 参数 **33.3 dB / 0.991**。但把角点加上 σ=0.3 px 检测噪声后，三个模型 RMS 都是
0.40 px 左右，`full` 的 k3 却从 −0.02 跑到 +0.90——k3 只管 r⁶ 项、与 k1/k2 强共线，
数据撑不起 5 个自由度时它只会拟合噪声；模型阶数要由角点精度与画面覆盖决定。

### 多视图几何与位姿估计 `vision.geometry`

标定解决"一台相机怎么把三维压成二维"，这一模块解决**多视图**的四件事：

| 任务 | 函数 | 数学核心 |
|---|---|---|
| 两视图相对位姿 | `fundamental_8point` / `ransac_fundamental` / `essential_from_fundamental` / `decompose_essential` / `recover_pose` | `x₂ᵀFx₁=0` → 线性解 + 秩 2 投影；`E=K₂ᵀFK₁` 投影到流形 (σ,σ,0)；`E=[t]×R` 的 SVD 分解出 4 组候选 |
| 三维结构 | `triangulate_dlt` / `reprojection_error` | 每个点解 4×4 齐次方程的零空间（批量 SVD） |
| 绝对位姿 | `pnp_dlt` / `pnp_refine` / `pnp_ransac` | 归一化像平面上的 6 点 DLT → LM 最小化像素误差 → RANSAC 抗误匹配 |
| 双目测距 | `rectify_stereo` / `disparity_to_depth` | 共同朝向 `R₁=A, R₂=ARᵀ`，`Z=fB/d` |
| 相机 ↔ 机械臂 | `solve_ax_xb` | `R_A R_X = R_X R_B` 用 `vec(ABC)=(Cᵀ⊗A)vec(B)` 变成齐次线性方程 |

五处只有推导清楚才不会写错的地方：

- **8 点法必须归一化，且必须强制秩 2**。不归一化时设计矩阵列量级 1~10⁶，
  实测在 2 px 噪声下旋转误差是归一化版的 4.6 倍、平移方向误差 18.7 倍。
  秩 2 更不能省：噪声解的 `det F ≠ 0`，对应极线不共点，三角化会直接发散。
- **`E` 只能定到 4 选 1**。`±E` 等价、`[t]×` 只定平移的方向线，所以有 2 旋转 × 2 符号。
  唯一正确的判据是**三角化后点在两个相机前方**（cheirality）；重投影误差挑不出来——
  错误解对平面场景的残差同样接近 0。
- **DLT 的代数误差 ≠ 像素误差**。`‖PX‖` 的残差隐含按深度加权，远处点被放大。
  实测 1 px 噪声下 DLT 旋转误差 0.31°，LM 精化后 0.04°。所以流程固定为
  "线性给初值 → 非线性出精度"。
- **立体矫正的右相机旋转是 `A·Rᵀ`，不是 `A`**。少了 `Rᵀ`，矫正后两相机之间仍剩一个
  旋转，行坐标错开上百像素（本项目第一版实测 118 px）。正确写法下行坐标差 1.7e-13 px。
- **`AX=XB` 的平移方程会秩亏**。`(R_A − I)` 的零空间恒为旋转轴，所有运动都绕同一轴时，
  `t_X` 沿该轴的分量**完全不可观**。必须给 `lstsq` 一个 `rcond` 截断取最小范数解，
  否则 `1e-16` 的奇异值被求逆放大成上万米。另外齐次方程对 `±vec(R_X)` 同时成立，
  取到 `-R` 分支时直接投影会得到既不是 `R` 也不是 `-R` 的东西（误差正好 180°）。

`projects/pose_estimate/demo.py` 的实测（合成数据，全项对真值）：

| 实验 | 结果 |
|---|---|
| 8 点法（无噪声） | Sampson 距离 4e-14 px，`det F = 0` |
| 位姿恢复（σ=0.5 px） | 旋转 0.17°，平移方向 0.13° |
| RANSAC（40% 外点） | 内点精确率 98.6%、召回率 100%，旋转 0.17° |
| 三角化（基线 0.3 m，σ=0.3 px） | 2 m 处 0.01 m；12 m 处 0.18 m（∝Z²） |
| PnP（σ=1 px） | DLT 0.31° → LM 0.04° |
| 手眼标定（无噪声 / 0.3°+2 mm 噪声） | 闭式解 0 / 0.25°、1.6 mm |

### 最小配置求解器 `vision.minimal_solvers`

上一节的 8 点法、6 点 DLT 都是**线性**的：把非线性约束扔掉，解完再投影回去。
这在数据干净时很划算，但 RANSAC 的迭代次数是 `N = log(1−p) / log(1−wᵏ)`，
`k` 是采样点数。外点一多，`wᵏ` 就掉到地板上：

| 内点率 w | 8 点法 | 6 点 DLT | 5 点法 | 4 点 EPnP | 3 点 P3P | 2 点已知轴 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.9 | 13 | 10 | 8 | 7 | 6 | 5 |
| 0.7 | 117 | 56 | 38 | 26 | 17 | 11 |
| 0.5 | 1,765 | 439 | 218 | 107 | 52 | 25 |
| 0.3 | 105,282 | 9,473 | 2,840 | 850 | 253 | 74 |
| 0.2 | 2,698,339 | 107,931 | 21,584 | 4,314 | 861 | 170 |

（99.9% 置信度所需的采样次数。`k` 每减 1，成本乘一个 `1/w`。最后一列需要已知旋转轴
先验 `R w = c`，位姿从 6 自由度降到 4 自由度。）

最小配置点数由**自由度**决定：`E` 去掉尺度是 5 自由度 → 5 点刚好；位姿 6 自由度、
每点 2 个约束 → 3 点刚好；给了旋转轴先验后位姿只剩 4 自由度 → 2 点刚好。
恰好在最小配置上求解就绕不开多项式方程组：

| 方法 | 函数 | 数学核心 |
|---|---|---|
| 5 点法 | `essential_5point` / `ransac_essential_5point` | 5 个点给 4 维零空间 `E = xE₁+yE₂+zE₃+E₄`；`det(E)=0` 与 `2EEᵀE−tr(EEᵀ)E=0` 共 10 个三次方程；20 个单项式、10 阶 action matrix 的特征值就是 `(x,y,z)` |
| P3P | `p3p` / `bearings_from_pixels` | 三个深度 `s₁,s₂,s₃`，令 `u=s₂/s₁, v=s₃/s₁`，消元得 `u=N(v)/D(v)`，乘 `D²` 得 `v` 的**四次多项式**，最多 4 个实根 |
| EPnP | `epnp`（也可作 `pnp_ransac(solver="epnp")`） | **4 点起、O(n)**：点云压缩成 4 个控制点（质心 + 三个主轴），未知量只有控制点的 12 个相机坐标；`2n×12` 线性系统取 4 维零空间 `c=β₁v₁+…+β₄v₄`；6 个控制点距离约束给 6 个关于 β 的二次方程，用单项式线性化初值 + 4 维阻尼 Gauss–Newton 精化 |
| 广义相机 gP3P | `gp3p` / `gpnp_refine` / `gpnp_ransac` | 每条观测有自己的射线原点 `R X_i + t = o_i + s_i d_i`；3 个距离约束是 3 个二次方程；消元成 8 次一元多项式求根，最多 8 组解；3 点采样 RANSAC + 垂距 LM |
| 已知旋转轴 P2P | `pnp_known_axis` / `pnp_known_axis_refine` / `pnp_known_axis_ransac` | 先验 `R w = c` → `R = Rot(c,θ) R0`，只剩 θ 与 t（4 自由度）；两点投影到 c 得**深度线性方程** `(c·d₀)s₀ − (c·d₁)s₁ = c·(Y₀−Y₁)`，配二次方程 `‖s₀d₀−s₁d₁‖² = ‖Y₀−Y₁‖²` 得 ≤2 组正深度解；2 点采样 RANSAC + 4 维约束 LM |
| 广义相机 6 点相对位姿 | `gen_relpose_6pt` | 两台 rig 各 6 条射线 `R(o1_i+s_i d1_i)+t = o2_i+s'_i d2_i`；给定 `R` 后两射线相交给 6 个关于 `t` 的线性方程，任取 4 条相容（C(6,4)=15 个四元组）得 15 个六次齐次式；固定 4×4 换元避开 180° 奇点，150×165 Macaulay 矩阵秩 101、商环 **64 维**（最多 64 组复解）；64 阶乘法矩阵特征值提取候选，线性解 `t` + GN 精化 + 正深度过滤 |

三处只有推导清楚才不会写错的地方：

- **5 点法不能做 Hartley 归一化**。8 点法能做是因为 `F` 没有任何流形约束，
  `T₂ᵀFT₁` 仍是合法的基础矩阵；但 `E` 必须满足"两个相等奇异值 + 一个零"，而
  Hartley 的 `T` 是带平移的**非相似变换**，`T₂⁻ᵀET₁⁻¹` 一般不在 `E` 的流形上——
  归一化之后真值已经不在方程组的解集里，怎么解都解不对。本仓库第一版照 8 点法的
  习惯加了归一化，结果 60 组随机配置里解出的 `E` 与真值差 0.7（范数意义下 70%）。
- **三点 Kabsch 恒为秩 2，不能靠 `det` 判反射**。三个点必定共面，`H=Σpqᵀ` 的第三个
  奇异值是 0，而零奇异值对应的那对奇异向量 LAPACK 给什么符号是任意的——`det(VUᵀ)`
  在 ±1 之间随机跳。把它当"反射解"扔掉会误杀真值（本仓库第一版 80 组里 30 组返回空），
  翻一下第三列则旋转错 180°。改成用三角形两条边直接构造正交基，`det` 恒为 `+1`。
- **`np.roots` 之前的多项式加法不能用 `+`**。`N²` 是四次而 `−2NDcosγ` 是三次，
  numpy 的多项式数组按系数排列，直接相加会广播报形状不匹配（`(5,)` vs `(4,)`），
  必须走 `polyadd` 零填充。

`projects/minimal_solver/demo.py` 的实测（合成数据，全项对真值）：

| 实验 | 结果 |
|---|---|
| 5 点法（5 组点、无噪声） | 6 个候选，`‖E−E_gt‖` 最小 **2.6e-14**；全部满足 `detE=0` 与 trace 约束 |
| 5 点法 vs 8 点法单次耗时 | 1.34 ms vs 0.24 ms（**5.6×**） |
| P3P（3 点、无噪声） | 旋转误差 **6.8e-08°**、平移 7.1e-09（80 组配置全部有解） |
| P3P 四解歧义 | 3 点给 4 组位姿，第 4 点重投影 4e-11 px vs 30/79/94 px |
| PnP RANSAC 外点 70% | 6 点 DLT **旋转误差 162°、内点 0**（3000 次采样仍失败）；P3P **0.000°、内点 60** |
| 两视图外点 70% | 8 点法 **113°**；5 点法 **0.19°/1.91°** |

结论不只是"最小配置更准"——**精度上两者在内点重拟合后几乎一样**。它买的是低内点率
下的**可行性**，代价是单次求解贵 5~6 倍、且解不唯一必须配 RANSAC。外点率低于 40% 时
线性方法反而更快，工程上要先估内点率再决定用哪个。

#### EPnP：反过来，用全部点把噪声平均掉

5 点法 / P3P 的思路是"采样点越少越好"，适合外点率高的 RANSAC。但当内点已经够多
（常规 PnP 的典型情况）时，问题变成另一个：**怎么利用全部 n 个点**。每次只用 3 个
点会让精度完全受限于那 3 个点；EPnP 把全部点压进一个 `2n×12` 的线性系统里，
代价对 n 只是线性（SVD 的列数固定是 12），精度却按 `~1/√n` 提升：

| 点数 n | 无噪声旋转误差/° | 1 px 噪声旋转误差中位数/° | 单次耗时/ms |
|---:|---:|---:|---:|
| 4 | 7.2e-12 | 0.635 | 7.2 |
| 8 | — | 0.247 | — |
| 16 | — | 0.209 | — |
| 50 | 6.9e-14 | 0.0955 | — |
| 200 | — | 0.0391 | — |
| 1000 | — | — | 8.3 |
| 5000 | — | — | 12.4 |

（合成数据，合成焦距 800 px；1 px 噪声是 12 组种子中位数，且只取同一组前 n 个点，
所以"仅前 4 点"的误差恒为 0.635°。）

EPnP 的求解链条是：点云 → 4 个控制点（质心 `c₁` + 散布矩阵三个主轴
`c_{j+1}=c₁+s_j v_j`）→ 每个点的重心坐标 `α_i`（与位姿无关，算一次）→
线性系统 `M c = 0`（`c` 是 12 维控制点相机坐标）→ 取最小 4 个右奇异向量作零空间
→ 6 个控制点距离约束 `‖(B_j−B_l)β‖²=d_jl²` → 精化 β → Kabsch 对齐四点得 `(R,t)`。
本仓库实现里踩到、且只有推导清楚才写得对的四处：

- **±β 必须都试，不能只试一个符号**。线性方程 `M c=0` 与六个距离约束在 `c→−c`
  下都不变，所以 `β` 与 `−β` 给出完全相同的距离残差；但点云绕相机中心反演是
  `det=−1` 的反射，过一个 Kabsch（强制 `det=+1`）只有一侧能对齐成真正的刚体变换。
  第一版在 β 阶段只留了一个符号，结果一半以上的随机配置返回空或差异 180°。
- **β 的初值不能用"最小范数解取最大特征向量"**。6 个方程对 10 个二次单项式
  `β_iβ_j` 欠定，直接取最小范数再投影到秩 1 对称阵，初值会落进残差 `~1e3` 的
  坏极小值（实测残差 0.014 的真解就在附近却收敛不过去）。改为 EPnP 的标准做法：
  在"某个 β_m 与其他分量相乘"的 4 维子空间上解最小二乘近似（`m=0..3` 各一次）
  得到 4 个初值，补上两变量近似与 4 个 Hadamard 均衡方向，再一起做批量精化。
- **`np.linalg.svd(M)` 在 n≥6 时必须 `full_matrices=False`**。默认 `True` 会生成
  `(2n)×(2n)` 的左奇异矩阵，n=1000 时单次从 **7 ms 变成 97 ms**、n=5000 要 3.5 s；
  但 n=4/5 时 `2n<12`，零空间剩下的 `12−2n` 维只存在于补全后的右奇异矩阵里，
  这时反而必须 `full_matrices=True` 才能拿到 12 行 `vt`——按 `2n<12` 分情况传入。
- **4 点最小配置下的候选筛选**。无噪声时距离约束的局部极小值里既有真解
  （cost~1e-28）也有残差 `~0.1` 的伪解；按最优 cost 的 100 倍截断，再经过 Kabsch
  对齐残差和正深度两道过滤，返回的候选数从 10 个降到 1 个。1 px 噪声的 4 点模拟
  里这个初值集合仍有极小概率错过真实盆地（100 组里 1 组误差 88°），多点时没有出现。

`pnp_ransac` 里 EPnP 作为 `solver="epnp"` 接入（4 点采样，`w⁴`），实测（120 点）：

| 外点率 | 6 点 DLT | 3 点 P3P | 4 点 EPnP |
|---:|---:|---:|---:|
| 20% | 0.000° / 9 ms | 0.000° / 11 ms | 0.000° / 93 ms |
| 40% | 0.000° / 48 ms | 0.000° / 24 ms | 0.000° / 327 ms |
| 50% | 0.000° / 142 ms | 0.000° / 60 ms | 0.000° / 804 ms |
| 60% | 0.000° / 661 ms | 0.000° / 113 ms | 0.000° / 1636 ms |

三种采样内点上再过 LM 后最终精度都是 0.000°——**EPnP 不是"更准的 RANSAC 求解器"**：
外点率上来后它的 4 点采样（`w⁴`）和每轮几轮 GN 都比 P3P 贵，外点 ≥70% 时不如 P3P；
它的定位是常规 PnP 的主力：内点够多时一次吃下全部点，4 点→200 点旋转误差降 16 倍。

#### 广义相机 gP3P：射线原点不再相同

P3P 假设三条观测射线交于同一个光心（原点全是 0）。多相机 rig、镜像式全景相机
里每条射线有自己的原点 `o_i`，模型变成

.. math::

    R X_i + t = o_i + s_i d_i,\\qquad s_i > 0

未知量是 6 自由度位姿 + 3 个深度（9 个），3 点给 9 个方程。要求相机系三点
`c_i = o_i + s_i d_i` 的两两距离等于世界系距离，得到 3 个关于深度的二次方程：

.. math::

    \\|(o_i+s_i d_i)-(o_j+s_j d_j)\\|^2 = \\|X_i-X_j\\|^2

按 Bezout 最多 8 组解。实现不走数值同伦，而是一条闭式消元链：

1. `E_{01}` 对 `s₁` 是首一的：`s₁² = −q1(s₀)s₁ − q0(s₀)`，把一切式子化到
   `R[s₀] ⊕ R[s₀]s₁` 的商环里；
2. `E_{02} − E_{12}` 消掉 `s₂²` 后是 `D s₂ + N = 0`；代回 `E_{02}` 并清分母得
   `P4(s₀,s₁)`；
3. 把 `P4` 约成 `A(s₀)s₁ + B(s₀)`，与 `E_{01}` 的结式是
   `B² − q1 A B + q0 A² = 0`（只含 `s₀`，≤8 次）；
4. 每个实根回代 `s₁,s₂`，Newton 精化并只留正深度 + 机器精度残差，再由
   `_triangle_pose` 对齐三点三角形得到 `(R,t)`。

三处容易写错的地方：

- **`s₂` 的符号**：`D s₂ + N = 0` ⇒ `s₂ = −N/D`，代入 `E_{02}` 得到
  `N² − L N D + Q D² = 0`。第一版写成 `s₂ = N/D` 和 `+LND`，结果是前两个方程
  精确成立、第三个残差 0.26~3.9——只有逐条回代三个原方程才能发现。
- **结式必须在商环里取**：`P4` 要先用 `s₁² = −q1 s₁ − q0` 约成一次再与 `E_{01}`
  求结式；直接对原始 `P4` 取结式会得到 16 次多项式并混入伪根。
- **尺度归一化**：世界点与射线原点同除平均边长 `L`（深度按同比例缩放）后再构造
  多项式，最后 `t × L`。否则 `s₀` 的 8 次多项式系数跨十几个数量级，求根精度掉几个量级。

3 点仍不唯一：demo 的 3 条非共点射线给出 2 组正深度候选（旋转误差 133.0° 和
**2.9e-13°**），第 4 条射线垂距 0.159 vs 1.7e-15 才分开。把非共点射线强行当普通
P3P（原点填 0）也能解出 2 组，但对真实射线的最好垂距是 **0.552**——中心假设下
模型根本没有精确解，不能靠事后精化补救。`gpnp_ransac` 用 3 点采样（`w³`）+ 垂距
内点 + 垂距 LM 精化，实测（80 点、0.2° 方向噪声、阈值 0.10，场景长度单位）：

| 外点率 | 旋转误差/° | 平移误差 | 内点 | 垂距 RMS | 耗时/ms |
|---:|---:|---:|---:|---:|---:|
| 0% | 0.094 | 0.0040 | 80 | 0.0137 | 4 |
| 20% | 0.097 | 0.0035 | 64 | 0.0129 | 13 |
| 30% | 0.107 | 0.0022 | 56 | 0.0123 | 16 |
| 40% | 0.103 | 0.0065 | 48 | 0.0156 | 25 |
| 50% | 0.081 | 0.0026 | 40 | 0.0130 | 44 |
| 60% | 0.132 | 0.0082 | 32 | 0.0123 | 80 |

#### 已知旋转轴（重力先验）的 2 点 PnP：把先验写进方程，而不是事后筛

P3P 的四解只能靠第 4 个点或 RANSAC 打分来分。手机、无人机、车载相机上还有一类
更便宜的信息：IMU 给出的重力方向。先验写成

.. math::

    R w = c

（`w` 是世界系里的“上”方向，`c` 是它在相机系里的方向）。满足它的旋转构成绕 `c`
的一维族 `R = Rot(c,θ) R0`（`R0` 是任一满足 `R0 w = c` 的基准旋转），位姿只剩
4 个自由度：转角 `θ` 与平移 `t`。每个对应点给 2 个约束 → **2 个点就是最小配置**，
RANSAC 采样成本从 P3P 的 `w³` 变成 `w²`。

记 `Y_i = R0 X_i`、`a_i = c·d_i`、`k = c·(Y₀−Y₁)`，两点的观测满足

.. math::

    s_0 d_0 - s_1 d_1 = \\mathrm{Rot}(c,\\theta)(Y_0 - Y_1)

* 两边向 `c` 投影（绕 `c` 的旋转不改 `c` 分量）：`a₀ s₀ − a₁ s₁ = k` —— **深度线性方程**；
* 两边取模：`s₀² + s₁² − 2(d₀·d₁) s₀ s₁ = ‖Y₀−Y₁‖²` —— 深度二次方程。

线性式代进二次式，就是一个关于其中一个深度的一元二次方程（≤2 个正根）。每个根
给出 `Rot(c,θ)(Y₀−Y₁) = s₀d₀ − s₁d₁`；去掉 `c` 分量后是平面内二维旋转，
`θ = atan2(q·(c×p), q·p)`，`t = s₀d₀ − R X₀`。整个求解只有一次 2 次求根，比 P3P 的
四次多项式简单得多。

四处容易写错 / 需要想清楚的：

- **先验是硬约束，误差按 1:1 进位姿**。`R = Rot(c,θ) R0` 里没有别的自由度能吸收
  `c` 的偏差。demo 实测（先验偏 Δ，10 组种子的中位数）：Δ=0.5° → 0.51°、2° → 2.02°、
  5° → 5.05°、10° → 10.24°，而同一批数据上 P3P 稳定在 **0.19°**。它适合 IMU 准
  （约 0.1–0.5°）的平台；不确定时要把 Δ 算进 RANSAC 阈值，或退回 P3P。
- **两个点仍然不唯一**：随机 2 点配置里约 4 成有 2 组正深度解（demo 里两组候选对
  两个点都是机器精度，第 3 个点的角误差 6e-13° vs 6.0°）。所以 `pnp_known_axis`
  也只返回候选列表，要与 RANSAC / 第 3 点配合。
- **反向先验（`c = −w`）不是奇异点**：`_rotation_between` 在 `a·b = −1` 时任取
  一条垂直轴转 180° 作 `R0`；基准的任意性被后面求出的 θ 吸收，解集不受影响。
- **约束精化的旋转必须投到一维族上**：给任意初始旋转 `R`（比如 P3P 的 6 自由度解），
  取测地意义下最近的 `Rot(c,θ)`：`M = R R0ᵀ`，`θ = 2·atan2(c·vee(M−Mᵀ), 1+tr M)`
  （对 `Rot(c,θ₀)` 精确还原 θ₀）。之后 LM 只优化 `(θ, t_x, t_y, t_z)` 4 个量，
  残差是 `(I−ddᵀ)q̂`（量级 = 角误差），因此 `rms` 的单位是弧度。

demo 实测（`projects/minimal_solver/demo.py` 第八节）：

* 2 个无噪声点 → 2 组候选（旋转误差 6.9e-12° / 28.0°），两组都精确满足先验
  （先验角 ~1e-15°）与两点射线约束（角残差 ~1e-13°）；第 3 点把第二组排除（6.0°）。
* 同一批 3 点交给 P3P → 4 组解；按先验角 `angle(Rw, c)` 筛：真解 **8.3e-12°**，
  其余 38.4° / 59.6° / 32.0° → 有先验时第 4 个点都不需要（先验就是消歧器）。
* RANSAC 对照（60 点、0.25° 角噪声、同批外点，阈值 0.01 rad ≈ 8 px @ f=800）：

| 外点率 | P2P 旋转/° | P2P 内点 | P2P 耗时/ms | P3P 旋转/° | P3P 内点 | P3P 耗时/ms |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 0.0354 | 59 | 8.3 | 0.0592 | 59 | 10.5 |
| 20% | 0.1163 | 47 | 11.8 | 0.1407 | 47 | 12.2 |
| 40% | 0.0997 | 35 | 8.7 | 0.2306 | 36 | 23.5 |
| 50% | 0.1408 | 30 | 10.2 | 0.1330 | 29 | 39.1 |
| 60% | 0.0974 | 24 | 22.4 | 0.1372 | 24 | 59.3 |
| 70% | 0.0610 | 18 | 27.6 | 0.2416 | 18 | 124.4 |

先验准的时候它两头都赢：采样从 `w³` 降到 `w²`（外点 70% 的解析迭代 253 → 74 次，
实测耗时 124 → 28 ms），而且旋转被限制在 1 维族里、少 2 个自由度，精度在多数档
也更好（0.035° vs 0.059°）。代价就是上面那条硬约束——先验不准时它会把误差
原样吃进位姿。

#### 广义相机 6 点相对位姿：两台 rig 之间没有共同光心

`gp3p` 解决的是**绝对位姿**（世界点 ↔ 广义射线）。把同样的问题换成**相对位姿**：
两台广义相机各观测 6 个对应点，每个观测是一条射线 `(o_i, d_i)`（每条射线可以
来自 rig 里不同的相机），模型是

.. math::

    R\\,(o^1_i + s_i d^1_i) + t = o^2_i + s'_i d^2_i,\\qquad i=1\\dots 6

`R, t` 把相机 1 系坐标变到相机 2 系。两台 rig 的射线原点坐标是已知的**度量坐标**，
因此 `t` 有绝对尺度（不像本质矩阵只有方向），未知量 6 自由度；每个射线对消去
两个深度后给 1 个约束，所以 **6 对是最小配置**，最多 **64 组复解**
（Stewénius–Oskarsson–Åström–Nistér 2005）。

求解不走数值同伦，而是闭式消元 + 商环特征值：

1. 给定 `R`，两条 3D 射线相交等价于
   `(o2_i − R o1_i − t)·((R d1_i) × d2_i) = 0`，这是关于 `t` 的 6 个线性方程
   （3 个未知量）。任取 4 条相容要求 4×4 增广行列式为零；`C(6,4)=15` 个四元组
   给出 15 个方程。
2. 用四元数 `R = N(q)/(q·q)`（`N` 是 `q` 的二次齐次式）代入并乘去分母，每个方程
   是 `q` 的 **6 次齐次式**。直接取仿射图 `q0=1` 会漏掉 `q0=0` 的 180° 旋转；
   先用固定 4×4 正交换元 `q = M q'` 把图移开奇点，再取 `q0'=1` 得 3 变量 15 个六次式。
3. 每个六次式乘 10 个二次单项式 → 150×165 Macaulay 矩阵；泛型秩 **101**，
   商环基 **64** 个单项式（次数 ≤7）。列均衡后用一次 `lstsq` 把枢轴列约化到基。
4. 由约化表构造 4 个 64×64 乘法矩阵，对线性组合解 64 阶特征值/特征向量，
   用 Rayleigh 商取回齐次坐标、乘回 `q = M q'` 得 `R`；线性最小二乘解 `t`；
   做 6 维 Gauss–Newton 精化并按两侧正深度过滤、去重。

`projects/minimal_solver/demo.py` 第九节实测（合成数据，无噪声）：

| 实验 | 结果 |
|---|---|
| 6 对射线无噪声 | 3 组正深度候选；真解旋转误差 **2.5e-13°**、平移 **1.5e-14**、射线异面距离 **5e-16** |
| 精确 180° 旋转（轴 x / y / z / (1,1,1)） | 旋转误差 **2.0e-12° / 3.8e-11° / 2.5e-14° / 1.3e-14°**，全部可解 |
| 原点 ×1000 + 不同平移 | 旋转误差 **1.8e-14°**，`t` 按 `s t − R shift₁ + shift₂` 还原误差 **1.9e-12** |
| 8 组随机场景 | 正深度候选 1~3 组、真解误差 ~1e-14°，单次 **41~61 ms** |

几处实现上踩过 / 必须想清楚的：

- **换元 `q = M q'` 必须成对做**：方程系数右乘 84×84 换元矩阵 `S`，解出的 `q'`
  还要左乘 `M` 才是原四元数。只做一半等于在 `q'` 坐标里解方程却按原坐标解释，
  普通角度下也可能碰巧收敛到错姿态。
- **为什么不用 Cayley 参数 `w = axis·tan(θ/2)`**：`θ→180°` 时 `|w|→∞`，Macaulay
  矩阵条件数爆炸，精确 π 旋转直接解不出。齐次四元数 + 固定换元把奇点移到测度零的
  超平面上，π 旋转与普通旋转一样能到 `1e-11°` 量级。
- **列均衡不能省**：枢轴块 `C0` 与基块 `C1` 的列范数跨十几个数量级，直接 `lstsq`
  会把条件数放大到 `1e16`；按列范数缩放后再解，等价解差不到 `1e-8`。
- **正深度过滤是必要的**：64 个复解里实测约 12~26 个实解，全部满足 6 对射线的
  代数约束；只有两侧深度都为正的 1~3 个才是物理解——和 P3P 一样，最小配置需要
  RANSAC 或更多射线来消歧。

`gen_relpose_6pt` 只提供 6 点最小解（没有解析 Jacobian 的全点精化，也没有配
RANSAC；单次 ~40–60 ms 让 6 点采样 RANSAC 成本很高，实际更常用 `gpnp_ransac`
或先做匹配筛选）。

### 光束法平差与增量式 SfM `vision.sfm`

前面的三角化与 PnP 都是"局部"估计：一个点只用自己的观测、一台相机只解自己的位姿，
误差互不反馈。BA 把两者放进同一个最小二乘，同时优化 m 台相机位姿与 n 个三维点，
最小化全部观测的重投影误差：

| 函数 | 作用 | 数学核心 |
|---|---|---|
| `bundle_adjust` | 联合优化位姿与结构 | 解析 Jacobian + LM + Schur 补；位姿**左乘扰动** `R'=exp([δω]×)R`、`t'=t+δt`；Huber IRLS |
| `triangulate_multiview` | N 个点 × V 个视图的线性三角化 | 每视角 2 行 `uP₃−P₁`、`vP₃−P₂`，批量 SVD 取最小奇异向量 |
| `align_similarity` | 两个点云间的相似变换 | Umeyama：去质心 → SVD → 强制 det=+1 → `s=tr(D·E)/σ_x²` |
| `incremental_sfm` | 从 uv 轨迹增量重建 | 初始像对（5 点 RANSAC + cheirality + 两视图 BA）→ P3P 注册 → 新轨迹三角化 → 每次注册后联合 BA |

四处只有推导清楚才不会写错的地方：

- **Schur 补的 `S = U − Σ_p W_p V_p⁻¹ W_pᵀ` 是稠密 6m×6m，不是每相机一个 6×6**。
  点块 V 是 3×3 块对角，消去点后，同一台相机内部与**共享同一点的相机对**之间都会产生
  交叉块 `W_{c1,p} V_p⁻¹ W_{c2,p}ᵀ`。按 (相机, 点) 对各自成块会只剩对角块，表现为
  cost 线性缓降、40 轮仍停在中途（第一版实测 0.117，而同配置稠密 LM 10 轮就 1e-25）。
  按点把该点全部相机堆成 `(m,n,6,3)` 的 `W_blk`，再
  `S4 -= einsum("cnik,lnjk->cilj", B, W_blk)` 才与显式 Schur 逐块一致。
- **初始像对必须先两视图 BA，再按阈值筛点**。窄视场 + 0.5 px 噪声下，5 点法的代数解
  旋转可偏 0.77°，用这个 `E` 三角化 150 个点重投影全是 ~4.6 px，按 `max_reproj_error=4`
  筛会整对误杀（只剩 5 个点，初始化直接失败）。候选筛选只查"有限 + 正深度"，选中最佳
  像对后先做一次两视图 BA（残差 0.32 px、旋转误差 0.24°），再按阈值筛点。
- **规范自由度必须固定，且真值要先对齐到固定相机**。单目 BA 有 7 个不可观自由度
  （旋转 3、平移 3、全局尺度 1）。默认固定 0 号相机，无观测的相机也自动视为固定；
  固定 0 号相机意味着解只能在 `R₀=I, t₀=0` 的切片上达到零代价——`make_orbit_scene`
  末尾把整个场景变换到 0 号相机系，否则真值 cost 停在 150 而不是 1e-24。尺度方向由
  LM 阻尼保持在初值附近，不做显式归一化。
- **Huber 对二维残差模长做 IRLS**：`‖r‖≤δ` 权重 1，否则 `w=δ/‖r‖`，`√w` 同时缩残差
  与 Jacobian，cost 用 `δ(‖r‖−δ/2)`。它把 10% 的 40 px 粗差从平方项降成线性：
  旋转从 3.4° 降到 1.2°、点 RMS 减半，但真正干净的做法仍是先剔外点（0.32°）。

`projects/sfm/demo.py` 的实测（合成数据，全项对真值）：

| 实验 | 结果 |
|---|---|
| BA 从扰动初值（无噪声、4 相机×80 点） | cost **1.5e5 → 7e-21（10 轮）**，旋转误差 3.02° → **1.4e-10°**，实际 19 轮收敛 |
| 增量式 SfM 加/不加 BA（0.5 px，6 相机×200 点，5 种子） | RMS 0.745→**0.607 px**；旋转 0.208°→**0.131°**；点 RMS 0.0149→**0.0108** |
| 噪声扫描 0 / 0.25 / 0.5 / 1 / 2 px（5 相机×150 点） | 旋转 0 → 0.044° → 0.087° → 0.178° → 0.453°（≈线性） |
| 缺失观测 0→50%（保留 52%） | 仍 6/6 注册、150/150 点；旋转 0.052°→0.136°，点 0.0086→0.0277 |
| 10% 观测平移 40 px | 线性 3.41°；Huber δ=2 1.16°；已知外点剔除 0.32° |

### 阈值 `vision.threshold`

三种方法对应三种光照条件：

| 函数 | 判据 | 适用 |
|---|---|---|
| `otsu_threshold` | 直方图类间方差最大 | 光照均匀、双峰明显 |
| `local_mean_threshold` | `I > 邻域均值 + c` | 光照缓慢变化 |
| `sauvola_threshold` | `I > 2μ − T_sauvola`（亮前景） | 光照不均 + 噪声大 |

两个容易写错的地方，代码里都做了处理并加了注释：

- **`R` 不能盲抄 128**。Sauvola 的 `σ/R` 是归一化项，`R` 应取"对比度量级"（≈对比度/2）。
  低对比度图（红外、背光照片）若仍取 128，`σ/R→0`，阈值退化为 `μ(1±k)`，直接大面积漏检。
- **符号约定**。OpenCV `ADAPTIVE_THRESH_MEAN_C` 用 `mean − C`，那是给深色文字配
  `THRESH_BINARY_INV` 的；照抄去检亮目标会把**整片平坦背景**判成前景。本仓库统一为
  `mean + c`（亮目标），对应 OpenCV 取 `C = −c`。

局部均值和方差都走积分图，512×512 + 31×31 窗口耗时 16 ms。

### Hough `vision.hough`

标准 (ρ, θ) 参数空间投票。核心向量化技巧：一次 `np.outer` 算出所有边缘点 × 所有角度
的 ρ 值，再用 `np.bincount` 批量累加，避免逐点 Python 循环。`hough_line_segments`
把检测结果与图像边界求交，还原成可直接绘制的线段端点。

`hough_circles` 把参数空间扩到三维 `(a, b, r)`。两条路径：全角度投票（每个边缘点投
180 票）与**梯度约束投票**（圆心必在梯度法线上，每点只投 2 票）。后者快一到两个数量级，
但法线方向会被背景自身的亮度梯度污染——实测在 0.56 灰度/像素的光照梯度下圆心偏约 2 px，
所以强梯度场景要先高通抑背景。

### 模板匹配 `vision.matching`

归一化互相关对增益和偏置都不变（`I → aI+b` 时 NCC 不变，SSD/SAD 直接失效）。
三处工程细节：

- **双路径**：小模板按行分块累加；大模板走 FFT。512² 图配 64² 模板从 2273 ms 降到 32 ms
  （72 倍），两条路径的结果误差 8e-15，测试里有交叉验证。
- **口径一致性**：卷积需要 *valid* 窗口（输出缩小），而阈值模块的局部统计是 *居中* 窗口
  （输出同尺寸）。两者混用会让分子分母错开半个窗口——测试里用暴力实现逐像素比对锁死。
- **多尺度**：模板按比率重采样后各跑一次，再把坐标映射回原图，跨尺度用中心距离去重。

### 检测 `vision.detection`

- `iou_matrix`：广播实现 N×M 一次性求解，避免双层循环；
- `nms`：按分数降序 + IoU 抑制，返回保留下标；
- `soft_nms`：用高斯衰减代替硬删除，缓解密集场景误删；
- `average_precision`：预测按分数排序后与真值贪心匹配，构建 PR 曲线并做
  all-point 插值积分（COCO 口径）。

### 跟踪 `vision.tracking`

`linear_assignment` 是带势函数的匈牙利算法 O(n³)，自动处理行列不等的情况
（内部转置）。`IoUTracker` 在其上实现 SORT 的关联逻辑：IoU 阈值过滤 +
新目标建轨 + `max_age` 淘汰。

`projects/motion_detect/` 里另有**完整 SORT** 实现，与上面的简化版对照：

| 组件 | 作用 | 关键设计 |
|---|---|---|
| `kalman.KalmanBoxFilter` | 8 维常量速度模型，遮挡期间外推位置 | 协方差用 **Joseph 形式**更新，数百帧后仍对称正定 |
| `sort_tracker.SORTTracker` | 预测 → 两阶段匹配 → 生命周期管理 | 已确认轨迹先匹配；**马氏距离门控**挡掉"位置离谱但 IoU 尚可"的配对 |
| `track_metrics` | MOTA / IDSW / MT / ML / Frag | 逐帧 IoU 匹配后按 GT 身份累计 ID 跳变 |
| `appearance` / `reid` | 外观描述子：48 维全局 HSV 与 128 维空间直方图 | 后者 ``4×4`` 块 × H/S 各 4 bin，L2 归一化；前者分不开的同色不同布局，后者距离达 1.0 |
| `deepsort` / `reid.HybridReIDTracker` | 关联：外观级联二选一 vs λ 混合代价 | ``C = λ·d_app + (1−λ)·d_motion``，外观=余弦距离/2、位置=马氏距离²/门限（截断到 1），可插拔 ``extractor`` 接受 CNN/ONNX 的 128 维输出 |

### 指标 `vision.metrics`

PSNR 由 MSE 取对数；SSIM 用 11×11 高斯窗做局部统计，实现亮度/对比度/结构三项比较，
与 Wang 2004 原论文口径一致。

## 设计取舍与已知局限

主动写清楚边界，比包装成"完美方案"更靠谱：

- **纯 NumPy，无 GPU**：目标是教学与原理验证，不追求产线吞吐。真实项目用
  OpenCV / PyTorch 更快。
- **未接入深度学习**：不包含 YOLO/ResNet 等模型推理；`detection` 只做**后处理与评测**，
  可直接接任意模型的输出框。真实红外数据集上的 IoU 明显低于分割网络，且这是
  "输出矩形框 vs 输出像素掩码"的口径差异，**不可直接横向比较**（详见 RESULTS.md 第 6 节）。
- **传统算子的超参必须按场景标定**：顶帽结构元尺寸与阈值系数 k 都要对着验证集调，
  没有跨数据集通用值。这是它相对深度学习的结构性劣势，实测见 RESULTS.md 第 3、4 节。
- **Canny 的自动阈值只在简单结构上可靠**：Otsu 假设幅值直方图双峰，纹理图上会偏松；
  工业检测仍建议手动标定双阈值。
- **畸变模型是 5 参数多项式 Brown–Conrady**：不是鱼眼的等距/立体投影模型，接近 180°
  的超广角仍有模型外残差；`k3` 与 `k1/k2` 强共线，8 视角 + 0.3 px 角点噪声下 `full`
  的 k3 估计会完全失真（RMS 却不降），因此默认只解 `k1,k2`，广角且角点足够准、
  靶标铺到画面四角时再用 `dist_mode="full"`。切向 `p1,p2` 只是一阶模型，不能标定出
  镜头-传感器的物理安装角。
- **棋盘格标号依赖"正立拍摄"**：`label_checkerboard` 用四极点 + 单应反查，只处理靶标
  大致正立的情形；翻面拍摄需要 OpenCV `findChessboardCorners` 那种基于角点黑白极性
  的自动消歧。
- **标定是平面靶标**：只能约束到平面单应能覆盖的自由度，不能标定卷帘快门。
- **SSIM 未做多尺度**：MS-SSIM 未实现。
- **卡尔曼是线性模型**：只建模匀速运动，目标急转弯/加速时会外推失准。非线性场景
  需换 EKF/UKF。`deepsort.py` 用的是 48 维手工 HSV 直方图（无空间信息，同色不同
  布局分不开）；`reid.py` 把它扩到 128 维空间直方图并做了 λ 加权混合代价，但
  **默认特征仍是手工的，不是 CNN ReID**——同款衣服不同人、严重形变、跨摄像头
  视角变化都会失效。CNN 只留在 `extractor` 接口层（可注入 ONNX/PyTorch 的 128 维
  输出），核心算法保持零依赖；λ 是全局常数，不随证据质量自适应，实测减速遮挡
  场景里 λ=0 反而优于 λ=1（重现帧外观被灰色遮挡条污染），交叉场景里 λ=1 才占优。
- **单目尺度不可观**：从 `E` 恢复的 `t` 只有方向（单位向量），平移的真实长度必须靠
  已知基线或外部测距给出。三角化与 PnP 的尺度则依赖 `K` 的准确度。
- **最小配置求解器的边界**：广义相机绝对位姿有 `gp3p`（3 条非共点射线、最多 8 组解）
  与 `gpnp_ransac`，广义相机**相对位姿**有 `gen_relpose_6pt`（两台 rig 各 6 条对应
  射线，最多 64 组复解、正深度过滤后 1–3 组）；但它只给最小解，没有 RANSAC / 全点
  精化，单次 40–60 ms 使 6 点采样 RANSAC 成本很高，实际仍依赖匹配筛选或更好的初值。
  固定换元图 `q = M q'` 在极少数恰好落在 `q0'=0` 超平面上的旋转上仍是奇异的
  （测度零，不是旋转不变构造）。
  无先验时 P3P / gP3P 的多解歧义仍靠“更多点 + RANSAC 打分”；有旋转轴先验时可用
  `pnp_known_axis`（先验写进方程、2 点即最小配置），或拿 `angle(Rw, c)` 筛 P3P 的解，
  但先验是硬约束、误差按 1:1 进位姿（先验偏 2° 时位姿也偏 2.0°，P3P 仍 0.19°），
  只适合 IMU 较准（约 0.1–0.5°）的场景；`pnp_known_axis_ransac` 的阈值是**角误差**
  （弧度）且精化用数值 Jacobian 的 4 维 LM。`gp3p` 的消元假设一般位置配置：射线
  近似退化或世界点接近共线时 `A(s₀)≈0` 的根会被跳过；`gpnp_ransac` 的阈值是
  **垂距**（与场景同单位），换到未知尺度场景时需按场景/焦距换算，且目前没有解析
  Jacobian（用数值 Jacobian 的通用 LM）。EPnP 的 β 求解用近似初值 + 批量
  Gauss–Newton 而非解析消元，在 4 点最小样本且噪声大时可能漏掉真实盆地（1 px 噪声
  100 组 4 点模拟里 1 组误差 88°）；它的 RANSAC 采样（4 点 + GN）在外点 ≥70% 时
  比 P3P 慢且不划算，适合内点较多、需要全点平均的常规 PnP。
- **5 点法陡峭于数值条件**：零空间 4 维基对输入量级敏感，`K` 空白或焦距差异极大
  （>10×）时 10 阶 action matrix 的特征值会成对变复数，候选数骤降。工程上应先
  把点转到归一化相机坐标，本模块就是这么做的，但没有做进一步的"尺度平衡"。
- **SfM 是"轨迹输入、定内参"的简化版**：`incremental_sfm` 直接吃 2D 轨迹
  （相机×点×2），不做特征检测/匹配，也不优化相机内参或径向畸变（所有视图共享同一个
  `K`）；只处理已标定、无畸变、有共同可见点的有序集合，没有全局回环与重定位，
  单目尺度由初始像对基线归一化（不是真实米制）；鲁棒核只有 Huber IRLS，
  外点率高的观测仍应先经 RANSAC/阈值剔除（10% 粗差下 Huber 仍留 1.2° 偏差）。
- **立体矫正不统一焦距**：只矫正朝向，两相机内参不同时还需 Bouguet 的 `alpha` 处理；
  也未做视差图计算（SGBM 那一类），`disparity_to_depth` 只负责几何换算。
- **项目指标的双重来源**：`ir_small_target` 有真实数据集结果（RESULTS.md）与合成数据
  结果（demo.py）两套，注意区分；`doc_scan` 与 `motion_detect` 的指标仍来自自建
  合成数据——真值可控、结论可复现，但不代表任意实拍场景的表现。

## 后续计划

- [x] 加入 Kalman 滤波器 + 完整 SORT 关联
- [x] 在真实数据集（NUAA-SIRST / IRSTD-1k / NUDT-SIRST）上做完整评测
- [x] 实现 Otsu 自适应二值化 + 局部均值 / Sauvola
- [x] 补充 Hough 圆检测（含梯度约束投票）
- [x] 实现 NCC 模板匹配（双路径 + 多尺度）
- [x] Canny 双阈值接 Otsu 自动模式
- [x] Harris / Shi-Tomasi 角点 + 亚像素精化 + 张正友标定
- [x] 单目位姿估计（solvePnP）与手眼标定
- [x] 对极几何（8 点法 + RANSAC）、本质矩阵分解、三角化、双目立体矫正
- [x] 加 5 点法（Nistér）与 P3P，把高外点率下的采样成本降下来
- [x] 加 EPnP（4 点、O(n) 的 PnP），内点够多时用全点平均噪声
- [x] 广义相机 gP3P（3 条非共点射线）+ `gpnp_ransac`（3 点采样 + 垂距内点 + LM）
- [x] 给 P3P 做基于重力/旋转轴先验的消歧，并把最小配置降到 2 点（`pnp_known_axis` + RANSAC）
- [x] 广义相机 6 点相对位姿（Stewénius 等 64 解）
- [x] 光束法平差（BA）+ 增量式 SfM，把多视图位姿与结构联合优化
- [x] 用外观特征扩展为 DeepSORT（手工 HSV 直方图 + 级联匹配），压 IDSW
- [x] 128 维可插拔 ReID 描述子（默认纯 NumPy 空间直方图，CNN 可注入）+ 外观/位置 λ 加权混合代价（尚未内置 CNN 权重）
- [x] 加入切向畸变 `p1,p2` 与 `k3`，支持广角镜头（Brown–Conrady 5 参数 + 牛顿法去畸变）

## 参考

- Canny, J. (1986). *A Computational Approach to Edge Detection.*
- Harris, C. & Stephens, M. (1988). *A Combined Corner and Edge Detector.*
- Shi, J. & Tomasi, C. (1994). *Good Features to Track.*
- Zhang, Z. (2000). *A Flexible New Technique for Camera Calibration.*
- Brown, D. C. (1966). *Decentering Distortion of Lenses.* Photogrammetric Engineering 32(3), 444–462.
- Hartley, R. & Zisserman, A. (2004). *Multiple View Geometry in Computer Vision.* (2nd ed.)
- Tsai, R. & Lenz, R. (1989). *A New Technique for Fully Autonomous and Efficient 3D Robotics Hand/Eye Calibration.*
- Wang, Z. et al. (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity.*
- Bewley, A. et al. (2016). *Simple Online and Realtime Tracking (SORT).*
- Wojke, N. et al. (2017). *Simple Online and Realtime Tracking with a Deep Association Metric (DeepSORT).*
- Sun, Y. et al. (2019). *Beyond Part Models: Person Retrieval with Refined Part Pooling (OSNet).* — 128 维 ReID 描述子的常用口径
- Bodla, N. et al. (2017). *Soft-NMS — Improving Object Detection with One Line of Code.*
- Nistér, D. (2004). *An Efficient Solution to the Five-Point Relative Pose Problem.* TPAMI 26(6).
- Grunert, J. A. (1841). *Das Pothenotische Problem in erweiterter Gestalt.*
- Haralick, R. M. et al. (1994). *Review and Analysis of Solutions of the Three Point Perspective Pose Estimation Problem.* IJCV 13(3).
- Banno, A. (2018). *A P3P Problem Solver Representing All Parameters as a Linear Combination.* Image and Vision Computing 70, 55–62.
- Kukelova, Z., Bujnak, M., & Pajdla, T. (2011). *Closed-form Solutions to the Minimal Absolute Pose Problems with Known Vertical Direction.* ACCV 2010, LNCS 6493.
- Sweeney, C., Flynn, J., Nuernberger, B., Turk, M., & Höllerer, T. (2015). *Efficient Computation of Absolute Pose for Gravity-Aware Augmented Reality.* ISMAR.
- Li, B., Shang, Y., Guan, B., & Li, Y. (2023). *A Generalized 2-Point Solution for Absolute Camera Pose With Known Rotation Axis.* IEEE Access 11.
- Lepetit, V., Moreno-Noguer, F., & Fua, P. (2009). *EPnP: An Accurate O(n) Solution to the PnP Problem.* IJCV 81(2).
- Kneip, L., Furgale, P., & Siegwart, R. (2013). *Using Multi-camera Systems in Robotics: Efficient Solutions to the NPnP Problem.* ICRA.
- Stewénius, H., Oskarsson, M., & Åström, K. (2005). *Solutions to Minimal Generalized Relative Pose Problems.*
- Triggs, B., McLauchlan, P., Hartley, R., & Fitzgibbon, A. (2000). *Bundle Adjustment — A Modern Synthesis.*
- Lourakis, M. & Argyros, A. (2009). *SBA: A Software Package for Generic Sparse Bundle Adjustment.* ACM TOMS 36(1).
- Umeyama, S. (1991). *Least-Squares Estimation of Transformation Parameters Between Two Point Patterns.* TPAMI 13(4).

## 许可

MIT License，详见 [LICENSE](LICENSE)。
