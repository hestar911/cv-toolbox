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
| 各类 SORT 实现 | 能手写匈牙利算法做轨迹—检测的二分图匹配 |

面试时这两种能力的差别，通常就是"用过"和"懂"的差别。

## 能力覆盖

按岗位技能点组织（对应视觉算法工程师常见 JD）：

| 技能点 | 对应模块 | 关键函数 |
|--------|---------|---------|
| 图像滤波 | `vision.filters` | 均值/高斯（可分离）/中值/双边/锐化 |
| 形态学处理 | `vision.morphology` | 腐蚀、膨胀、开闭运算 |
| 轮廓检测 | `vision.morphology` | 连通域标记（并查集两遍扫描）+ 外接框 |
| 边缘检测 | `vision.edges` | Sobel 梯度、Canny、LoG |
| **Hough 变换** | `vision.hough` | 直线投票、峰值提取、线段还原 |
| 目标检测后处理 | `vision.detection` | IoU 矩阵、NMS、Soft-NMS |
| 检测评测 | `vision.detection` | AP / mAP（COCO 风格 all-point 插值） |
| 多目标跟踪 | `vision.tracking` | 匈牙利匹配、IoU Tracker |
| 图像质量指标 | `vision.metrics` | MSE / MAE / PSNR / SSIM（超分、去噪评测） |
| 基础算法功底 | `algobox.*` | 并查集、堆、排序、二分、图算法、DP |

> `algobox` 子包是配套的通用算法集合（零依赖），服务于"笔试/面试手撕"场景；
> `algobox.vision` 是本仓库的主线。

## 快速开始

```bash
git clone https://github.com/hestar911/cv-toolbox.git
cd cv-toolbox
pip install numpy        # 唯一必需的依赖

# 跑测试（110 个用例）
python -m unittest discover -s tests -t .
# 或：pytest tests -q

# 跑完整视觉流水线演示
python examples/demo.py
```

`demo.py` 会在一张合成图上依次演示：加噪 → 去噪 → 阈值分割 → 形态学清洗 →
连通域定位 → Canny → Hough 直线 → NMS → AP 评测 → 多帧跟踪，并打印每一步的
量化结果（例如中值滤波把 PSNR 从 18.1 dB 提到 28.7 dB）。

## 三个完整项目 `projects/`

算法算子之外，仓库里还有三个**端到端小项目**，把算子串成能解决实际问题的流水线，
并用带真值的合成数据给出可验证指标。详见 [`projects/README.md`](projects/README.md)。

| 项目 | 解决的问题 | 客观指标 | 对照方法 |
|---|---|---|---|
| [`ir_small_target`](projects/ir_small_target/) | 红外图像中只有几个像素的弱小目标检测 | 云杂波场景 **Pd 100% / Fa 0** | 全局阈值法 Pd 66.7% / Fa 19 |
| [`doc_scan`](projects/doc_scan/) | 手机拍文档拍成梯形，自动掰正 | 角点误差 **0.04 px**，PSNR 23.4 dB / SSIM 0.91 | 极值角点法 PSNR 14.5 dB |
| [`motion_detect`](projects/motion_detect/) | 固定机位视频的运动目标检测与跨帧关联 | 背景误差 0.70 灰度级，**2 目标 2 轨迹无跳变** | 滑动平均背景（鬼影，虚警 3.2）、帧差法 |

```bash
python projects/ir_small_target/demo.py    # 顶帽 + CFAR 阈值
python projects/doc_scan/demo.py           # 单应变换 + 直线拟合求交
python projects/motion_detect/demo.py      # 背景建模 + IoU 跟踪
```

## 目录结构

```
cv-toolbox/
├── algobox/
│   ├── vision/           # ★ 主线：视觉算子
│   │   ├── filters.py      滤波（可分离卷积、双边）
│   │   ├── morphology.py   形态学 + 连通域 + 外接框
│   │   ├── edges.py        Sobel / Canny / LoG
│   │   ├── hough.py        Hough 直线变换
│   │   ├── detection.py    IoU / NMS / AP / mAP
│   │   ├── metrics.py      PSNR / SSIM
│   │   └── tracking.py     匈牙利匹配 + IoU Tracker
│   ├── structures/       # 并查集、LRU、二叉堆
│   ├── sorting/          # 五种排序
│   ├── search/           # 二分及变体
│   ├── graphs/           # Dijkstra、拓扑排序
│   └── dp/               # 动态规划题解
├── projects/             # ★ 三个端到端项目（详见 projects/README.md）
│   ├── ir_small_target/    红外小目标检测：顶帽 + CFAR 阈值
│   ├── doc_scan/           文档透视矫正：单应变换 + 直线拟合
│   └── motion_detect/      运动目标检测：背景建模 + IoU 跟踪
├── tests/                # 110 个单元测试（含三个项目的指标断言）
├── examples/demo.py      # 端到端流水线演示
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

### Hough `vision.hough`

标准 (ρ, θ) 参数空间投票。核心向量化技巧：一次 `np.outer` 算出所有边缘点 × 所有角度
的 ρ 值，再用 `np.bincount` 批量累加，避免逐点 Python 循环。`hough_line_segments`
把检测结果与图像边界求交，还原成可直接绘制的线段端点。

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

### 指标 `vision.metrics`

PSNR 由 MSE 取对数；SSIM 用 11×11 高斯窗做局部统计，实现亮度/对比度/结构三项比较，
与 Wang 2004 原论文口径一致。

## 设计取舍与已知局限

主动写清楚边界，比包装成"完美方案"更靠谱：

- **纯 NumPy，无 GPU**：目标是教学与原理验证，不追求产线吞吐。真实项目用
  OpenCV / PyTorch 更快。
- **未接入深度学习**：不包含 YOLO/ResNet 等模型推理；`detection` 只做**后处理与评测**，
  可直接接任意模型的输出框。
- **跟踪无卡尔曼预测**：`IoUTracker` 是 SORT 的简化版，缺少运动模型，遮挡或快速
  移动时容易丢 ID。补上 Kalman 滤波即可升级为完整 SORT。
- **Canny 阈值需手调**：未实现 Otsu 自适应阈值。
- **SSIM 未做多尺度**：MS-SSIM 未实现。
- **项目指标来自合成数据**：`projects/` 下的 Pd/Fa、角点误差、PSNR 都是在自建合成
  数据上测的——真值可控、结论可复现，但不代表真实数据集表现。要在真实数据上
  说话，红外应换 NUAA-SIRST，文档应换 SmartDoc 之类的公开集。

## 后续计划

- [ ] 加入 Kalman 滤波器 + 完整 SORT / ByteTrack 关联
- [ ] 实现 Otsu 自适应二值化
- [ ] 补充 Hough 圆检测
- [ ] 在真实数据集（如 NUAA-SIRST）上做一次完整评测复现

## 参考

- Canny, J. (1986). *A Computational Approach to Edge Detection.*
- Wang, Z. et al. (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity.*
- Bewley, A. et al. (2016). *Simple Online and Realtime Tracking (SORT).*
- Bodla, N. et al. (2017). *Soft-NMS — Improving Object Detection with One Line of Code.*

## 许可

MIT License，详见 [LICENSE](LICENSE)。
