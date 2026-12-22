"""cv-toolbox 使用示例：非线性状态估计（EKF / UKF vs 线性卡尔曼）。

``projects/motion_detect/kalman.py`` 的线性卡尔曼只建模匀速运动，目标急转弯时
外推会越来越偏。本演示用一条**精确 CTRV 圆周轨迹**做真值，回答三个问题：

1. 目标急转弯时，线性卡尔曼 / EKF / UKF 谁更准？
2. EKF 与 UKF 在温和非线性下到底差多少？（实测：相当，别盲目换 UKF）
3. 雷达极坐标观测在 ``r→0``（目标经过传感器）时，EKF 的 Jacobian 奇异会怎样？UKF 呢？

直接运行：``python examples/demo_filtering.py``（纯 NumPy，无额外依赖）。
"""

from __future__ import annotations

import os
import sys

# 直接以 `python examples/demo_filtering.py` 运行时 sys.path[0] 是 examples/，
# 需要手动把项目根目录插到搜索路径最前面，否则 import algobox 会失败。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Windows 控制台默认 cp936 / cp1252，直接打印中文会抛 UnicodeEncodeError。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision import (
    EKF,
    UKF,
    cartesian_h,
    cartesian_jacobian,
    ctrv_f,
    ctrv_jacobian,
    polar_h,
)


def make_circular_track(seed: int = 0, n: int = 120):
    """合成一条 CTRV 圆周运动真值 + 带噪笛卡尔位置观测。

    真值由 ``ctrv_f`` 精确积分生成（不用欧拉近似），保证"滤波器误差"不含
    仿真离散化误差；目标做半径约 33 像素的匀速圆周运动（v=10, ω=0.3）。

    Returns:
        ``(x0, xs, zs, dt, omega)``：初值、真值序列、观测序列、步长、角速度。
    """
    rng = np.random.default_rng(seed)
    dt = 0.1
    omega = 0.3
    x0 = np.array([50.0, 20.0, 10.0, 0.0, omega])
    xs = [x0.copy()]
    for _ in range(n):
        xs.append(ctrv_f(xs[-1], dt))
    xs = np.array(xs)
    # 观测噪声 σ=0.5 像素：检测器框中心的典型抖动量级
    zs = xs[:, :2] + rng.normal(0, 0.5, (n + 1, 2))
    return x0, xs, zs, dt, omega


class LinearKFBaseline:
    """匀速直线卡尔曼基线：状态 ``[px, py, vx, vy]``，观测位置。

    故意用**错误**的运动模型（真值在转弯）来量化"线性模型外推失准"的程度。
    噪声设得和 EKF/UKF 同量级，保证对比公平——差异只来自模型是否非线性。
    """

    def __init__(self, x0, P0, Q, R, dt):
        self.x = np.asarray(x0, dtype=np.float64).copy()
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        self.H = np.zeros((2, 4))
        self.H[0, 0] = self.H[1, 1] = 1.0
        self.P = np.asarray(P0, dtype=np.float64).copy()
        self.Q, self.R = np.asarray(Q, dtype=np.float64), np.asarray(R, dtype=np.float64)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        y = np.asarray(z, dtype=np.float64) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        PHt = self.P @ self.H.T
        K = np.linalg.solve(S.T, PHt.T).T  # K = PHᵀ S⁻¹，等价于 EKF 的实现
        self.x = self.x + K @ y
        IKH = np.eye(4) - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T


def section_linear_vs_nonlinear():
    """第一节：急转弯目标上，线性 KF 与 EKF/UKF 的精度对比。"""
    print("\n" + "=" * 78)
    print("【一】急转弯目标：线性 KF vs EKF vs UKF")
    print("=" * 78)
    x0, xs, zs, dt, omega = make_circular_track(seed=0)
    # 初始速度猜测故意偏离真值、角速度猜 0（线性 KF 根本没有角速度状态）
    rng = np.random.default_rng(7)
    init = x0.copy()
    init[2:4] += rng.normal(0, 1.0, 2)
    init[4] = 0.0

    Q = np.diag([0.05] * 4 + [5e-4])
    R = np.diag([0.25, 0.25])
    P0 = np.diag([1.0, 1.0, 1.0, 1.0, 0.01])

    lkf = LinearKFBaseline(init[:4], np.eye(4), np.diag([0.05, 0.05, 0.005, 0.005]), R, dt)
    ekf = EKF(init, P0, ctrv_f, cartesian_h, ctrv_jacobian, cartesian_jacobian, Q, R, dt)
    ukf = UKF(init, P0, ctrv_f, cartesian_h, Q, R, dt)

    err = {"线性 KF": [], "EKF": [], "UKF": []}
    for k in range(len(xs)):
        if k:
            lkf.predict()
            ekf.predict()
            ukf.predict()
        lkf.update(zs[k])
        ekf.update(zs[k])
        ukf.update(zs[k])
        err["线性 KF"].append(np.linalg.norm(lkf.x[:2] - xs[k, :2]) ** 2)
        err["EKF"].append(np.linalg.norm(ekf.x[:2] - xs[k, :2]) ** 2)
        err["UKF"].append(np.linalg.norm(ukf.x[:2] - xs[k, :2]) ** 2)

    print(f"  真值：v=10 px/帧, ω={omega} rad/帧（半径约 {10/omega:.0f} px 的圆周运动）")
    for name in err:
        rmse = np.sqrt(np.mean(err[name]))
        print(f"  {name:6s} 位置 RMSE = {rmse:8.3f} px")
    print("  → 线性 KF 用匀速模型外推，转弯处越跟越偏；EKF/UKF 用 CTRV 模型跟上转弯。")


def section_ekf_vs_ukf():
    """第二节：EKF 与 UKF 的精度差异（诚实结论：温和非线性下相当）。"""
    print("\n" + "=" * 78)
    print("【二】EKF vs UKF：温和非线性下差多少？")
    print("=" * 78)
    results = []
    for seed in range(5):
        x0, xs, zs, dt, _ = make_circular_track(seed=seed)
        Q = np.diag([0.05] * 4 + [5e-4])
        R = np.diag([0.25, 0.25])
        P0 = np.diag([1.0, 1.0, 1.0, 1.0, 0.01])
        ekf = EKF(x0.copy(), P0, ctrv_f, cartesian_h, ctrv_jacobian,
                  cartesian_jacobian, Q, R, dt)
        ukf = UKF(x0.copy(), P0, ctrv_f, cartesian_h, Q, R, dt)
        ee, eu = [], []
        for k in range(len(xs)):
            if k:
                ekf.predict()
                ukf.predict()
            ekf.update(zs[k])
            ukf.update(zs[k])
            ee.append(np.linalg.norm(ekf.x[:2] - xs[k, :2]) ** 2)
            eu.append(np.linalg.norm(ukf.x[:2] - xs[k, :2]) ** 2)
        results.append((np.sqrt(np.mean(ee)), np.sqrt(np.mean(eu))))

    print("  seed   EKF RMSE   UKF RMSE   差异")
    for i, (e, u) in enumerate(results):
        print(f"  {i:4d}   {e:8.3f}   {u:8.3f}   {u-e:+.4f}")
    mean_e = np.mean([r[0] for r in results])
    mean_u = np.mean([r[1] for r in results])
    print(f"  均值   {mean_e:8.3f}   {mean_u:8.3f}")
    print("  → 温和非线性 + 小噪声下 EKF/UKF 精度相当；UKF 每步要过 2n+1 个 sigma 点，")
    print("    更贵。别为了「用高级方法」盲目替换 EKF——UKF 的优势在下一节。")


def section_polar_singularity():
    """第三节：极坐标观测在 r→0 处，EKF 的 Jacobian 奇异、UKF 仍稳定。"""
    print("\n" + "=" * 78)
    print("【三】极坐标观测经过原点：EKF 奇异 vs UKF 稳定")
    print("=" * 78)
    dt = 0.1
    # 目标从 (10, −30) 以 (−2, 6) 匀速穿过传感器原点：每帧 Δ=(−0.2, 0.6)，第 50 帧到原点
    xs = [np.array([10.0, -30.0, -2.0, 6.0, 0.0])]
    for _ in range(100):
        xs.append(ctrv_f(xs[-1], dt))
    xs = np.array(xs)
    rng = np.random.default_rng(1)
    zs = np.array([[np.hypot(x[0], x[1])] for x in xs]) + rng.normal(0, 0.2, (len(xs), 1))

    Q = np.diag([0.05] * 4 + [5e-4])
    P0 = np.eye(5) * 2.0
    R = np.array([[0.04]])

    # EKF：极坐标 Jacobian H = [[px/r, py/r, 0,0,0], [−py/r², px/r², 0,0,0]]
    #      在 r→0 处除以 0，滤波器直接失效。
    from algobox.vision import polar_jacobian

    # 找出轨迹上离原点最近的一帧（理论上是第 50 帧）
    closest = int(np.argmin(np.hypot(xs[:, 0], xs[:, 1])))
    r_min = float(np.hypot(xs[closest, 0], xs[closest, 1]))
    try:
        polar_jacobian(xs[closest])
        ekf_status = "未触发奇异"
    except ValueError as exc:
        ekf_status = f"ValueError: {exc}"
    print(f"  最近点：第 {closest} 帧，r_min = {r_min:.3f} px")
    print(f"  EKF 在 r→0 处：{ekf_status}")

    # UKF：不计算 Jacobian，sigma 点直接过 h(x) = [r, θ]（这里只用距离分量）
    ukf = UKF(xs[0].copy(), P0, ctrv_f,
              lambda s: np.array([np.hypot(s[0], s[1])]), Q, R, dt)
    for k in range(len(xs)):
        if k:
            ukf.predict()
        ukf.update(zs[k])
    final_err = np.linalg.norm(ukf.x[:2] - xs[-1, :2])
    print(f"  UKF 全程稳定：状态有限 = {np.all(np.isfinite(ukf.x))}，"
          f"末端位置误差 = {final_err:.2f} px")
    print("  → EKF 依赖解析 Jacobian，观测方程在奇点处无解；UKF 靠 sigma 点传播，")
    print("    不需要导数，这正是它相对 EKF 最实用的优势。")


def main() -> None:
    print("项目：非线性状态估计（EKF / UKF，纯 NumPy）")
    section_linear_vs_nonlinear()
    section_ekf_vs_ukf()
    section_polar_singularity()
    print("\n" + "=" * 78)
    print("结论：先问模型是否真的非线性、观测是否有奇点，再决定用 EKF 还是 UKF。")
    print("=" * 78)


if __name__ == "__main__":
    main()
