"""cv-toolbox 使用示例：非线性状态估计（EKF / UKF / IMM vs 线性卡尔曼）。

``projects/motion_detect/kalman.py`` 的线性卡尔曼只建模匀速运动，目标急转弯时
外推会越来越偏。本演示用**精确解析轨迹**做真值，回答四个问题：

1. 目标急转弯时，线性卡尔曼 / EKF / UKF 谁更准？
2. EKF 与 UKF 在温和非线性下到底差多少？（实测：相当，别盲目换 UKF）
3. 雷达极坐标观测在 ``r→0``（目标经过传感器）时，EKF 的 Jacobian 奇异会怎样？UKF 呢？
4. 目标在"直走 ↔ 左转 ↔ 右转"间切换时，单一 CTRV 为什么滞后？IMM 多模型能带来多少增益？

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
    IMMFilter,
    UKF,
    cartesian_h,
    cartesian_jacobian,
    ct_f,
    ctrv_f,
    ctrv_jacobian,
    cv_f,
    cv_jacobian,
    make_imm_models,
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


def section_imm_maneuver() -> None:
    """第四节：机动切换下 CV / 单 CTRV-EKF / 三模型 IMM 的精度与模型概率。"""
    print("\n" + "=" * 78)
    print("【四】直走 ↔ 左转 ↔ 右转：单模型滞后 vs IMM 交互多模型")
    print("=" * 78)

    dt = 0.1
    omega = 0.6
    phases = [(0, 20, 0.0), (20, 45, omega), (45, 65, 0.0),
              (65, 90, -omega), (90, 120, 0.0)]
    # 真值由 ct_f 精确积分；ω 在阶段边界瞬时切换，模拟机动目标
    xs = [np.array([0.0, 0.0, 10.0, 0.0, 0.0])]
    for k in range(120):
        w = next(w for a, b, w in phases if a <= k < b)
        xs.append(ct_f(xs[-1], dt, w))
    xs = np.array(xs)
    rng = np.random.default_rng(7)
    R = np.diag([0.25, 0.25])
    zs = xs[:, :2] + rng.normal(0.0, 0.5, (len(xs), 2))
    x0 = xs[0] + np.array([0.5, -0.5, 0.5, 0.0, 0.0])
    P0 = np.diag([1.0, 1.0, 1.0, 1.0, 0.05])

    # 白加速度噪声离散化 Q：位置/速度块随 dt 的 4/3/2 次幂缩放
    def q(acc, omega_var=0.0):
        Q = np.zeros((5, 5))
        Q[0, 0] = Q[1, 1] = acc * dt**4 / 4.0
        Q[0, 2] = Q[2, 0] = Q[1, 3] = Q[3, 1] = acc * dt**3 / 2.0
        Q[2, 2] = Q[3, 3] = acc * dt**2
        Q[4, 4] = omega_var
        return Q

    cv = EKF(x0, P0, cv_f, cartesian_h, cv_jacobian, cartesian_jacobian, q(0.5), R, dt)
    ctrv = EKF(x0, P0, ctrv_f, cartesian_h, ctrv_jacobian,
               cartesian_jacobian, q(0.5, 0.5), R, dt)
    models, mu, Pi = make_imm_models(x0, P0, R, dt, omega=omega)
    imm = IMMFilter(models, mu, Pi)
    print(f"  IMM 模型：[CV, CT+{omega:.1f}, CT−{omega:.1f}]，"
          f"切换概率 p=0.05，观测噪声 σ=0.5 px")

    e_cv, e_ctrv, e_imm, mus = [], [], [], []
    for k in range(len(xs)):
        if k:
            cv.predict()
            ctrv.predict()
            imm.predict()
        cv.update(zs[k])
        ctrv.update(zs[k])
        imm.update(zs[k])
        e_cv.append(np.linalg.norm(cv.state[:2] - xs[k, :2]))
        e_ctrv.append(np.linalg.norm(ctrv.state[:2] - xs[k, :2]))
        e_imm.append(np.linalg.norm(imm.state[:2] - xs[k, :2]))
        mus.append(imm.mode_probabilities)
    mus = np.array(mus)
    rmse = lambda e: np.sqrt(np.mean(np.square(e)))
    print(f"  全程 RMSE：CV {rmse(e_cv):.3f} px  |  "
          f"单 CTRV-EKF {rmse(e_ctrv):.3f} px  |  IMM {rmse(e_imm):.3f} px")
    print("  分阶段 RMSE / IMM 平均模型概率 [CV, CT+, CT−]：")
    for name, a, b in [("直走①", 0, 20), ("左转", 20, 45), ("直走②", 45, 65),
                       ("右转", 65, 90), ("直走③", 90, 120)]:
        p = mus[a:b].mean(axis=0)
        print(f"    {name:<5} CV {rmse(e_cv[a:b]):5.2f}  CTRV {rmse(e_ctrv[a:b]):5.2f}  "
              f"IMM {rmse(e_imm[a:b]):5.2f}   μ=[{p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}]")
    print("  → 单 CTRV 虽能自适应 ω，但模式切换后 ω 收敛滞后；IMM 按似然在三个定常"
          "模型间切换，左转段 CT+ 占优、右转段 CT− 占优，全程误差最小。")
    print("    代价：每步要跑 r 个滤波器并算交互混合；且需预先给定典型转弯率 ±ω。")


def main() -> None:
    print("项目：非线性状态估计（EKF / UKF / IMM，纯 NumPy）")
    section_linear_vs_nonlinear()
    section_ekf_vs_ukf()
    section_polar_singularity()
    section_imm_maneuver()
    print("\n" + "=" * 78)
    print("结论：先看模型是否非线性、观测是否有奇点、运动是否频繁切换模式，"
          "再依次选 EKF / UKF / IMM。")
    print("=" * 78)


if __name__ == "__main__":
    main()
