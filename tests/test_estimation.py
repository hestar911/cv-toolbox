"""EKF/UKF 非线性状态估计的单元测试。

策略：用**解析合成轨迹**（CTRV 精确积分生成真值）验证滤波器行为，
避免依赖随机数带来的不确定性；解析 Jacobian 与中心差分逐项核对。
"""

from __future__ import annotations

import numpy as np
import unittest

from algobox.vision.estimation import (
    EKF,
    UKF,
    cartesian_h,
    cartesian_jacobian,
    ctrv_f,
    ctrv_jacobian,
    polar_h,
    polar_jacobian,
    ukf_weights,
)


def _central_diff(fun, x, dt=None, step=1e-6):
    """中心差分数值 Jacobian，只用于校验解析解；step 取 1e-6 平衡截断/舍入误差。"""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    out = np.zeros((len(fun(x, dt)) if dt is not None else len(fun(x)), n))
    for j in range(n):
        xp, xm = x.copy(), x.copy()
        xp[j] += step
        xm[j] -= step
        fp = fun(xp, dt) if dt is not None else fun(xp)
        fm = fun(xm, dt) if dt is not None else fun(xm)
        out[:, j] = (fp - fm) / (2.0 * step)
    return out


def _ctrv_track(seed, n=120, w_true=0.3, noise=0.5, init_w_bias=0.05):
    """生成一条 CTRV 圆周运动真值 + 带噪笛卡尔观测，供跟踪精度测试复用。"""
    rng = np.random.default_rng(seed)
    dt = 0.1
    x0 = np.array([50.0, 20.0, 10.0, 0.0, w_true])
    xs = [x0.copy()]
    for _ in range(n):
        xs.append(ctrv_f(xs[-1], dt))
    xs = np.array(xs)
    zs = xs[:, :2] + rng.normal(0, noise, (n + 1, 2))
    return x0, xs, zs, dt


class TestCTRVModel(unittest.TestCase):
    def test_straight_motion_when_omega_zero(self) -> None:
        # ω=0 应退化为匀速直线：p += v·dt，速度不变
        x = np.array([1.0, 2.0, 3.0, -4.0, 0.0])
        out = ctrv_f(x, 0.5)
        np.testing.assert_allclose(out[:4], [2.5, 0.0, 3.0, -4.0], atol=1e-12)
        self.assertEqual(out[4], 0.0)

    def test_full_turn_returns_to_start(self) -> None:
        # ω·dt = 2π：速度矢量转一整圈，净位移应为 0（检验解析积分的周期性）
        x = np.array([10.0, 20.0, 5.0, 0.0, 2.0 * np.pi])
        out = ctrv_f(x, 1.0)
        np.testing.assert_allclose(out[:2], [10.0, 20.0], atol=1e-12)
        np.testing.assert_allclose(out[2:4], [5.0, 0.0], atol=1e-12)

    def test_jacobian_matches_finite_difference(self) -> None:
        # 解析 Jacobian 应与中心差分逐项一致（避开 ω=0 的 0/0 极限区）
        for w in (0.05, 0.3, -0.7, 2.0):
            x = np.array([1.0, 2.0, 3.0, -1.5, w])
            J = ctrv_jacobian(x, 0.1)
            Jn = _central_diff(ctrv_f, x, 0.1)
            np.testing.assert_allclose(J, Jn, atol=1e-7)

    def test_jacobian_omega_zero_limit(self) -> None:
        # ω→0 极限：∂px'/∂ω = −vy dt²/2，∂py'/∂ω = vx dt²/2
        x = np.array([0.0, 0.0, 3.0, -4.0, 0.0])
        F = ctrv_jacobian(x, 0.5)
        self.assertAlmostEqual(F[0, 4], -(-4.0) * 0.25 / 2.0, places=10)
        self.assertAlmostEqual(F[1, 4], 3.0 * 0.25 / 2.0, places=10)
        self.assertAlmostEqual(F[2, 4], 4.0 * 0.5, places=10)
        self.assertAlmostEqual(F[3, 4], 3.0 * 0.5, places=10)
        # 速度对自身仍是单位阵，角速度对未来角速度的导数是 1
        np.testing.assert_allclose(F[2:4, 2:4], np.eye(2), atol=1e-12)
        self.assertAlmostEqual(F[4, 4], 1.0, places=12)

    def test_observation_models(self) -> None:
        x = np.array([3.0, 4.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(cartesian_h(x), [3.0, 4.0])
        np.testing.assert_allclose(cartesian_jacobian(x), np.eye(5)[:2])

        z = polar_h(x)
        np.testing.assert_allclose(z, [5.0, np.arctan2(4.0, 3.0)], atol=1e-12)
        J = polar_jacobian(x)
        Jn = _central_diff(polar_h, x)
        np.testing.assert_allclose(J, Jn, atol=1e-6)

    def test_polar_jacobian_singular_at_origin(self) -> None:
        # r→0 时极坐标 Jacobian 奇异，应明确抛错并指引改用 UKF
        with self.assertRaises(ValueError):
            polar_jacobian(np.zeros(5))


class TestUKFWeights(unittest.TestCase):
    def test_weights_sum_to_one(self) -> None:
        for n in (1, 2, 5):
            _, wm, wc = ukf_weights(n)
            self.assertAlmostEqual(float(wm.sum()), 1.0, places=9)
            self.assertGreater(wc[0], wm[0])  # 中心点的协方差权重含额外项

    def test_invalid_parameters(self) -> None:
        with self.assertRaises(ValueError):
            ukf_weights(0)
        with self.assertRaises(ValueError):
            ukf_weights(5, alpha=0.0)


class TestNonlinearFilters(unittest.TestCase):
    def test_ekf_covariance_stays_positive_definite(self) -> None:
        # Joseph 形式更新后 P 应对称正定（循环多步检测累积舍入误差）
        x0, xs, zs, dt = _ctrv_track(0, n=200)
        Q = np.diag([0.05] * 4 + [5e-4])
        ekf = EKF(x0, np.eye(5), ctrv_f, cartesian_h, ctrv_jacobian,
                  cartesian_jacobian, Q, np.diag([0.25, 0.25]), dt)
        for k in range(len(xs)):
            if k:
                ekf.predict()
            ekf.update(zs[k])
            P = ekf.covariance
            np.testing.assert_allclose(P, P.T, atol=1e-10)
            self.assertGreater(np.linalg.eigvalsh(P).min(), 0.0)

    def test_ukf_covariance_stays_positive_definite(self) -> None:
        x0, xs, zs, dt = _ctrv_track(0, n=200)
        Q = np.diag([0.05] * 4 + [5e-4])
        ukf = UKF(x0, np.eye(5), ctrv_f, cartesian_h, Q, np.diag([0.25, 0.25]), dt)
        for k in range(len(xs)):
            if k:
                ukf.predict()
            ukf.update(zs[k])
            P = ukf.covariance
            np.testing.assert_allclose(P, P.T, atol=1e-10)
            self.assertGreater(np.linalg.eigvalsh(P).min(), 0.0)

    def test_ekf_and_ukf_track_circular_motion(self) -> None:
        # 圆周运动 + 笛卡尔观测：两种非线性滤波器都应把位置 RMSE 压到 1 以下
        x0, xs, zs, dt = _ctrv_track(0)
        Q = np.diag([0.05] * 4 + [5e-4])
        R = np.diag([0.25, 0.25])
        # 角速度的初始方差要小（0.01）：CTRV 的 ω 与速度强耦合，
        # 给太大先验会让滤波器一开始就把角速度拉飞，位置 RMSE 发散。
        P0 = np.diag([1.0, 1.0, 1.0, 1.0, 0.01])
        ekf = EKF(x0.copy(), P0, ctrv_f, cartesian_h, ctrv_jacobian,
                  cartesian_jacobian, Q, R, dt)
        ukf = UKF(x0.copy(), P0, ctrv_f, cartesian_h, Q, R, dt)
        # 逐时刻记录误差：必须和**同一时刻**的真值比，不能用最终状态比整条轨迹
        ekf_err, ukf_err = [], []
        for k in range(len(xs)):
            if k:
                ekf.predict()
                ukf.predict()
            ekf.update(zs[k])
            ukf.update(zs[k])
            ekf_err.append(np.linalg.norm(ekf.x[:2] - xs[k, :2]) ** 2)
            ukf_err.append(np.linalg.norm(ukf.x[:2] - xs[k, :2]) ** 2)
        ekf_rmse = np.sqrt(np.mean(ekf_err))
        ukf_rmse = np.sqrt(np.mean(ukf_err))
        self.assertLess(ekf_rmse, 1.0)
        self.assertLess(ukf_rmse, 1.0)

    def test_ukf_handles_polar_observation_near_origin(self) -> None:
        # 目标经过传感器原点：EKF 的极坐标 Jacobian 奇异，UKF 无需 Jacobian 仍稳定
        dt = 0.1
        xs = [np.array([10.0, -30.0, -2.0, 6.0, 0.0])]
        for _ in range(40):
            xs.append(ctrv_f(xs[-1], dt))
        xs = np.array(xs)
        rng = np.random.default_rng(1)
        # 只取距离观测（方位角在 r≈0 处跳变剧烈，单独测距离更聚焦）
        zs = np.array([[np.hypot(x[0], x[1])] for x in xs]) + rng.normal(0, 0.2, (len(xs), 1))
        Q = np.diag([0.05] * 4 + [5e-4])
        ukf = UKF(xs[0].copy(), np.eye(5) * 2.0, ctrv_f,
                  lambda s: np.array([np.hypot(s[0], s[1])]),
                  Q, np.array([[0.04]]), dt)
        for k in range(len(xs)):
            if k:
                ukf.predict()
            ukf.update(zs[k])
            self.assertTrue(np.all(np.isfinite(ukf.x)))
        self.assertLess(np.linalg.norm(ukf.x[:2] - xs[-1, :2]), 5.0)

    def test_gating_distance(self) -> None:
        # 马氏距离：观测等于预测观测时应接近 0；远离时应显著更大
        x0, _, _, dt = _ctrv_track(0)
        ekf = EKF(x0, np.eye(5), ctrv_f, cartesian_h, ctrv_jacobian,
                  cartesian_jacobian, np.eye(5) * 0.01, np.eye(2) * 0.25, dt)
        near = ekf.gating_distance(cartesian_h(x0))
        far = ekf.gating_distance(cartesian_h(x0) + np.array([50.0, 50.0]))
        self.assertLess(near, 1e-6)
        self.assertGreater(far, 100.0)

    def test_state_and_covariance_are_copies(self) -> None:
        # 属性返回副本，外部修改不应污染内部状态
        x0, _, _, dt = _ctrv_track(0)
        ukf = UKF(x0, np.eye(5), ctrv_f, cartesian_h,
                  np.eye(5) * 0.01, np.eye(2) * 0.25, dt)
        s = ukf.state
        s[0] = 999.0
        self.assertNotEqual(ukf.state[0], 999.0)
        c = ukf.covariance
        c[0, 0] = 999.0
        self.assertNotEqual(ukf.covariance[0, 0], 999.0)

    def test_invalid_shapes_raise(self) -> None:
        x0, _, _, dt = _ctrv_track(0)
        with self.assertRaises(ValueError):
            EKF(x0, np.eye(4), ctrv_f, cartesian_h, ctrv_jacobian,
                cartesian_jacobian, np.eye(5), np.eye(2), dt)
        with self.assertRaises(ValueError):
            UKF(x0, np.eye(4), ctrv_f, cartesian_h, np.eye(5), np.eye(2), dt)


if __name__ == "__main__":
    unittest.main()
