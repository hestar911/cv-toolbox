"""最小配置求解器（``algobox.vision.minimal_solvers``）的单元测试。

原则和仓库其他测试一致：**断言锚在真值或解析性质上**，不做"跑通即可"的冒烟。

5 点法和 P3P 各有一条极强的、能一眼看出写错的判据：

* 5 点法：无噪声输入下，10 个候选里必须有一个把 ``‖E − E_gt‖`` 打到
  **1e-9 以下**。写错消元/action matrix 时，有噪声的表现和正确实现几乎
  一模一样（都是几十个候选里挑一个），只有这个量级差能区分。
* P3P：三点三角形是刚体，无噪声时恢复的旋转必须是**精确**的（1e-7 度）。
  这里不能容忍 1e-3 度的误差——那说明多项式系数或基构造有常数项的偏差。

运行：``python -m unittest tests.test_minimal_solvers -v``
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision.geometry import (
    pnp_ransac,
    project_to_so3,
    rodrigues,
)
from algobox.vision.minimal_solvers import (
    bearings_from_pixels,
    essential_5point,
    normalize_observations,
    p3p,
    ransac_essential_5point,
)

K_TEST = np.array([[800.0, 0.0, 319.5], [0.0, 800.0, 239.5], [0.0, 0.0, 1.0]])


def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """旋转夹角（度），用 atan2 规避 0 附近 arccos 的 √ε 放大。"""
    rel = np.asarray(rot_a, dtype=np.float64).T @ np.asarray(rot_b, dtype=np.float64)
    cos_t = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    skew_norm = float(np.linalg.norm(
        [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]
    ))
    return float(np.degrees(np.arctan2(0.5 * skew_norm, cos_t)))


def _two_view(seed: int = 0, n: int = 5) -> dict:
    """两视图观测：view1 是单位位姿，view2 相对 view1 有个小运动。"""
    rng = np.random.default_rng(seed)
    pts = np.column_stack(
        [
            rng.uniform(-1.0, 1.0, n),
            rng.uniform(-0.8, 0.8, n),
            rng.uniform(3.5, 6.0, n),
        ]
    )
    rot1 = project_to_so3(rodrigues(np.array([0.02, -0.03, 0.05])))
    t1 = np.array([0.10, -0.05, 0.20])
    rot2 = project_to_so3(rodrigues(np.array([0.05, 0.10, -0.02])))
    t2 = np.array([0.35, 0.02, 0.10])

    def _proj(rot: np.ndarray, tvec: np.ndarray) -> np.ndarray:
        xc = pts @ rot.T + tvec
        uv = (K_TEST @ xc.T).T
        return uv[:, :2] / uv[:, 2:3]

    return {
        "X": pts,
        "uv1": _proj(rot1, t1),
        "uv2": _proj(rot2, t2),
        "R1": rot1,
        "t1": t1,
        "R2": rot2,
        "t2": t2,
        "R_rel": rot2 @ rot1.T,
        "t_rel": t2 - rot2 @ rot1.T @ t1,
    }


def _truth_essential(rot_rel: np.ndarray, t_rel: np.ndarray) -> np.ndarray:
    """``E = [t]× R``，按 Frobenius 范数归一。"""
    t = np.asarray(t_rel, dtype=np.float64) / np.linalg.norm(t_rel)
    e = np.array([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]]) @ rot_rel
    return e / np.linalg.norm(e)


def _essential_error(emat: np.ndarray, e_gt: np.ndarray) -> float:
    """``E`` 与真值的距离，符号无关（``±E`` 等价）。"""
    return float(min(np.linalg.norm(emat - e_gt), np.linalg.norm(emat + e_gt)))


class TestNormalizeObservations(unittest.TestCase):
    def test_matches_matrix_inverse(self) -> None:
        """``K⁻¹[u,v,1]`` 的前两维应与手算结果一致。"""
        uv = np.array([[400.0, 300.0], [100.0, 50.0]])
        got = normalize_observations(uv, K_TEST)
        want = np.column_stack([(uv[:, 0] - 319.5) / 800.0, (uv[:, 1] - 239.5) / 800.0])
        np.testing.assert_allclose(got, want, atol=1e-15)

    def test_identity_when_no_camera_matrix(self) -> None:
        """不给内参时按'已经是归一化坐标'处理，原样返回。"""
        uv = np.array([[0.1, -0.2], [0.3, 0.4]])
        np.testing.assert_array_equal(normalize_observations(uv), uv)

    def test_bearings_are_unit(self) -> None:
        """射线方向必须单位化——P3P 里 ``s_i`` 是**距离**不是 z 深度，靠的就是这个。"""
        uv = np.array([[10.0, 20.0], [600.0, 400.0], [320.0, 240.0]])
        rays = bearings_from_pixels(uv, K_TEST)
        np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0, atol=1e-15)
        # 方向应与 K⁻¹[u,v,1] 同向
        xn = normalize_observations(uv, K_TEST)
        expect = np.column_stack([xn, np.ones(3)])
        expect = expect / np.linalg.norm(expect, axis=1, keepdims=True)
        np.testing.assert_allclose(rays, expect, atol=1e-15)


class TestEssential5Point(unittest.TestCase):
    def test_exact_recovery(self) -> None:
        """无噪声：候选里必须有一个把误差打到机器精度。

        ``min‖E−E_gt‖ < 1e-9`` 是唯一能区分"5 点法写对了"和"5 点法写了个
        差不多能用的版本"的判据。写错 action matrix 时也能给出 10 个候选，
        有噪声时也能挑出看起来合理的解，只有这个数值会从 1e-13 跳到 1e-2。
        """
        view = _two_view(seed=0)
        sols = essential_5point(view["uv1"], view["uv2"], K_TEST, K_TEST)
        self.assertGreaterEqual(len(sols), 1)
        self.assertLessEqual(len(sols), 10)
        e_gt = _truth_essential(view["R_rel"], view["t_rel"])
        best = min(_essential_error(e, e_gt) for e in sols)
        self.assertLess(best, 1e-9, f"最小的 ‖E−E_gt‖ 只到 {best:.2e}")

    def test_candidates_are_normalized(self) -> None:
        view = _two_view(seed=1)
        for emat in essential_5point(view["uv1"], view["uv2"], K_TEST, K_TEST):
            self.assertAlmostEqual(float(np.linalg.norm(emat)), 1.0, places=10)

    def test_candidates_satisfy_essential_manifold(self) -> None:
        """每个候选都必须满足 ``det(E)=0`` 与 ``2EEᵀE − tr(EEᵀ)E = 0``。

        这两条正是求解时强加的约束，反过来说：如果解出来不满足，说明
        10×20 消元块或特征值回代写错了。
        """
        view = _two_view(seed=2)
        for emat in essential_5point(view["uv1"], view["uv2"], K_TEST, K_TEST):
            self.assertLess(abs(float(np.linalg.det(emat))), 1e-10)
            eet = emat @ emat.T
            resid = 2.0 * eet @ emat - float(np.trace(eet)) * emat
            self.assertLess(float(np.linalg.norm(resid)), 1e-10)

    def test_epipolar_residual_zero(self) -> None:
        """真解对输入的 5 组点必须严格满足 ``x₂ᵀ E x₁ = 0``。"""
        view = _two_view(seed=3)
        sols = essential_5point(view["uv1"], view["uv2"], K_TEST, K_TEST)
        e_gt = _truth_essential(view["R_rel"], view["t_rel"])
        best = min(sols, key=lambda e: _essential_error(e, e_gt))
        a = normalize_observations(view["uv1"], K_TEST)
        b = normalize_observations(view["uv2"], K_TEST)
        for i in range(5):
            x1 = np.array([a[i, 0], a[i, 1], 1.0])
            x2 = np.array([b[i, 0], b[i, 1], 1.0])
            self.assertLess(abs(float(x2 @ best @ x1)), 1e-12)

    def test_rotation_after_decomposition(self) -> None:
        """把真解送进 ``recover_pose``，旋转应该精确复原。"""
        from algobox.vision.geometry import recover_pose

        view = _two_view(seed=4)
        sols = essential_5point(view["uv1"], view["uv2"], K_TEST, K_TEST)
        e_gt = _truth_essential(view["R_rel"], view["t_rel"])
        best = min(sols, key=lambda e: _essential_error(e, e_gt))
        rot, _t, _idx, _mask = recover_pose(best, view["uv1"], view["uv2"], K_TEST, K_TEST)
        self.assertLess(_rotation_angle_deg(view["R_rel"], rot), 1e-6)

    def test_requires_exactly_five_points(self) -> None:
        view = _two_view(seed=5, n=6)
        with self.assertRaises(ValueError):
            essential_5point(view["uv1"], view["uv2"], K_TEST, K_TEST)

    def test_degenerate_configuration_returns_empty(self) -> None:
        """5 个点全重合：零空间退化，解不唯一，应返回空列表而不是瞎给一个。"""
        same = np.tile(np.array([[320.0, 240.0]]), (5, 1))
        sols = essential_5point(same, same, K_TEST, K_TEST)
        self.assertEqual(sols, [])


class TestP3P(unittest.TestCase):
    def _setup(self, seed: int = 0, n: int = 4):
        view = _two_view(seed=seed, n=n)
        return view

    def test_exact_pose(self) -> None:
        """3 点无噪声：必须**精确**恢复位姿（三角形是刚体）。

        阈值取 1e-7 度而不是 1e-3：三点解是闭式的，没有最小二乘近似，
        任何 1e-3 量级的残差都意味着多项式系数或基构造有系统性偏差。
        """
        view = self._setup(seed=0)
        bearings = bearings_from_pixels(view["uv1"][:3], K_TEST)
        sols = p3p(view["X"][:3], bearings)
        self.assertGreaterEqual(len(sols), 1)
        self.assertLessEqual(len(sols), 4)
        best_rot = min(_rotation_angle_deg(view["R1"], r) for r, _t in sols)
        self.assertLess(best_rot, 1e-7, f"最好解的旋转误差 {best_rot:.2e}°")

    def test_translation_exact(self) -> None:
        view = self._setup(seed=1)
        bearings = bearings_from_pixels(view["uv1"][:3], K_TEST)
        sols = p3p(view["X"][:3], bearings)
        best = min(sols, key=lambda p: _rotation_angle_deg(view["R1"], p[0]))
        np.testing.assert_allclose(best[1], view["t1"], atol=1e-7)

    def test_all_solutions_reproject_first_three_points(self) -> None:
        """P3P 的**每一组**解都必须精确重投影这 3 个点。

        这是"歧义"的定义：多个位姿对同一份最小数据给出零残差，所以
        3 个点根本不足以定解，必须靠第 4 个点或 RANSAC。
        """
        view = self._setup(seed=2)
        bearings = bearings_from_pixels(view["uv1"][:3], K_TEST)
        sols = p3p(view["X"][:3], bearings)
        self.assertGreaterEqual(len(sols), 2, "这个配置应该给出多解")
        for rot, tvec in sols:
            xc = view["X"][:3] @ rot.T + tvec
            uv = (K_TEST @ xc.T).T
            uv = uv[:, :2] / uv[:, 2:3]
            np.testing.assert_allclose(uv, view["uv1"][:3], atol=1e-6)

    def test_fourth_point_disambiguates(self) -> None:
        """第 4 个点一投，只有一组解残差可忽略，其余差到几十像素。"""
        view = self._setup(seed=2)
        bearings = bearings_from_pixels(view["uv1"][:3], K_TEST)
        sols = p3p(view["X"][:3], bearings)
        errors = []
        for rot, tvec in sols:
            xc = view["X"][3] @ rot.T + tvec
            uv = (K_TEST @ xc).ravel()
            errors.append(float(np.linalg.norm(uv[:2] / uv[2] - view["uv1"][3])))
        errors.sort()
        self.assertLess(errors[0], 1e-6)
        self.assertGreater(errors[1], 1.0, "第 4 点没起到消歧作用")

    def test_rotations_are_proper(self) -> None:
        view = self._setup(seed=3)
        bearings = bearings_from_pixels(view["uv1"][:3], K_TEST)
        for rot, _t in p3p(view["X"][:3], bearings):
            self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=10)
            np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-12)

    def test_depths_are_positive(self) -> None:
        """解出的相机系三点必须都在相机前方——这是 cheirality 的硬要求。"""
        view = self._setup(seed=4)
        bearings = bearings_from_pixels(view["uv1"][:3], K_TEST)
        for rot, tvec in p3p(view["X"][:3], bearings):
            xc = view["X"][:3] @ rot.T + tvec
            self.assertTrue(np.all(xc[:, 2] > 0.0))

    def test_collinear_points_raise(self) -> None:
        """三点共线时三角形退化，四次多项式没有物理解，应抛 ``ValueError``。"""
        pts = np.array([[0.0, 0.0, 4.0], [0.2, 0.0, 4.0], [0.4, 0.0, 4.0]])
        bearings = np.array([[0.0, 0.0, 1.0], [0.05, 0.0, 1.0], [0.10, 0.0, 1.0]])
        bearings = bearings / np.linalg.norm(bearings, axis=1, keepdims=True)
        with self.assertRaises(ValueError):
            p3p(pts, bearings)

    def test_coincident_points_raise(self) -> None:
        pts = np.array([[0.1, 0.2, 4.0], [0.1, 0.2, 4.0], [0.3, -0.1, 4.5]])
        bearings = bearings_from_pixels(
            np.array([[321.0, 241.0], [321.0, 241.0], [340.0, 230.0]]), K_TEST
        )
        with self.assertRaises(ValueError):
            p3p(pts, bearings)

    def test_zero_bearing_raise(self) -> None:
        pts = np.array([[0.1, 0.2, 4.0], [0.3, -0.1, 4.5], [-0.2, 0.15, 3.8]])
        bearings = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 1.0], [0.0, 0.1, 1.0]])
        with self.assertRaises(ValueError):
            p3p(pts, bearings)


class TestRansacEssential5Point(unittest.TestCase):
    def test_high_outlier_ratio(self) -> None:
        """60% 外点下 5 点法 RANSAC 仍应恢复出正确旋转。

        这个比例下 8 点法需要 1.7e3 次采样才达标，而 5 点法只要 218 次——
        测试里把 ``max_iters`` 限制在 800，正好落在 8 点法跑不动、
        5 点法够用的区间，从而真正验证的是"采样效率"而不是"跑得久"。
        """
        from algobox.vision.geometry import recover_pose

        view = _two_view(seed=7, n=120)
        noisy = view["uv2"].copy()
        rng = np.random.default_rng(3)
        n_out = 72                                    # 60%
        idx = rng.choice(noisy.shape[0], size=n_out, replace=False)
        noisy[idx, 0] = rng.uniform(0, 639, n_out)
        noisy[idx, 1] = rng.uniform(0, 479, n_out)

        emat, mask, rms = ransac_essential_5point(
            view["uv1"], noisy, K_TEST, K_TEST, threshold=2.0, max_iters=800, seed=5
        )
        rot, _t, _idx, _m = recover_pose(emat, view["uv1"], noisy, K_TEST, K_TEST)
        self.assertLess(_rotation_angle_deg(view["R_rel"], rot), 2.0)
        self.assertGreater(int(mask.sum()), 40)
        self.assertLess(rms * K_TEST[0, 0], 3.0)

    def test_clean_data(self) -> None:
        view = _two_view(seed=8, n=60)
        emat, mask, rms = ransac_essential_5point(
            view["uv1"], view["uv2"], K_TEST, K_TEST, threshold=2.0, seed=1
        )
        e_gt = _truth_essential(view["R_rel"], view["t_rel"])
        self.assertLess(_essential_error(emat, e_gt), 1e-8)
        self.assertGreater(int(mask.sum()), 50)
        self.assertLess(rms, 1e-7)

    def test_too_few_points_raise(self) -> None:
        pts = np.zeros((4, 2))
        with self.assertRaises(ValueError):
            ransac_essential_5point(pts, pts, K_TEST, K_TEST)

    def test_hopeless_data_still_returns_matrix(self) -> None:
        """全是随机点（内点率为 0）时不该崩，应退回 8 点法给一个矩阵。"""
        rng = np.random.default_rng(11)
        a = rng.uniform([0, 0], [639, 479], size=(40, 2))
        b = rng.uniform([0, 0], [639, 479], size=(40, 2))
        emat, mask, _rms = ransac_essential_5point(
            a, b, K_TEST, K_TEST, threshold=2.0, max_iters=60, seed=2
        )
        self.assertEqual(emat.shape, (3, 3))
        self.assertEqual(mask.shape, (40,))


class TestPnpRansacSolverSwitch(unittest.TestCase):
    """``pnp_ransac`` 的 ``solver`` 参数：两种采样都要能跑，且结果一致。"""

    def _data(self, outlier_ratio: float = 0.3):
        rng = np.random.default_rng(0)
        pts = np.column_stack(
            [
                rng.uniform(-1.4, 1.4, 120),
                rng.uniform(-0.9, 0.9, 120),
                rng.uniform(2.0, 7.0, 120),
            ]
        )
        rot = project_to_so3(rodrigues(np.array([0.12, -0.08, 0.15])))
        tvec = np.array([0.10, 0.05, 0.40])
        xc = pts @ rot.T + tvec
        uv = (K_TEST @ xc.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        n_out = int(round(outlier_ratio * uv.shape[0]))
        idx = rng.choice(uv.shape[0], size=n_out, replace=False)
        uv[idx, 0] = rng.uniform(0, 639, n_out)
        uv[idx, 1] = rng.uniform(0, 479, n_out)
        return pts, uv, rot, tvec

    def test_dlt_solver(self) -> None:
        pts, uv, rot_gt, t_gt = self._data()
        rot, tvec, mask, rms = pnp_ransac(pts, uv, K_TEST, threshold=2.0, seed=7)
        self.assertLess(_rotation_angle_deg(rot_gt, rot), 0.5)
        np.testing.assert_allclose(tvec, t_gt, atol=0.02)
        self.assertGreater(int(mask.sum()), 70)
        self.assertLess(rms, 2.0)

    def test_p3p_solver(self) -> None:
        pts, uv, rot_gt, t_gt = self._data()
        rot, tvec, mask, rms = pnp_ransac(
            pts, uv, K_TEST, threshold=2.0, seed=7, solver="p3p"
        )
        self.assertLess(_rotation_angle_deg(rot_gt, rot), 0.5)
        np.testing.assert_allclose(tvec, t_gt, atol=0.02)
        self.assertGreater(int(mask.sum()), 70)
        self.assertLess(rms, 2.0)

    def test_both_solvers_agree(self) -> None:
        """两种采样在同一份数据上应收敛到同一个位姿（差 < 0.1°）。"""
        pts, uv, _rot_gt, _t_gt = self._data(outlier_ratio=0.2)
        r1, t1, _m1, _r1 = pnp_ransac(pts, uv, K_TEST, threshold=2.0, seed=3)
        r2, t2, _m2, _r2 = pnp_ransac(pts, uv, K_TEST, threshold=2.0, seed=3, solver="p3p")
        self.assertLess(_rotation_angle_deg(r1, r2), 0.1)
        self.assertLess(float(np.linalg.norm(t1 - t2)), 5e-3)

    def test_unknown_solver_raise(self) -> None:
        pts, uv, _r, _t = self._data()
        with self.assertRaises(ValueError):
            pnp_ransac(pts, uv, K_TEST, solver="homography")

    def test_too_few_points_raise(self) -> None:
        with self.assertRaises(ValueError):
            pnp_ransac(np.zeros((4, 3)), np.zeros((4, 2)), K_TEST, solver="p3p")


class TestSamplingFormula(unittest.TestCase):
    def test_adaptive_iters_orders(self) -> None:
        """采样次数必须随采样点数增加而**指数**增长——这是整篇文章的立论基础。"""
        from algobox.vision.geometry import _adaptive_iters

        w = 0.5
        n8 = _adaptive_iters(w, sample_size=8, confidence=0.999, limit=10**9)
        n6 = _adaptive_iters(w, sample_size=6, confidence=0.999, limit=10**9)
        n5 = _adaptive_iters(w, sample_size=5, confidence=0.999, limit=10**9)
        n3 = _adaptive_iters(w, sample_size=3, confidence=0.999, limit=10**9)
        self.assertGreater(n8, n6)
        self.assertGreater(n6, n5)
        self.assertGreater(n5, n3)
        # w=0.5: N = log(0.001)/log(1-0.5^k)
        self.assertEqual(n8, int(np.ceil(np.log(1e-3) / np.log1p(-(0.5**8)))))
        self.assertEqual(n3, int(np.ceil(np.log(1e-3) / np.log1p(-(0.5**3)))))


if __name__ == "__main__":
    unittest.main()
