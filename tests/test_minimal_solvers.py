"""最小配置求解器（``algobox.vision.minimal_solvers``）的单元测试。

原则和仓库其他测试一致：**断言锚在真值或解析性质上**，不做"跑通即可"的冒烟。

5 点法和 P3P 各有一条极强的、能一眼看出写错的判据：

* 5 点法：无噪声输入下，10 个候选里必须有一个把 ``‖E − E_gt‖`` 打到
  **1e-9 以下**。写错消元/action matrix 时，有噪声的表现和正确实现几乎
  一模一样（都是几十个候选里挑一个），只有这个量级差能区分。
* P3P：三点三角形是刚体，无噪声时恢复的旋转必须是**精确**的（1e-7 度）。
  这里不能容忍 1e-3 度的误差——那说明多项式系数或基构造有常数项的偏差。
* gP3P（广义相机）：同样要求无噪声精确复原；另加两条结构判据——原点全为 0 时
  必须与 ``p3p`` 解集一致，且每个候选对 3 条射线的垂距都是机器精度、深度为正。
* 已知旋转轴 P2P（``pnp_known_axis*``）：无噪声精确复原；每个候选必须精确满足
  先验 ``R w = c`` 与两点射线约束；P3P 的解集里只有真解满足先验（先验消歧）；
  精化后先验严格成立且误差下降。
* 广义相机 6 点相对位姿（``gen_relpose_6pt``）：无噪声精确复原，且精确 180°
  旋转（Cayley 奇点）也必须能解；候选必须正深度、两射线实际相交、旋转合法，
  解数 ≤64。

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
    gen_relpose_6pt,
    gp3p,
    gpnp_ransac,
    gpnp_refine,
    normalize_observations,
    p3p,
    pnp_known_axis,
    pnp_known_axis_ransac,
    pnp_known_axis_refine,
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


def _vector_angle_deg(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """两个向量的夹角（度），同样用 atan2 规避 0 附近 ``arccos`` 的 √ε 放大。"""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arctan2(float(np.linalg.norm(np.cross(a, b))), float(a @ b))))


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


class TestGP3P(unittest.TestCase):
    """广义相机 P3P：射线原点可以不同（多相机 rig / 非共点相机）。"""

    def _scene(self):
        """固定配置：3 个相机位姿各异的 rig + 3 个世界点 + 第 4 点。"""
        origins = np.array([[0.0, 0.0, 0.0], [0.55, 0.05, 0.0], [0.05, 0.45, 0.15]])
        points = np.array(
            [[-0.4, 0.2, 2.0], [0.5, -0.1, 2.4], [0.1, 0.35, 2.9], [0.55, 0.15, 2.6]]
        )
        rot = rodrigues(np.array([0.15, -0.10, 0.25]))
        tvec = np.array([0.2, -0.1, 0.6])
        cam_of = np.array([0, 1, 2, 1])
        ray_o = origins[cam_of]
        q = points @ rot.T + tvec
        dirs = q - ray_o
        dirs = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
        return {
            "origins": ray_o,
            "points": points,
            "R": rot,
            "t": tvec,
            "directions": dirs,
        }

    def test_exact_pose(self) -> None:
        """无噪声广义相机 3 点：候选里必须有一个精确复原位姿。"""
        sc = self._scene()
        sols = gp3p(sc["points"][:3], sc["origins"][:3], sc["directions"][:3])
        self.assertGreaterEqual(len(sols), 1)
        self.assertLessEqual(len(sols), 8)
        best_rot = min(_rotation_angle_deg(sc["R"], r) for r, _t in sols)
        self.assertLess(best_rot, 1e-6, f"旋转误差 {best_rot:.2e}°")
        best_t = min(float(np.linalg.norm(t - sc["t"])) for _r, t in sols)
        self.assertLess(best_t, 1e-6)
        for rot, _t in sols:
            self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=10)
            np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-10)

    def test_every_candidate_fits_rays_with_positive_depth(self) -> None:
        """每个候选都必须让 3 条射线各自在某正深度处穿过 R X + t。"""
        sc = self._scene()
        sols = gp3p(sc["points"][:3], sc["origins"][:3], sc["directions"][:3])
        self.assertGreaterEqual(len(sols), 2, "这个配置应该有多个候选（歧义）")
        for rot, tvec in sols:
            q = sc["points"][:3] @ rot.T + tvec
            v = q - sc["origins"][:3]
            depth = np.einsum("ij,ij->i", v, sc["directions"][:3])
            perp = v - depth[:, None] * sc["directions"][:3]
            self.assertTrue(np.all(depth > 0.0))
            self.assertLess(float(np.max(np.linalg.norm(perp, axis=1))), 1e-6)

    def test_fourth_point_disambiguates(self) -> None:
        """第 4 条射线一对，只有一个候选的垂距是机器精度级别。"""
        sc = self._scene()
        sols = gp3p(sc["points"][:3], sc["origins"][:3], sc["directions"][:3])
        errs = []
        for rot, tvec in sols:
            q = sc["points"][3] @ rot.T + tvec
            v = q - sc["origins"][3]
            depth = float(v @ sc["directions"][3])
            errs.append(float(np.linalg.norm(v - depth * sc["directions"][3])))
        errs.sort()
        self.assertLess(errs[0], 1e-9)
        self.assertGreater(errs[1], 1e-2, "第 4 点没有区分开候选")

    def test_central_origins_match_p3p(self) -> None:
        """所有射线原点为 0 时必须退化为普通 P3P：相同的解集。"""
        view = _two_view(seed=0)
        pts = view["X"][:3]
        bearings = bearings_from_pixels(view["uv1"][:3], K_TEST)
        pos_p3p = p3p(pts, bearings)
        pos_gp = gp3p(pts, np.zeros((3, 3)), bearings)
        self.assertEqual(len(pos_p3p), len(pos_gp))
        self.assertGreaterEqual(len(pos_gp), 1)
        for rot, tvec in pos_gp:
            ok = any(
                _rotation_angle_deg(rot, r) < 1e-6
                and float(np.linalg.norm(tvec - t)) < 1e-6
                for r, t in pos_p3p
            )
            self.assertTrue(ok, "gP3P 在原点为 0 时与 p3p 解不一致")

    def test_scale_equivariance(self) -> None:
        """把世界点与射线原点同乘 s：旋转不变，平移乘 s，解数不变。"""
        sc = self._scene()
        k = 2.5
        sols = gp3p(sc["points"][:3], sc["origins"][:3], sc["directions"][:3])
        scaled = gp3p(sc["points"][:3] * k, sc["origins"][:3] * k, sc["directions"][:3])
        self.assertEqual(len(sols), len(scaled))
        for rot, tvec in sols:
            ok = any(
                _rotation_angle_deg(rot, r) < 1e-6
                and float(np.linalg.norm(tvec * k - t)) < 1e-6
                for r, t in scaled
            )
            self.assertTrue(ok)

    def test_degenerate_inputs_raise(self) -> None:
        """共线/重合世界点、零射线方向、非有限值、形状不对都应抛 ValueError。"""
        pts = np.array([[0.0, 0.0, 2.0], [0.3, 0.0, 2.0], [0.6, 0.0, 2.0]])
        o = np.zeros((3, 3))
        d = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]])
        with self.assertRaises(ValueError):
            gp3p(pts, o, d)
        with self.assertRaises(ValueError):
            gp3p(np.tile(np.array([[0.1, 0.2, 2.0]]), (3, 1)), o, d)
        with self.assertRaises(ValueError):
            gp3p(pts, o, np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]]))
        bad = pts.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            gp3p(bad, o, d)
        with self.assertRaises(ValueError):
            gp3p(np.zeros((2, 3)), np.zeros((2, 3)), np.zeros((2, 3)))


class TestGPnPRansac(unittest.TestCase):
    """``gpnp_refine`` / ``gpnp_ransac``：广义相机多视位姿的 LM 与 RANSAC。"""

    def _data(self, n: int = 60, noise_deg: float = 0.2, seed: int = 7, outlier_ratio: float = 0.0):
        rng = np.random.default_rng(seed)
        cam_o = np.array(
            [[0.0, 0.0, 0.0], [0.55, 0.05, 0.0], [0.05, 0.45, 0.15], [0.0, 0.1, 0.5]]
        )
        pts = np.column_stack(
            [
                rng.uniform(-1.4, 1.4, n),
                rng.uniform(-0.9, 0.9, n),
                rng.uniform(1.8, 6.0, n),
            ]
        )
        rot = project_to_so3(rodrigues(np.array([0.12, -0.08, 0.15])))
        tvec = np.array([0.15, 0.05, 0.45])
        origins = cam_o[rng.integers(0, cam_o.shape[0], n)]
        q = pts @ rot.T + tvec
        v = q - origins
        dist = np.linalg.norm(v, axis=1)
        dirs = v / dist[:, None]
        if noise_deg > 0.0:
            ang = np.radians(noise_deg)
            rand = rng.normal(size=dirs.shape)
            rand -= np.sum(rand * dirs, axis=1, keepdims=True) * dirs
            rand /= np.linalg.norm(rand, axis=1, keepdims=True)
            theta = ang * rng.normal(size=n)
            dirs = dirs * np.cos(theta)[:, None] + rand * np.sin(theta)[:, None]
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        out_idx = np.array([], dtype=np.intp)
        if outlier_ratio > 0.0:
            n_out = int(round(outlier_ratio * n))
            out_idx = rng.choice(n, size=n_out, replace=False)
            dirs[out_idx] = rng.normal(size=(n_out, 3))
            dirs[out_idx] /= np.linalg.norm(dirs[out_idx], axis=1, keepdims=True)
            origins[out_idx] = rng.normal(0.0, 0.6, size=(n_out, 3))
        return pts, origins, dirs, rot, tvec, out_idx

    def test_refine_improves_noisy_pose(self) -> None:
        """给一个被扰动的初值，LM 精化应显著降低垂距残差并拉近真值。"""
        pts, origins, dirs, rot_gt, t_gt, _ = self._data(n=40, noise_deg=0.25, seed=3)
        rng = np.random.default_rng(0)
        rot0 = project_to_so3(rodrigues(rng.normal(0.0, 0.04, size=3)) @ rot_gt)
        t0 = t_gt + np.array([0.06, -0.05, 0.08])

        def rms_of(rot: np.ndarray, tvec: np.ndarray) -> float:
            q = pts @ rot.T + tvec
            v = q - origins
            depth = np.einsum("ij,ij->i", v, dirs)
            perp = v - depth[:, None] * dirs
            return float(np.sqrt(np.mean(np.sum(perp * perp, axis=1))))

        rms_before = rms_of(rot0, t0)
        rot, tvec, rms_after = gpnp_refine(pts, origins, dirs, rot0, t0)
        self.assertLess(rms_after, 0.4 * rms_before)
        self.assertAlmostEqual(rms_after, rms_of(rot, tvec), places=10)
        self.assertLess(_rotation_angle_deg(rot_gt, rot), _rotation_angle_deg(rot_gt, rot0))
        self.assertLess(float(np.linalg.norm(tvec - t_gt)), float(np.linalg.norm(t0 - t_gt)))

    def test_ransac_with_outliers(self) -> None:
        """30% 外点 + 0.2° 噪声：3 点 gP3P 采样应收敛并标出外点。"""
        pts, origins, dirs, rot_gt, t_gt, out_idx = self._data(
            n=60, noise_deg=0.2, seed=7, outlier_ratio=0.3
        )
        rot, tvec, mask, rms = gpnp_ransac(
            pts, origins, dirs, threshold=0.10, max_iters=1000, seed=3
        )
        self.assertLess(_rotation_angle_deg(rot_gt, rot), 0.5)
        self.assertLess(float(np.linalg.norm(tvec - t_gt)), 0.05)
        self.assertGreaterEqual(int(mask.sum()), 35)
        self.assertEqual(int(mask[out_idx].sum()), 0)
        self.assertLess(rms, 0.05)

    def test_ransac_clean_data(self) -> None:
        pts, origins, dirs, rot_gt, t_gt, _ = self._data(n=30, noise_deg=0.2, seed=5)
        rot, tvec, mask, rms = gpnp_ransac(pts, origins, dirs, threshold=0.10, seed=1)
        self.assertLess(_rotation_angle_deg(rot_gt, rot), 0.4)
        self.assertLess(float(np.linalg.norm(tvec - t_gt)), 0.05)
        self.assertGreaterEqual(int(mask.sum()), 28)
        self.assertLess(rms, 0.05)

    def test_invalid_arguments_raise(self) -> None:
        pts, origins, dirs, rot, tvec, _ = self._data(n=10, noise_deg=0.0)
        with self.assertRaises(ValueError):
            gpnp_ransac(pts, origins[:-1], dirs, threshold=0.1)
        with self.assertRaises(ValueError):
            gpnp_ransac(pts, origins, dirs, threshold=0.0)
        with self.assertRaises(ValueError):
            gpnp_ransac(pts, origins, dirs, min_inliers=2)
        with self.assertRaises(ValueError):
            gpnp_ransac(pts[:2], origins[:2], dirs[:2])
        bad = dirs.copy()
        bad[0] = 0.0
        with self.assertRaises(ValueError):
            gpnp_ransac(pts, origins, bad)
        with self.assertRaises(ValueError):
            gpnp_refine(pts, origins[:-1], dirs, rot, tvec)

    def test_no_model_returns_empty_mask(self) -> None:
        """完全随机的射线配上极小阈值：不应抛错，返回零掩码与 inf。"""
        rng = np.random.default_rng(13)
        pts = rng.uniform(-1.0, 1.0, size=(12, 3))
        origins = np.zeros((12, 3))
        dirs = rng.normal(size=(12, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        rot, tvec, mask, rms = gpnp_ransac(
            pts, origins, dirs, threshold=1e-9, max_iters=5, seed=0
        )
        self.assertFalse(bool(mask.any()))
        self.assertEqual(float(rms), float("inf"))
        self.assertEqual(rot.shape, (3, 3))
        self.assertEqual(tvec.shape, (3,))


class TestKnownAxisPnp(unittest.TestCase):
    """已知旋转轴 / 重力先验的 2 点 PnP（``pnp_known_axis*``）。

    先验 ``R w = c`` 把位姿砍到 4 自由度，2 个点就是最小配置。
    """

    WORLD_UP = np.array([0.0, 1.0, 0.0])

    def _scene(self, n: int = 40, noise_deg: float = 0.25, seed: int = 7,
               outlier_ratio: float = 0.0, prior_tilt_deg: float = 0.0):
        """在相机系里撒点再反算到世界系，保证所有点都在相机前方。"""
        rng = np.random.default_rng(seed)
        rot_gt = rodrigues(rng.normal(0.0, 0.4, size=3))
        t_gt = rng.normal(0.0, 0.5, size=3)
        pc = np.column_stack(
            [
                rng.uniform(-1.5, 1.5, n),
                rng.uniform(-1.0, 1.0, n),
                rng.uniform(2.5, 6.0, n),
            ]
        )
        pts = (pc - t_gt) @ rot_gt                     # X_c = R X_w + t ⇒ X_w = Rᵀ(X_c − t)
        dirs = pc / np.linalg.norm(pc, axis=1, keepdims=True)
        if noise_deg > 0.0:
            tangent = rng.normal(size=(n, 3))
            tangent -= np.sum(tangent * dirs, axis=1, keepdims=True) * dirs
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
            theta = np.radians(noise_deg) * rng.normal(size=n)
            dirs = dirs * np.cos(theta)[:, None] + tangent * np.sin(theta)[:, None]
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        out_idx = np.array([], dtype=np.intp)
        if outlier_ratio > 0.0:
            n_out = int(round(outlier_ratio * n))
            out_idx = rng.choice(n, size=n_out, replace=False)
            dirs[out_idx] = rng.normal(size=(n_out, 3))
            dirs[out_idx] /= np.linalg.norm(dirs[out_idx], axis=1, keepdims=True)
        cam_up = rot_gt @ self.WORLD_UP
        if prior_tilt_deg > 0.0:
            axis = rng.normal(size=3)
            axis -= (axis @ cam_up) * cam_up
            axis /= np.linalg.norm(axis)
            cam_up = rodrigues(axis * np.radians(prior_tilt_deg)) @ cam_up
        return pts, dirs, rot_gt, t_gt, cam_up, out_idx

    def test_exact_pose(self) -> None:
        """无噪声：20 组随机构型，每组都必须精确复原，且候选数在 1–2 个之间。"""
        counts = {1: 0, 2: 0}
        for seed in range(20):
            pts, dirs, rot_gt, t_gt, cam_up, _ = self._scene(n=2, noise_deg=0.0, seed=seed)
            sols = pnp_known_axis(pts, dirs, self.WORLD_UP, cam_up)
            self.assertGreaterEqual(len(sols), 1)
            self.assertLessEqual(len(sols), 2)
            counts[len(sols)] += 1
            best_rot = min(_rotation_angle_deg(rot_gt, r) for r, _t in sols)
            best_t = min(float(np.linalg.norm(t - t_gt)) for _r, t in sols)
            self.assertLess(best_rot, 1e-6, f"seed={seed} 旋转误差 {best_rot:.2e}°")
            self.assertLess(best_t, 1e-6)
            for rot, _t in sols:
                self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=10)
                np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-10)
        self.assertGreater(counts[2], 0, "随机构型里应当出现两组正深度候选的歧义情形")

    def test_candidates_satisfy_prior_and_bearings(self) -> None:
        """每个候选都必须精确满足先验 ``R w = c``，且对两点角残差机器精度、深度为正。"""
        pts, dirs, _rot_gt, _t_gt, cam_up, _ = self._scene(n=3, noise_deg=0.0, seed=1)
        sols = pnp_known_axis(pts[:2], dirs[:2], self.WORLD_UP, cam_up)
        self.assertEqual(len(sols), 2, "这个固定配置应给出两组正深度候选（歧义）")
        for rot, tvec in sols:
            self.assertLess(_vector_angle_deg(rot @ self.WORLD_UP, cam_up), 1e-5)
            q = pts[:2] @ rot.T + tvec
            depth = np.einsum("ij,ij->i", q, dirs[:2])
            self.assertTrue(np.all(depth > 0.0))
            for i in range(2):
                self.assertLess(_vector_angle_deg(q[i], dirs[i]), 1e-5)

    def test_third_point_disambiguates(self) -> None:
        """只有 2 个点时有 2 组候选；第 3 个点的角误差把真假分开。"""
        pts, dirs, rot_gt, _t_gt, cam_up, _ = self._scene(n=3, noise_deg=0.0, seed=1)
        sols = pnp_known_axis(pts[:2], dirs[:2], self.WORLD_UP, cam_up)
        self.assertEqual(len(sols), 2)
        errs = []
        for rot, tvec in sols:
            q = rot @ pts[2] + tvec
            errs.append(_vector_angle_deg(q, dirs[2]))
        errs.sort()
        self.assertLess(errs[0], 1e-5, "真候选对第 3 点的角误差应是机器精度")
        self.assertGreater(errs[1], 1.0, "另一个候选对第 3 点应明显偏离")
        # 真候选的旋转必须就是真值
        self.assertTrue(any(_rotation_angle_deg(rot_gt, r) < 1e-6 for r, _t in sols))

    def test_prior_disambiguates_p3p(self) -> None:
        """P3P 的解集里按先验 ``angle(R w, c)`` 筛选：只有真解满足先验。"""
        pts, dirs, rot_gt, _t_gt, cam_up, _ = self._scene(n=3, noise_deg=0.0, seed=1)
        sol_p3p = p3p(pts[:3], dirs[:3])
        self.assertGreaterEqual(len(sol_p3p), 2, "这个配置需要 P3P 给出多个候选")
        mismatch = [_vector_angle_deg(r @ self.WORLD_UP, cam_up) for r, _t in sol_p3p]
        best = int(np.argmin(mismatch))
        self.assertLess(mismatch[best], 1e-5, "真解必须先验一致")
        self.assertGreater(max(mismatch), 10.0, "其余 P3P 解应先验失配")
        self.assertLess(_rotation_angle_deg(rot_gt, sol_p3p[best][0]), 1e-6)
        # 先验筛出来的 P3P 解与 2 点求解器的候选之一完全一致
        sols2 = pnp_known_axis(pts[:2], dirs[:2], self.WORLD_UP, cam_up)
        rot_b, t_b = sol_p3p[best]
        self.assertTrue(
            any(
                _rotation_angle_deg(rot_b, r) < 1e-6 and float(np.linalg.norm(t_b - t)) < 1e-6
                for r, t in sols2
            ),
            "先验筛选出的 P3P 解应与 2 点求解器的真候选一致",
        )

    def test_prior_scaling_and_sign_flip_invariance(self) -> None:
        """先验向量等比例缩放、同时反号定义的是同一个旋转族，解集必须一致。"""
        pts, dirs, _rot_gt, _t_gt, cam_up, _ = self._scene(n=2, noise_deg=0.0, seed=1)
        base = pnp_known_axis(pts, dirs, self.WORLD_UP, cam_up)
        self.assertEqual(len(base), 2)
        for world_dir, cam_dir in (
            (5.0 * self.WORLD_UP, 0.3 * cam_up),
            (-self.WORLD_UP, -cam_up),
        ):
            other = pnp_known_axis(pts, dirs, world_dir, cam_dir)
            self.assertEqual(len(other), len(base))
            for r, t in base:
                self.assertTrue(
                    any(
                        _rotation_angle_deg(r, r2) < 1e-6 and float(np.linalg.norm(t - t2)) < 1e-6
                        for r2, t2 in other
                    )
                )

    def test_antiparallel_prior_direction(self) -> None:
        """世界“上”在相机系里恰好翻转 180°（w 与 c 反向）时也要精确复原。"""
        rot_gt = rodrigues(np.array([1.0, 0.0, 0.0]) * np.pi)   # y ↦ −y
        rng = np.random.default_rng(4)
        pc = rng.uniform([-1.5, -1.0, 3.0], [1.5, 1.0, 6.0], size=(2, 3))
        t_gt = np.array([0.1, 0.2, 0.3])
        pts = (pc - t_gt) @ rot_gt
        dirs = pc / np.linalg.norm(pc, axis=1, keepdims=True)
        cam_up = rot_gt @ self.WORLD_UP
        self.assertLess(_vector_angle_deg(cam_up, -self.WORLD_UP), 1e-12)
        sols = pnp_known_axis(pts, dirs, self.WORLD_UP, cam_up)
        self.assertGreaterEqual(len(sols), 1)
        self.assertLess(min(_rotation_angle_deg(rot_gt, r) for r, _t in sols), 1e-6)
        self.assertLess(min(float(np.linalg.norm(t - t_gt)) for _r, t in sols), 1e-6)

    def test_scale_equivariance(self) -> None:
        """世界点同乘 s：旋转不变、平移乘 s、候选数不变。"""
        pts, dirs, _rot_gt, _t_gt, cam_up, _ = self._scene(n=2, noise_deg=0.0, seed=3)
        scale = 2.5
        base = pnp_known_axis(pts, dirs, self.WORLD_UP, cam_up)
        scaled = pnp_known_axis(pts * scale, dirs, self.WORLD_UP, cam_up)
        self.assertEqual(len(base), len(scaled))
        for r, t in scaled:
            self.assertTrue(
                any(
                    _rotation_angle_deg(r, r0) < 1e-6 and float(np.linalg.norm(t - scale * t0)) < 1e-6
                    for r0, t0 in base
                )
            )

    def test_axis_rotation_angle_helpers(self) -> None:
        """内部几何工具：转角投影精确还原真转角、``_rotation_between`` 把 a 转到 b。"""
        from algobox.vision.minimal_solvers import _axis_rotation_angle, _rotation_between

        rng = np.random.default_rng(0)
        for _ in range(20):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            theta = float(rng.uniform(-np.pi + 0.1, np.pi - 0.1))
            self.assertAlmostEqual(
                _axis_rotation_angle(rodrigues(axis * theta), axis), theta, places=10
            )
            other = rng.normal(size=3)
            rot = _rotation_between(axis, other)
            self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=10)
            self.assertLess(_vector_angle_deg(rot @ axis, other), 1e-9)

    def test_refine_projects_and_improves(self) -> None:
        """从一个 6 自由度扰动的初值出发：精化后先验严格成立、角 RMS 与误差都下降。"""
        pts, dirs, rot_gt, t_gt, cam_up, _ = self._scene(n=40, noise_deg=0.25, seed=9)
        rot0 = rodrigues(np.array([0.05, -0.03, 0.02])) @ rot_gt
        t0 = t_gt + np.array([0.03, -0.02, 0.04])
        self.assertGreater(_vector_angle_deg(rot0 @ self.WORLD_UP, cam_up), 1.0)

        def rms_of(rot: np.ndarray, tvec: np.ndarray) -> float:
            q = pts @ rot.T + tvec
            qhat = q / np.linalg.norm(q, axis=1, keepdims=True)
            ang = np.arctan2(
                np.linalg.norm(np.cross(qhat, dirs), axis=1), np.einsum("ij,ij->i", qhat, dirs)
            )
            return float(np.sqrt(np.mean(ang * ang)))

        rot_ref, t_ref, rms = pnp_known_axis_refine(pts, dirs, self.WORLD_UP, cam_up, rot0, t0)
        self.assertLess(_vector_angle_deg(rot_ref @ self.WORLD_UP, cam_up), 1e-5)
        self.assertLess(rms, 0.5 * rms_of(rot0, t0))
        self.assertAlmostEqual(rms, rms_of(rot_ref, t_ref), places=10)
        self.assertLess(_rotation_angle_deg(rot_gt, rot_ref), _rotation_angle_deg(rot_gt, rot0))
        self.assertLess(float(np.linalg.norm(t_ref - t_gt)), float(np.linalg.norm(t0 - t_gt)))

    def test_ransac_with_outliers(self) -> None:
        """40% 外点 + 0.25° 噪声：2 点采样应收敛、标出外点且保持先验。"""
        pts, dirs, rot_gt, t_gt, cam_up, out_idx = self._scene(
            n=60, noise_deg=0.25, seed=11, outlier_ratio=0.4
        )
        rot, tvec, mask, rms = pnp_known_axis_ransac(
            pts, dirs, self.WORLD_UP, cam_up, threshold=0.01, max_iters=2000, seed=0
        )
        self.assertLess(_rotation_angle_deg(rot_gt, rot), 0.3)
        self.assertLess(float(np.linalg.norm(tvec - t_gt)), 0.05)
        self.assertGreaterEqual(int(mask.sum()), 30)
        self.assertEqual(int(mask[out_idx].sum()), 0)
        self.assertLess(rms, 0.01)
        self.assertLess(_vector_angle_deg(rot @ self.WORLD_UP, cam_up), 1e-5)

    def test_ransac_clean_data(self) -> None:
        pts, dirs, rot_gt, t_gt, cam_up, _ = self._scene(n=30, noise_deg=0.2, seed=5)
        rot, tvec, mask, rms = pnp_known_axis_ransac(
            pts, dirs, self.WORLD_UP, cam_up, threshold=0.01, seed=1
        )
        self.assertLess(_rotation_angle_deg(rot_gt, rot), 0.3)
        self.assertLess(float(np.linalg.norm(tvec - t_gt)), 0.05)
        self.assertGreaterEqual(int(mask.sum()), 28)
        self.assertLess(rms, 0.01)

    def test_ransac_high_outlier_ratio_with_small_budget(self) -> None:
        """外点 70%：``w²`` 采样在 120 次预算内就能收敛（P3P 的 ``w³`` 需要更多）。"""
        pts, dirs, rot_gt, _t_gt, cam_up, out_idx = self._scene(
            n=60, noise_deg=0.25, seed=21, outlier_ratio=0.7
        )
        rot, tvec, mask, rms = pnp_known_axis_ransac(
            pts, dirs, self.WORLD_UP, cam_up, threshold=0.01, max_iters=120, seed=1
        )
        self.assertLess(_rotation_angle_deg(rot_gt, rot), 0.4)
        self.assertGreaterEqual(int(mask.sum()), 14)
        self.assertEqual(int(mask[out_idx].sum()), 0)
        self.assertLess(rms, 0.01)

    def test_degenerate_configurations_return_empty(self) -> None:
        """射线都垂直于旋转轴、或 ΔY 平行于轴（θ 不可观）：返回空列表而不是垃圾解。"""
        # 两条射线都在 xy 平面内 → c·d_i = 0；线性方程退化为 0 = k
        rays = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertEqual(
            pnp_known_axis(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]), rays,
                           [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
            [],
        )
        self.assertEqual(
            pnp_known_axis(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 2.0]]), rays,
                           [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
            [],
        )
        # ΔY 平行于旋转轴 c：绕 c 旋转不改变 Y0 − Y1，θ 定不出来
        pts_para = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 3.0]])
        dirs = np.array([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]])
        self.assertEqual(
            pnp_known_axis(pts_para, dirs, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
            [],
        )

    def test_invalid_inputs_raise(self) -> None:
        pts, dirs, _rot_gt, _t_gt, cam_up, _ = self._scene(n=6, noise_deg=0.0, seed=2)
        wup = self.WORLD_UP
        with self.assertRaises(ValueError):
            pnp_known_axis(pts[:3], dirs[:3], wup, cam_up)
        with self.assertRaises(ValueError):
            pnp_known_axis(pts[:1], dirs[:1], wup, cam_up)
        with self.assertRaises(ValueError):
            pnp_known_axis(np.stack([pts[0], pts[0]]), dirs[:2], wup, cam_up)
        with self.assertRaises(ValueError):
            pnp_known_axis(pts[:2], np.zeros((2, 3)), wup, cam_up)
        with self.assertRaises(ValueError):
            pnp_known_axis(pts[:2], dirs[:2], np.zeros(3), cam_up)
        with self.assertRaises(ValueError):
            pnp_known_axis(pts[:2], dirs[:2], wup, np.zeros(3))
        bad = pts[:2].copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            pnp_known_axis(bad, dirs[:2], wup, cam_up)
        # 精化
        with self.assertRaises(ValueError):
            pnp_known_axis_refine(pts, dirs[:-1], wup, cam_up, np.eye(3), np.zeros(3))
        with self.assertRaises(ValueError):
            pnp_known_axis_refine(np.zeros((0, 3)), np.zeros((0, 3)), wup, cam_up, np.eye(3), np.zeros(3))
        bad_dirs = dirs.copy()
        bad_dirs[0] = 0.0
        with self.assertRaises(ValueError):
            pnp_known_axis_refine(pts, bad_dirs, wup, cam_up, np.eye(3), np.zeros(3))
        # RANSAC
        with self.assertRaises(ValueError):
            pnp_known_axis_ransac(pts, dirs[:-1], wup, cam_up)
        with self.assertRaises(ValueError):
            pnp_known_axis_ransac(pts, dirs, wup, cam_up, threshold=0.0)
        with self.assertRaises(ValueError):
            pnp_known_axis_ransac(pts, dirs, wup, cam_up, max_iters=0)
        with self.assertRaises(ValueError):
            pnp_known_axis_ransac(pts, dirs, wup, cam_up, min_inliers=2)
        with self.assertRaises(ValueError):
            pnp_known_axis_ransac(pts[:2], dirs[:2], wup, cam_up)
        with self.assertRaises(ValueError):
            pnp_known_axis_ransac(pts, bad_dirs, wup, cam_up)
        with self.assertRaises(ValueError):
            pnp_known_axis_ransac(pts, dirs, np.zeros(3), cam_up)

    def test_no_model_returns_empty_mask(self) -> None:
        """随机方向 + 极小阈值：不抛错，返回零掩码、``inf`` 与合法形状。"""
        rng = np.random.default_rng(13)
        pts = rng.uniform(-1.0, 1.0, size=(12, 3))
        dirs = rng.normal(size=(12, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        wup = self.WORLD_UP
        cam_up = np.array([0.0, 1.0, 0.0])
        rot, tvec, mask, rms = pnp_known_axis_ransac(
            pts, dirs, wup, cam_up, threshold=1e-9, max_iters=5, seed=0
        )
        self.assertFalse(bool(mask.any()))
        self.assertEqual(float(rms), float("inf"))
        self.assertEqual(rot.shape, (3, 3))
        self.assertEqual(tvec.shape, (3,))


class TestGenRelpose6pt(unittest.TestCase):
    """广义相机 6 点相对位姿：两台 rig 各 6 条对应射线，最多 64 组复解。"""

    def _scene(self, rot: np.ndarray | None = None, tvec: np.ndarray | None = None, seed: int = 3):
        rng = np.random.default_rng(seed)
        rot = rodrigues(np.array([0.2, -0.1, 0.3])) if rot is None else rot
        tvec = np.array([0.3, -0.7, 1.2]) if tvec is None else tvec
        p1 = rng.normal(scale=0.5, size=(6, 3))
        d1 = rng.normal(size=(6, 3))
        d1 /= np.linalg.norm(d1, axis=1, keepdims=True)
        s1 = rng.uniform(2.0, 5.0, size=6)
        x = p1 + s1[:, None] * d1
        x2 = x @ rot.T + tvec
        p2 = rng.normal(scale=0.5, size=(6, 3))
        v = x2 - p2
        d2 = v / np.linalg.norm(v, axis=1, keepdims=True)
        return {
            "origins1": p1,
            "directions1": d1,
            "origins2": p2,
            "directions2": d2,
            "R": rot,
            "t": tvec,
        }

    def _best_errors(self, sols, sc):
        best_rot = min(_rotation_angle_deg(sc["R"], r) for r, _t in sols)
        best_t = min(float(np.linalg.norm(t - sc["t"])) for _r, t in sols)
        return best_rot, best_t

    def _assert_candidates_fit(self, sols, sc: dict) -> None:
        o1, d1 = sc["origins1"], sc["directions1"]
        o2, d2 = sc["origins2"], sc["directions2"]
        for rot, tvec in sols:
            self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=10)
            np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-10)
            for i in range(6):
                mat = np.stack([rot @ d1[i], -d2[i]], axis=1)
                w = o2[i] - rot @ o1[i] - tvec
                depths = np.linalg.lstsq(mat, w, rcond=None)[0]
                self.assertTrue(np.all(depths > 0.0), "正深度过滤漏掉了负深度解")
                self.assertLess(
                    float(np.linalg.norm(mat @ depths - w)),
                    1e-6 * max(1.0, float(np.linalg.norm(w))),
                )

    def test_exact_recovery_and_nonunit_directions(self) -> None:
        """无噪声 6 条对应射线必须精确复原 R、t；方向不要求预先单位化。"""
        sc = self._scene(seed=3)
        sols = gen_relpose_6pt(
            sc["origins1"], sc["directions1"], sc["origins2"], sc["directions2"]
        )
        self.assertGreaterEqual(len(sols), 1)
        self.assertLessEqual(len(sols), 64, "广义相对位姿最多 64 组复解")
        best_rot, best_t = self._best_errors(sols, sc)
        self.assertLess(best_rot, 1e-6, f"旋转误差 {best_rot:.2e}°")
        self.assertLess(best_t, 1e-6, f"平移误差 {best_t:.2e}")
        self._assert_candidates_fit(sols, sc)

        scaled_dirs1 = sc["directions1"] * np.linspace(0.3, 4.0, 6)[:, None]
        scaled_dirs2 = sc["directions2"] * np.linspace(3.0, 0.2, 6)[:, None]
        sols2 = gen_relpose_6pt(
            sc["origins1"], scaled_dirs1, sc["origins2"], scaled_dirs2
        )
        best_rot2, best_t2 = self._best_errors(sols2, sc)
        self.assertLess(best_rot2, 1e-6)
        self.assertLess(best_t2, 1e-6)

    def test_exact_180_degree_rotations(self) -> None:
        """精确 180° 旋转（Cayley 参数奇点）必须可解：固定换元把仿射图移开。"""
        axes = (
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.3, 0.4, 0.5]) / np.linalg.norm([0.3, 0.4, 0.5]),
        )
        for axis in axes:
            rot_pi = rodrigues(axis * np.pi)
            sc = self._scene(rot=rot_pi, tvec=np.array([0.3, -0.7, 1.2]), seed=3)
            sols = gen_relpose_6pt(
                sc["origins1"], sc["directions1"], sc["origins2"], sc["directions2"]
            )
            self.assertGreaterEqual(len(sols), 1)
            best_rot, best_t = self._best_errors(sols, sc)
            self.assertLess(best_rot, 1e-6, f"180° 轴 {axis}: 旋转误差 {best_rot:.2e}°")
            self.assertLess(best_t, 1e-6, f"180° 轴 {axis}: 平移误差 {best_t:.2e}")

    def test_scale_offset_equivariance(self) -> None:
        """两台相机原点各自缩放 + 平移：旋转不变，t 按 t'=s t − R shift1 + shift2 变。"""
        sc = self._scene(seed=5)
        rng = np.random.default_rng(5)
        shift1 = rng.normal(size=3)
        shift2 = rng.normal(size=3)
        scale = 1000.0
        sols = gen_relpose_6pt(
            sc["origins1"] * scale + shift1,
            sc["directions1"],
            sc["origins2"] * scale + shift2,
            sc["directions2"],
        )
        self.assertGreaterEqual(len(sols), 1)
        t_exp = scale * sc["t"] - sc["R"] @ shift1 + shift2
        best_rot = min(_rotation_angle_deg(sc["R"], r) for r, _t in sols)
        best_t = min(float(np.linalg.norm(t - t_exp)) for _r, t in sols)
        self.assertLess(best_rot, 1e-6)
        self.assertLess(best_t, 1e-5 * max(1.0, float(np.linalg.norm(t_exp))))

    def test_permutation_invariance(self) -> None:
        """对应点顺序打乱不改变解集（只验证真解仍被精确恢复）。"""
        sc = self._scene(seed=7)
        order = np.array([3, 0, 5, 1, 4, 2])
        sols = gen_relpose_6pt(
            sc["origins1"][order],
            sc["directions1"][order],
            sc["origins2"][order],
            sc["directions2"][order],
        )
        self.assertGreaterEqual(len(sols), 1)
        best_rot, best_t = self._best_errors(sols, sc)
        self.assertLess(best_rot, 1e-6)
        self.assertLess(best_t, 1e-6)

    def test_degenerate_configuration_returns_empty(self) -> None:
        """所有射线方向相同时约束退化，应优雅返回空列表而不是抛异常或返回垃圾。"""
        rng = np.random.default_rng(0)
        o1 = rng.normal(size=(6, 3))
        o2 = rng.normal(size=(6, 3))
        d = np.tile(np.array([[0.0, 0.0, 1.0]]), (6, 1))
        self.assertEqual(gen_relpose_6pt(o1, d, o2, d), [])

    def test_invalid_inputs_raise(self) -> None:
        sc = self._scene(seed=2)
        o1, d1, o2, d2 = (
            sc["origins1"],
            sc["directions1"],
            sc["origins2"],
            sc["directions2"],
        )
        with self.assertRaises(ValueError):
            gen_relpose_6pt(o1[:5], d1[:5], o2[:5], d2[:5])
        with self.assertRaises(ValueError):
            gen_relpose_6pt(o1, d1[:, :2], o2, d2)
        bad = o2.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            gen_relpose_6pt(o1, d1, bad, d2)
        bad_dir = d1.copy()
        bad_dir[1] = 0.0
        with self.assertRaises(ValueError):
            gen_relpose_6pt(o1, bad_dir, o2, d2)
        with self.assertRaises(ValueError):
            gen_relpose_6pt(o1, d1, o2, d2, iters=-1)


class TestSamplingFormula(unittest.TestCase):
    def test_adaptive_iters_orders(self) -> None:
        """采样次数必须随采样点数增加而**指数**增长——这是整篇文章的立论基础。"""
        from algobox.vision.geometry import _adaptive_iters

        w = 0.5
        n8 = _adaptive_iters(w, sample_size=8, confidence=0.999, limit=10**9)
        n6 = _adaptive_iters(w, sample_size=6, confidence=0.999, limit=10**9)
        n5 = _adaptive_iters(w, sample_size=5, confidence=0.999, limit=10**9)
        n3 = _adaptive_iters(w, sample_size=3, confidence=0.999, limit=10**9)
        n2 = _adaptive_iters(w, sample_size=2, confidence=0.999, limit=10**9)
        self.assertGreater(n8, n6)
        self.assertGreater(n6, n5)
        self.assertGreater(n5, n3)
        self.assertGreater(n3, n2)
        # w=0.5: N = log(0.001)/log(1-0.5^k)
        self.assertEqual(n8, int(np.ceil(np.log(1e-3) / np.log1p(-(0.5**8)))))
        self.assertEqual(n3, int(np.ceil(np.log(1e-3) / np.log1p(-(0.5**3)))))
        self.assertEqual(n2, int(np.ceil(np.log(1e-3) / np.log1p(-(0.5**2)))))


if __name__ == "__main__":
    unittest.main()
