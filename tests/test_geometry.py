"""多视图几何（``algobox.vision.geometry``）的单元测试。

原则和仓库其他测试一致：**断言全都锚在解析解或真值上**，不做"跑通即可"的冒烟。
凡是能闭式验证的都验到机器精度（1e-9 量级），凡是统计性质的（RANSAC 内点率、
噪声下的误差量级）都给出宽松但仍能抓住"实现写错"的阈值。

运行：``python -m unittest tests.test_geometry -v``
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision.geometry import (
    compose_pose,
    decompose_essential,
    disparity_to_depth,
    essential_from_fundamental,
    fundamental_8point,
    invert_pose,
    normalize_points,
    pnp_dlt,
    pnp_ransac,
    pnp_refine,
    project_to_so3,
    ransac_fundamental,
    recover_pose,
    rectify_stereo,
    reprojection_error,
    rodrigues,
    rot_to_rvec,
    sampson_distance,
    skew,
    solve_ax_xb,
    transform_points,
    triangulate_dlt,
)

K_TEST = np.array([[800.0, 0.0, 319.5], [0.0, 800.0, 239.5], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (480, 640)


def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """两个旋转矩阵之间的夹角（度）。

    用 ``atan2(sinθ, cosθ)`` 而不是 ``arccos``：夹角趋近 0 时 ``cosθ`` 算成
    ``1 − ε``（ε ≈ 1e-16），``arccos`` 会把它开方放大成 ``√(2ε) ≈ 1.5e-8 rad
    ≈ 8.6e-7°`` 的**假误差**——于是"完全相同"的两个矩阵会测出 1.2e-6° 而不是 0，
    判定 ``< 1e-6`` 是否成立就取决于 BLAS 末位舍入，同一个提交在不同 runner 上
    会时而通过时而失败（实测 ubuntu/py3.11 失败、windows/py3.12 通过）。
    ``sinθ`` 取自反对称部分，量级只有 1e-16，``atan2`` 不会放大它。
    """
    rel = np.asarray(rot_a, dtype=np.float64).T @ np.asarray(rot_b, dtype=np.float64)
    cos_t = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    skew_norm = float(np.linalg.norm(
        [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]
    ))
    return float(np.degrees(np.arctan2(0.5 * skew_norm, cos_t)))


def _direction_angle_deg(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """两个方向向量的夹角（度），同样用 ``atan2`` 避免 0 附近的 ``arccos`` 放大。"""
    a = np.asarray(vec_a, dtype=np.float64).reshape(3)
    b = np.asarray(vec_b, dtype=np.float64).reshape(3)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    a = a / norm_a
    b = b / norm_b
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), float(a @ b))))


def _scene(n: int = 120, seed: int = 0) -> np.ndarray:
    """相机前方的随机三维点（深度 2~8，保证所有点都在两个视角前方）。"""
    rng = np.random.default_rng(seed)
    return np.stack(
        [rng.uniform(-1.5, 1.5, n), rng.uniform(-1.0, 1.0, n), rng.uniform(2.0, 8.0, n)], axis=1
    )


def _project(points3d: np.ndarray, rot: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """世界点 → 像素（无畸变）。"""
    xc = points3d @ rot.T + tvec.reshape(1, 3)
    return (xc[:, :2] / xc[:, 2:3]) @ K_TEST[:2, :2].T + K_TEST[:2, 2]


def _two_views(n: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """返回 ``(X, uv1, uv2, R, t)``，右相机相对左相机有旋转与平移。"""
    x = _scene(n, seed)
    rot = rodrigues(np.array([0.05, -0.12, 0.03]))
    tvec = np.array([-0.45, 0.02, 0.08])
    return x, _project(x, np.eye(3), np.zeros(3)), _project(x, rot, tvec), rot, tvec


# --------------------------------------------------------------------------- #
class TestRotationPrimitives(unittest.TestCase):
    """旋转表示与 SO(3) 投影。"""

    def test_skew_matches_cross_product(self) -> None:
        rng = np.random.default_rng(1)
        v, u = rng.normal(size=3), rng.normal(size=3)
        np.testing.assert_allclose(skew(v) @ u, np.cross(v, u), atol=1e-12)
        np.testing.assert_allclose(skew(v), -skew(v).T, atol=1e-12)

    def test_rodrigues_known_values(self) -> None:
        """绕 z 轴 90° 的闭式结果；零旋转应为单位阵。"""
        rot = rodrigues(np.array([0.0, 0.0, np.pi / 2.0]))
        expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(rot, expected, atol=1e-12)
        np.testing.assert_allclose(rodrigues(np.zeros(3)), np.eye(3), atol=1e-12)

    def test_rodrigues_round_trip(self) -> None:
        for rvec in ([0.3, -0.2, 0.9], [1e-9, 0.0, 0.0], [np.pi - 1e-7, 0.0, 0.0],
                     [0.0, np.pi, 0.0]):
            rot = rodrigues(np.array(rvec))
            back = rodrigues(rot_to_rvec(rot))
            self.assertLess(float(np.abs(back - rot).max()), 1e-6, f"rvec={rvec}")

    def test_angle_metric_stable_at_zero(self) -> None:
        """回归测试：``arccos`` 度量在 0 附近会把 1 ULP 放大成 8.5e-7°。

        ``cosθ = 1 − ε`` 时 ``arccos`` 给 ``√(2ε)``：ε 只要差 1 个 ULP，误差就从
        0 跳到 8.5e-7°，2 个 ULP 是 1.207e-6°。这类"假误差"曾让同一份提交在
        ubuntu/py3.11 失败、windows/py3.12 通过。``atan2`` 版下自比较必须是 0。
        """
        rot = rodrigues(np.array([0.05, -0.12, 0.03]))
        self.assertLess(_rotation_angle_deg(rot, rot), 1e-9)
        self.assertLess(_direction_angle_deg(np.array([0.3, -0.1, 0.9]),
                                             np.array([0.3, -0.1, 0.9])), 1e-9)
        # 逆变换后的位姿与自身比较：旋转部分应为单位阵，真误差必须是 0
        inv_rot, _inv_t = invert_pose(rot, np.array([0.2, -0.3, 1.0]))
        self.assertLess(_rotation_angle_deg(rot @ inv_rot, np.eye(3)), 1e-9)

    def test_rot_to_rvec_identity_is_exactly_zero(self) -> None:
        """单位矩阵不能解出 1.5e-8 rad 的假旋转（``arccos`` 版会）。"""
        np.testing.assert_array_equal(rot_to_rvec(np.eye(3)), np.zeros(3))
        # 极小旋转也要如实还原：1e-4 rad 相对误差 < 1e-6
        tiny = np.array([1e-4, 0.0, 0.0])
        back = rot_to_rvec(rodrigues(tiny))
        self.assertLess(float(np.abs(back - tiny).max()), 1e-9)

    def test_project_to_so3_fixes_scale_and_reflection(self) -> None:
        rng = np.random.default_rng(2)
        # 带缩放 + 剪切 + 噪声的近正交阵
        base = rodrigues(rng.normal(size=3))
        dirty = base @ (np.eye(3) + 0.05 * rng.normal(size=(3, 3)))
        clean = project_to_so3(dirty)
        np.testing.assert_allclose(clean @ clean.T, np.eye(3), atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(clean)), 1.0, places=12)
        # 反射矩阵（det = -1）也必须被翻成真旋转
        mirror = project_to_so3(np.diag([1.0, 1.0, -1.0]))
        self.assertAlmostEqual(float(np.linalg.det(mirror)), 1.0, places=12)

    def test_pose_helpers(self) -> None:
        rot = rodrigues(np.array([0.2, -0.4, 0.1]))
        tvec = np.array([0.3, -0.2, 1.5])
        inv_rot, inv_t = invert_pose(rot, tvec)
        # (R, t) ∘ (R, t)⁻¹ = 单位位姿
        comp_rot, comp_t = compose_pose((rot, tvec), (inv_rot, inv_t))
        np.testing.assert_allclose(comp_rot, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(comp_t, np.zeros(3), atol=1e-12)
        # 变换点后再逆变换应回到原点
        pts = _scene(5, seed=3)
        back = transform_points(transform_points(pts, rot, tvec), inv_rot, inv_t)
        np.testing.assert_allclose(back, pts, atol=1e-12)


# --------------------------------------------------------------------------- #
class TestNormalization(unittest.TestCase):
    """Hartley 归一化。"""

    def test_centroid_and_scale(self) -> None:
        pts = np.array([[0.0, 0.0], [640.0, 0.0], [0.0, 480.0], [640.0, 480.0]])
        norm, t = normalize_points(pts)
        np.testing.assert_allclose(norm.mean(axis=0), np.zeros(2), atol=1e-12)
        self.assertAlmostEqual(float(np.mean(np.linalg.norm(norm, axis=1))), np.sqrt(2.0), places=12)
        # T 必须把原点映射到归一化点（齐次意义下）
        homog = np.hstack([pts, np.ones((pts.shape[0], 1))]) @ t.T
        np.testing.assert_allclose(homog[:, :2] / homog[:, 2:3], norm, atol=1e-10)

    def test_coincident_points_raise(self) -> None:
        with self.assertRaises(ValueError):
            normalize_points(np.zeros((5, 2)))


# --------------------------------------------------------------------------- #
class TestFundamental(unittest.TestCase):
    """基础矩阵与 Sampson 距离。"""

    def test_exact_without_noise(self) -> None:
        _x, uv1, uv2, _r, _t = _two_views()
        fmat = fundamental_8point(uv1, uv2)
        self.assertLess(float(sampson_distance(fmat, uv1, uv2).max()), 1e-9)
        # 秩 2：三阶行列式必须为 0（不是"很小"，而是在浮点意义下为 0）
        self.assertLess(abs(float(np.linalg.det(fmat))), 1e-12)
        self.assertAlmostEqual(float(np.linalg.norm(fmat)), 1.0, places=12)

    def test_epipolar_constraint_direction(self) -> None:
        """``x₂ᵀ F x₁ = 0`` 的转置关系：Fᵀ 的极线属于第一幅图。"""
        _x, uv1, uv2, _r, _t = _two_views(seed=4)
        fmat = fundamental_8point(uv1, uv2)
        h1 = np.hstack([uv1, np.ones((uv1.shape[0], 1))])
        h2 = np.hstack([uv2, np.ones((uv2.shape[0], 1))])
        residual = np.einsum("ij,ij->i", h2, h1 @ fmat.T)
        self.assertLess(float(np.abs(residual).max()), 1e-9)

    def test_minimal_eight_points(self) -> None:
        _x, uv1, uv2, _r, _t = _two_views()
        fmat = fundamental_8point(uv1[:8], uv2[:8])
        self.assertLess(float(sampson_distance(fmat, uv1, uv2).max()), 1e-9)

    def test_insufficient_points_raise(self) -> None:
        _x, uv1, uv2, _r, _t = _two_views()
        with self.assertRaises(ValueError):
            fundamental_8point(uv1[:7], uv2[:7])
        with self.assertRaises(ValueError):
            fundamental_8point(uv1, uv2[:-1])

    def test_sampson_is_zero_on_perfect_correspondence(self) -> None:
        """Sampson 距离对精确对应点必须为 0，且对极线上的点不敏感。"""
        _x, uv1, uv2, _r, _t = _two_views(seed=5)
        fmat = fundamental_8point(uv1, uv2)
        self.assertLess(float(sampson_distance(fmat, uv1[:5], uv2[:5]).max()), 1e-9)


# --------------------------------------------------------------------------- #
class TestRansacFundamental(unittest.TestCase):
    """RANSAC 求 F。"""

    def test_outliers_rejected(self) -> None:
        x, uv1, uv2, rot, tvec = _two_views(seed=6)
        rng = np.random.default_rng(7)
        n1 = uv1 + rng.normal(0.0, 0.3, uv1.shape)
        n2 = uv2 + rng.normal(0.0, 0.3, uv2.shape)
        idx = rng.choice(x.shape[0], size=30, replace=False)
        n2[idx, 0] = rng.uniform(0, IMAGE_SIZE[1], idx.size)
        n2[idx, 1] = rng.uniform(0, IMAGE_SIZE[0], idx.size)
        outlier = np.zeros(x.shape[0], dtype=bool)
        outlier[idx] = True

        fmat, mask = ransac_fundamental(n1, n2, threshold=1.5, seed=3)
        precision = float((mask & ~outlier).sum()) / max(float(mask.sum()), 1.0)
        self.assertGreater(precision, 0.95, "内点里混进了外点")
        self.assertGreater(float((mask & ~outlier).sum()) / float((~outlier).sum()), 0.9)

        ess = essential_from_fundamental(fmat, K_TEST, K_TEST)
        rec_rot, rec_t, _idx, _m = recover_pose(ess, n1[~outlier], n2[~outlier], K_TEST, K_TEST)
        self.assertLess(_rotation_angle_deg(rec_rot, rot), 2.0)
        self.assertLess(_direction_angle_deg(rec_t, tvec), 5.0)

    def test_all_inliers_does_not_overflow(self) -> None:
        """回归测试：内点率 100% 时 ``1 − w⁸`` 下溢会让自适应迭代次数变成 inf。"""
        _x, uv1, uv2, rot, _t = _two_views(seed=8)
        fmat, mask = ransac_fundamental(uv1, uv2, threshold=1.0, seed=0, confidence=0.9999)
        self.assertTrue(mask.all())
        ess = essential_from_fundamental(fmat, K_TEST, K_TEST)
        rec_rot, _rt, _i, _m = recover_pose(ess, uv1, uv2, K_TEST, K_TEST)
        self.assertLess(_rotation_angle_deg(rec_rot, rot), 1e-3)


# --------------------------------------------------------------------------- #
class TestEssential(unittest.TestCase):
    """本质矩阵：流形投影、4 组分解、cheirality 选解。"""

    def test_singular_values_on_manifold(self) -> None:
        _x, uv1, uv2, _r, _t = _two_views(seed=9)
        ess = essential_from_fundamental(fundamental_8point(uv1, uv2), K_TEST, K_TEST)
        singular = np.linalg.svd(ess)[1]
        self.assertAlmostEqual(float(singular[0]), float(singular[1]), places=10)
        self.assertLess(abs(float(singular[2])), 1e-12)
        # ‖E‖_F = √2 ⇔ ‖t‖ = 1
        self.assertAlmostEqual(float(np.linalg.norm(ess)), np.sqrt(2.0), places=10)

    def test_decompose_contains_truth(self) -> None:
        _x, uv1, uv2, rot, tvec = _two_views(seed=10)
        ess = essential_from_fundamental(fundamental_8point(uv1, uv2), K_TEST, K_TEST)
        candidates = decompose_essential(ess)
        self.assertEqual(len(candidates), 4)
        tdir = tvec / np.linalg.norm(tvec)
        matched = [
            (r, t) for r, t in candidates
            if _rotation_angle_deg(r, rot) < 1e-4
            and abs(float(t.ravel() @ tdir) - 1.0) < 1e-6
        ]
        self.assertEqual(len(matched), 1, "4 组候选中应恰有一组等于真值")
        # 4 组候选必须两两不同
        rots = [r for r, _t in candidates]
        self.assertGreater(_rotation_angle_deg(rots[0], rots[2]), 170.0)

    def test_recover_pose_picks_true_solution(self) -> None:
        _x, uv1, uv2, rot, tvec = _two_views(seed=11)
        ess = essential_from_fundamental(fundamental_8point(uv1, uv2), K_TEST, K_TEST)
        rec_rot, rec_t, _idx, mask = recover_pose(ess, uv1, uv2, K_TEST, K_TEST)
        # 无噪声、且 F 已投影到秩 2 流形 → 4 组候选里必然能挑出精确真解
        self.assertLess(_rotation_angle_deg(rec_rot, rot), 1e-6)
        self.assertAlmostEqual(float(np.linalg.norm(rec_t)), 1.0, places=12)
        self.assertTrue(mask.all(), "真解下所有点的深度都应为正")
        self.assertLess(_direction_angle_deg(rec_t, tvec), 1e-6)


# --------------------------------------------------------------------------- #
class TestTriangulation(unittest.TestCase):
    """线性三角化与重投影。"""

    def test_exact_without_noise(self) -> None:
        x, uv1, uv2, rot, tvec = _two_views(seed=12)
        p1 = K_TEST @ np.hstack([np.eye(3), np.zeros((3, 1))])
        p2 = K_TEST @ np.hstack([rot, tvec.reshape(3, 1)])
        pts = triangulate_dlt(p1, p2, uv1, uv2)
        self.assertLess(float(np.abs(pts - x).max()), 1e-9)

    def test_reprojection_error_near_zero(self) -> None:
        x, uv1, uv2, rot, tvec = _two_views(seed=13)
        p2 = K_TEST @ np.hstack([rot, tvec.reshape(3, 1)])
        self.assertLess(float(reprojection_error(p2, x, uv2).max()), 1e-9)

    def test_behind_camera_gives_inf_error(self) -> None:
        rot, tvec = np.eye(3), np.array([-0.3, 0.0, 0.0])
        p2 = K_TEST @ np.hstack([rot, tvec.reshape(3, 1)])
        pts = np.array([[0.0, 0.0, -2.0]])     # 在相机背后
        self.assertTrue(np.isinf(reprojection_error(p2, pts, np.array([[100.0, 100.0]]))[0]))


# --------------------------------------------------------------------------- #
class TestPnP(unittest.TestCase):
    """线性 PnP、LM 精化与 RANSAC。"""

    def test_dlt_exact_without_noise(self) -> None:
        x, _uv1, uv2, rot, tvec = _two_views(seed=14)
        rec_rot, rec_t = pnp_dlt(x, uv2, K_TEST)
        # 1e-5° ≈ 1.7e-7 rad：DLT + SO(3) 投影的浮点极限（换 arccos 度量时
        # 这条会被 √ε 放大成 1.2e-6°，于是"是否通过"取决于末位舍入）
        self.assertLess(_rotation_angle_deg(rec_rot, rot), 1e-5)
        self.assertLess(float(np.abs(rec_t - tvec).max()), 1e-9)
        # 解必须是真旋转
        self.assertAlmostEqual(float(np.linalg.det(rec_rot)), 1.0, places=10)

    def test_minimal_six_points(self) -> None:
        x, _uv1, uv2, rot, tvec = _two_views(seed=15)
        rec_rot, rec_t = pnp_dlt(x[:6], uv2[:6], K_TEST)
        self.assertLess(_rotation_angle_deg(rec_rot, rot), 1e-4)
        self.assertLess(float(np.abs(rec_t - tvec).max()), 1e-4)

    def test_refine_improves_under_noise(self) -> None:
        x, _uv1, uv2, rot, tvec = _two_views(seed=16)
        rng = np.random.default_rng(17)
        noisy = uv2 + rng.normal(0.0, 1.0, uv2.shape)
        r_d, t_d = pnp_dlt(x, noisy, K_TEST)
        r_l, t_l, rms = pnp_refine(x, noisy, K_TEST, r_d, t_d)
        err_d = _rotation_angle_deg(r_d, rot)
        err_l = _rotation_angle_deg(r_l, rot)
        self.assertLess(err_l, err_d, "LM 精化应降低旋转误差")
        self.assertLess(err_l, 0.5)
        # 收敛后 RMS 应该和像素噪声同量级（1 px 噪声 → RMS ≈ 1 px）
        self.assertLess(rms, 2.0)
        self.assertLess(float(np.abs(t_l - tvec).max()), 0.05)

    def test_ransac_handles_outliers(self) -> None:
        x, _uv1, uv2, rot, tvec = _two_views(seed=18)
        rng = np.random.default_rng(19)
        noisy = uv2 + rng.normal(0.0, 0.4, uv2.shape)
        idx = rng.choice(x.shape[0], size=20, replace=False)
        noisy[idx, 0] = rng.uniform(0, IMAGE_SIZE[1], idx.size)
        noisy[idx, 1] = rng.uniform(0, IMAGE_SIZE[0], idx.size)
        outlier = np.zeros(x.shape[0], dtype=bool)
        outlier[idx] = True

        rec_rot, rec_t, mask, _rms = pnp_ransac(x, noisy, K_TEST, threshold=2.0, seed=21)
        self.assertLess(_rotation_angle_deg(rec_rot, rot), 0.5)
        self.assertLess(float(np.linalg.norm(rec_t - tvec)), 0.02)
        precision = float((mask & ~outlier).sum()) / max(float(mask.sum()), 1.0)
        self.assertGreater(precision, 0.95)

    def test_insufficient_points_raise(self) -> None:
        x, _uv1, uv2, _r, _t = _two_views(seed=22)
        with self.assertRaises(ValueError):
            pnp_dlt(x[:5], uv2[:5], K_TEST)
        with self.assertRaises(ValueError):
            pnp_dlt(x, uv2[:-1], K_TEST)


# --------------------------------------------------------------------------- #
class TestStereo(unittest.TestCase):
    """立体矫正与视差测距。"""

    def test_rows_align_and_disparity_law(self) -> None:
        for rvec in ([0.0, 0.0, 0.0], [0.02, -0.12, 0.01], [0.3, 0.2, -0.4]):
            x = _scene(60, seed=23)
            rot = rodrigues(np.array(rvec))
            tvec = np.array([-0.25, 0.01, 0.02])
            res = rectify_stereo(K_TEST, K_TEST, rot, tvec)

            uv1 = _project(x, np.eye(3), np.zeros(3))
            uv2 = _project(x, rot, tvec)
            h1 = np.hstack([uv1, np.ones((x.shape[0], 1))]) @ res["H1"].T
            h2 = np.hstack([uv2, np.ones((x.shape[0], 1))]) @ res["H2"].T
            a = h1[:, :2] / h1[:, 2:3]
            b = h2[:, :2] / h2[:, 2:3]

            self.assertLess(float(np.abs(a[:, 1] - b[:, 1]).max()), 1e-9, f"rvec={rvec}")
            depth = (x @ res["R1"].T)[:, 2]
            baseline = float(res["baseline"][0])
            expected = K_TEST[0, 0] * baseline / depth
            self.assertLess(float(np.abs((b[:, 0] - a[:, 0]) - expected).max()), 1e-9)

    def test_baseline_along_x_after_rectification(self) -> None:
        rot = rodrigues(np.array([0.1, 0.2, -0.3]))
        res = rectify_stereo(K_TEST, K_TEST, rot, np.array([-0.3, 0.05, 0.02]))
        self.assertAlmostEqual(float(res["t2"][0]), float(res["baseline"][0]), places=12)
        self.assertLess(abs(float(res["t2"][1])), 1e-12)
        self.assertLess(abs(float(res["t2"][2])), 1e-12)

    def test_disparity_to_depth_inverse(self) -> None:
        for z in (1.0, 3.0, 10.0):
            disp = K_TEST[0, 0] * 0.3 / z
            self.assertAlmostEqual(float(disparity_to_depth(disp, K_TEST[0, 0], 0.3)), z, places=9)
        self.assertTrue(np.isinf(float(disparity_to_depth(0.0, 800.0, 0.3))))
        # 误差传播：σ_Z ≈ Z²σ_d/(fB)
        z, sigma_d, f, b = 5.0, 0.5, K_TEST[0, 0], 0.3
        disp = f * b / z
        dz = abs(float(disparity_to_depth(disp + sigma_d, f, b)) - z)
        self.assertAlmostEqual(dz, z * z * sigma_d / (f * b), delta=0.02)

    def test_zero_baseline_raises(self) -> None:
        with self.assertRaises(ValueError):
            rectify_stereo(K_TEST, K_TEST, np.eye(3), np.zeros(3))


# --------------------------------------------------------------------------- #
class TestHandEye(unittest.TestCase):
    """手眼标定 AX = XB。"""

    @staticmethod
    def _problem(noise_deg: float = 0.0, noise_mm: float = 0.0, n: int = 8,
                 seed: int = 0) -> tuple[list, list, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        rot_x = rodrigues(np.array([0.15, -0.30, 0.22]))
        t_x = np.array([0.08, -0.05, 0.12])
        inv_x = invert_pose(rot_x, t_x)
        motions_a, motions_b = [], []
        for _ in range(n):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            pose = (rodrigues(axis * np.radians(rng.uniform(15.0, 40.0))), rng.normal(scale=0.15, size=3))
            b = compose_pose(inv_x, compose_pose(pose, (rot_x, t_x)))
            if noise_deg > 0 or noise_mm > 0:
                d_rot = rodrigues(rng.normal(scale=np.radians(noise_deg) / np.sqrt(3.0), size=3))
                b = (d_rot @ b[0], b[1] + rng.normal(scale=noise_mm / 1000.0, size=3))
            motions_a.append(pose)
            motions_b.append(b)
        return motions_a, motions_b, rot_x, t_x

    def test_closed_form_exact_without_noise(self) -> None:
        motions_a, motions_b, rot_x, t_x = self._problem()
        rec_rot, rec_t, residual = solve_ax_xb(motions_a, motions_b, refine=False)
        self.assertLess(_rotation_angle_deg(rec_rot, rot_x), 1e-6)
        self.assertLess(float(np.abs(rec_t - t_x).max()), 1e-9)
        self.assertLess(residual, 1e-9)
        # 解的旋转分量必须是真旋转（不是 -R 分支投影出来的东西）
        self.assertAlmostEqual(float(np.linalg.det(rec_rot)), 1.0, places=10)

    def test_equation_holds_for_every_motion(self) -> None:
        """AX = XB 必须逐条成立，而不是只在最小二乘意义上"差不多"。"""
        motions_a, motions_b, rot_x, t_x = self._problem()
        rec_rot, rec_t, _res = solve_ax_xb(motions_a, motions_b, refine=False)
        for (ra, ta), (rb, tb) in zip(motions_a, motions_b):
            np.testing.assert_allclose(ra @ rec_rot, rec_rot @ rb, atol=1e-9)
            np.testing.assert_allclose(ra @ rec_t + ta, rec_rot @ tb + rec_t, atol=1e-9)

    def test_noise_level_degrades_gracefully(self) -> None:
        motions_a, motions_b, rot_x, t_x = self._problem(noise_deg=0.1, noise_mm=0.5, n=10, seed=5)
        rec_rot, rec_t, _res = solve_ax_xb(motions_a, motions_b, refine=False)
        self.assertLess(_rotation_angle_deg(rec_rot, rot_x), 1.0)
        self.assertLess(float(np.linalg.norm(rec_t - t_x)), 0.01)

    def test_lm_refine_does_not_diverge(self) -> None:
        motions_a, motions_b, rot_x, t_x = self._problem(noise_deg=0.1, noise_mm=0.5, seed=6)
        cf_rot, cf_t, res_cf = solve_ax_xb(motions_a, motions_b, refine=False)
        lm_rot, lm_t, res_lm = solve_ax_xb(motions_a, motions_b, refine=True)
        # 精化后残差不能变大（LM 只接受降低代价的步）
        self.assertLessEqual(res_lm, res_cf * 1.01)
        self.assertLess(_rotation_angle_deg(lm_rot, rot_x), 1.0)
        self.assertLess(float(np.linalg.norm(lm_t - t_x)), 0.02)

    def test_degenerate_single_axis_zeroes_unobservable_translation(self) -> None:
        """所有运动绕同一轴时，(R_A − I) 秩亏，该轴上的平移必须按最小范数解置零。"""
        rng = np.random.default_rng(7)
        rot_x = rodrigues(np.array([0.15, -0.30, 0.22]))
        t_x = np.array([0.08, -0.05, 0.12])
        inv_x = invert_pose(rot_x, t_x)
        motions_a = []
        for _ in range(6):
            angle = np.radians(rng.uniform(15.0, 40.0))
            motions_a.append((rodrigues(np.array([0.0, 0.0, angle])), np.array([0.0, 0.0, 0.05])))
        motions_b = [compose_pose(inv_x, compose_pose(p, (rot_x, t_x))) for p in motions_a]
        rec_rot, rec_t, _res = solve_ax_xb(motions_a, motions_b, refine=False)
        # 沿 z 的分量不可观 → 最小范数解为 0（而不是被放大成 1e4 米）
        self.assertLess(abs(float(rec_t[2])), 1e-6)
        self.assertTrue(np.all(np.isfinite(rec_t)))

    def test_insufficient_motions_raise(self) -> None:
        motions_a, motions_b, _r, _t = self._problem()
        with self.assertRaises(ValueError):
            solve_ax_xb(motions_a[:1], motions_b[:1])
        with self.assertRaises(ValueError):
            solve_ax_xb(motions_a, motions_b[:-1])


if __name__ == "__main__":
    unittest.main()
