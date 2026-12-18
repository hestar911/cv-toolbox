"""角点检测与相机标定的单元测试。

这两块代码的错误方式特别隐蔽：角点多偏半个像素不报警，内参错了 2% 也能算出
好看的 RMS，去畸变的半像素偏移会让图整体"看着还行"。所以这里的断言都锚在
**可以独立计算的量**上：

* 亚像素精化 → 与渲染时给定的真实角点坐标比；
* 单应/内参 → 与构造它的解析解比；
* 去畸变 → 与同一视角、``dist=0`` 渲染出的理想图逐像素比（PSNR）；
* 标定 → 与已知的 ``K``、``k1/k2``（以及 ``p1/p2/k3``）比。

全部纯 NumPy，不依赖磁盘数据。
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision import psnr
from algobox.vision.corners import (
    corner_peaks,
    filter_x_corners,
    harris_response,
    refine_subpixel,
    shi_tomasi_response,
)
from projects.camera_calib import (
    checkerboard_object_points,
    distort_points,
    extrinsics_from_homography,
    homography_dlt,
    label_checkerboard,
    make_dataset,
    project_points,
    render_checkerboard,
    rodrigues,
    rot_to_rvec,
    sample_poses,
    undistort_image,
    undistort_points,
    zhang_intrinsics,
)
from projects.camera_calib import calibrate

K_TEST = np.array([[320.0, 0.0, 159.0], [0.0, 305.0, 119.0], [0.0, 0.0, 1.0]])
SMALL = (240, 320)


def _checker_corner(
    size: int = 64, cx: float = 31.3, cy: float = 24.7, dark: float = 0.1, bright: float = 0.9
) -> np.ndarray:
    """渲染一个中心在 ``(cx, cy)`` 的 X 角点（四象限交替明暗，8×8 超采样）。"""
    sub = 8
    offs = (np.arange(sub) + 0.5) / sub - 0.5
    ys, xs = np.mgrid[0:size, 0:size]
    acc = np.zeros((size, size), dtype=np.float64)
    for dy in offs:
        for dx in offs:
            right = (xs + dx) > cx
            down = (ys + dy) > cy
            acc += np.where(right ^ down, bright, dark)  # 对角同色、相邻异色
    return acc / (sub * sub)


def _tee_corner(
    size: int = 64, cx: float = 31.3, cy: float = 24.7, dark: float = 0.1, bright: float = 0.9
) -> np.ndarray:
    """渲染一个 T 型交点：三个象限同色、一个异色（棋盘格外边界上的情形）。"""
    sub = 8
    offs = (np.arange(sub) + 0.5) / sub - 0.5
    ys, xs = np.mgrid[0:size, 0:size]
    acc = np.zeros((size, size), dtype=np.float64)
    for dy in offs:
        for dx in offs:
            # 只有右上象限是亮的，其余三块都暗
            acc += np.where(((xs + dx) > cx) & ((ys + dy) < cy), bright, dark)
    return acc / (sub * sub)


class TestCornerResponse(unittest.TestCase):
    """Harris / Shi-Tomasi 响应与峰值提取。"""

    def test_flat_image_has_no_peaks(self) -> None:
        """平坦图响应为 0，不应产生任何角点。"""
        flat = np.full((40, 40), 128.0)
        for resp in (harris_response(flat, 5), shi_tomasi_response(flat, 5)):
            self.assertLess(float(np.abs(resp).max()), 1e-9)
            self.assertEqual(corner_peaks(resp).shape[0], 0)

    def test_corner_found_near_true_position(self) -> None:
        """单角点图：像素级峰值可能偏 2~3 px，亚像素精化后必须 ≤0.05 px。"""
        cx, cy = 31.3, 24.7
        img = _checker_corner(cx=cx, cy=cy)
        for resp in (harris_response(img, 5), shi_tomasi_response(img, 5)):
            peaks = corner_peaks(resp, threshold_rel=0.1, min_distance=5, max_corners=1)
            self.assertEqual(peaks.shape[0], 1)
            coarse = float(np.hypot(peaks[0, 0] - cx, peaks[0, 1] - cy))
            self.assertLess(coarse, 3.0)  # 孤立角点的离散响应峰本身就可能偏 2~3 px

            refined = refine_subpixel(img, peaks, window_radius=3)
            err = float(np.hypot(refined[0, 0] - cx, refined[0, 1] - cy))
            self.assertLess(err, 0.05, f"亚像素误差 {err:.3f} px")
            # 精化的意义就在这个量级差：像素级 → 亚像素
            self.assertGreater(coarse / max(err, 1e-9), 10.0)

    def test_peaks_sorted_and_limited(self) -> None:
        """峰值按响应降序返回，``max_corners`` 生效，``min_distance`` 抑制邻近点。"""
        img = np.zeros((80, 80))
        for y, x in [(15, 15), (15, 60), (60, 15), (60, 60)]:
            img[y - 5 : y + 5, x - 5 : x + 5] = 1.0  # 四个方块 ⇒ 四个角点簇
        resp = shi_tomasi_response(img, 5)
        peaks = corner_peaks(resp, threshold_rel=0.05, min_distance=8)
        self.assertGreaterEqual(peaks.shape[0], 4)
        limited = corner_peaks(resp, threshold_rel=0.05, min_distance=8, max_corners=3)
        self.assertEqual(limited.shape[0], 3)
        # 任意两点间距不小于抑制半径
        if peaks.shape[0] > 1:
            d = np.linalg.norm(peaks[:, None, :] - peaks[None, :, :], axis=2)
            np.fill_diagonal(d, np.inf)
            self.assertGreaterEqual(float(d.min()), 8.0)

    def test_flat_region_of_refinement_is_stable(self) -> None:
        """梯度退化处（平坦区）精化不得发散，保持原坐标。"""
        flat = np.full((32, 32), 0.5)
        pts = np.array([[10.0, 12.0], [20.0, 21.0]])
        out = refine_subpixel(flat, pts)
        self.assertTrue(np.allclose(out, pts))


class TestXCornerFilter(unittest.TestCase):
    """四象限极性校验：X 角点通过、T 型交点被拒。"""

    def test_x_corner_accepted(self) -> None:
        img = _checker_corner(cx=32.0, cy=32.0)
        keep = filter_x_corners(img, np.array([[32.0, 32.0]]), radius=5)
        self.assertTrue(bool(keep[0]))

    def test_tee_junction_rejected(self) -> None:
        img = _tee_corner(cx=32.0, cy=32.0)
        keep = filter_x_corners(img, np.array([[32.0, 32.0]]), radius=5)
        self.assertFalse(bool(keep[0]), "T 型交点必须被拒绝，否则网格标号会失败")

    def test_flat_background_rejected(self) -> None:
        img = np.full((40, 40), 0.5)
        keep = filter_x_corners(img, np.array([[20.0, 20.0]]), radius=4)
        self.assertFalse(bool(keep[0]))

    def test_empty_input(self) -> None:
        img = np.zeros((10, 10))
        self.assertEqual(filter_x_corners(img, np.zeros((0, 2))).shape[0], 0)


class TestHomography(unittest.TestCase):
    """归一化 DLT 单应矩阵。"""

    def test_recovers_known_homography(self) -> None:
        h_true = np.array([[1.2, 0.1, 20.0], [0.05, 0.9, 15.0], [5e-4, 3e-4, 1.0]])
        src = np.array([[0, 0], [100, 0], [100, 80], [0, 80], [37, 21], [88, 64]], dtype=np.float64)
        homo = np.hstack([src, np.ones((src.shape[0], 1))])
        proj = (h_true @ homo.T).T
        dst = proj[:, :2] / proj[:, 2:3]

        h_est = homography_dlt(src, dst)
        # 单应只在相差一个尺度的意义下唯一，比较前先归一化到 (2,2)=1
        h_est = h_est / h_est[2, 2]
        self.assertTrue(np.allclose(h_est, h_true / h_true[2, 2], atol=1e-10))

        proj2 = (h_est @ homo.T).T
        proj2 = proj2[:, :2] / proj2[:, 2:3]
        self.assertLess(float(np.abs(proj2 - dst).max()), 1e-8)

    def test_rejects_degenerate_points(self) -> None:
        """共线点无法确定单应，必须报错而不是返回垃圾。"""
        src = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.float64)
        dst = np.array([[0, 0], [1, 1], [2, 2], [3, 3]], dtype=np.float64)
        with self.assertRaises(ValueError):
            homography_dlt(src, dst)

    def test_requires_four_points(self) -> None:
        with self.assertRaises(ValueError):
            homography_dlt(np.zeros((3, 2)), np.zeros((3, 2)))


class TestZhangIntrinsics(unittest.TestCase):
    """线性解内参 + 外参分解。"""

    def test_recovers_intrinsics_from_noiseless_views(self) -> None:
        obj, _images, truth, _poses = make_dataset(
            4, rows=5, cols=8, square=0.025, k=K_TEST, dist=np.zeros(2),
            image_size=SMALL, seed=3, supersample=1,
        )
        homs = [homography_dlt(obj[:, :2], p) for p in truth]
        k_est = zhang_intrinsics(homs)
        self.assertAlmostEqual(k_est[0, 0] / K_TEST[0, 0], 1.0, delta=0.01)
        self.assertAlmostEqual(k_est[1, 1] / K_TEST[1, 1], 1.0, delta=0.01)
        self.assertLess(abs(k_est[0, 2] - K_TEST[0, 2]), 1.0)
        self.assertLess(abs(k_est[1, 2] - K_TEST[1, 2]), 1.0)

    def test_needs_two_views(self) -> None:
        with self.assertRaises(ValueError):
            zhang_intrinsics([np.eye(3)])

    def test_extrinsics_are_proper_rotation(self) -> None:
        obj, _images, truth, poses = make_dataset(
            2, rows=5, cols=8, square=0.025, k=K_TEST, dist=np.zeros(2),
            image_size=SMALL, seed=4, supersample=1,
        )
        h = homography_dlt(obj[:, :2], truth[0])
        rot, t = extrinsics_from_homography(h, K_TEST)
        self.assertLess(float(np.abs(rot @ rot.T - np.eye(3)).max()), 1e-9)
        self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=9)
        self.assertGreater(float(t[2]), 0.0, "靶标必须在相机前方")

    def test_rodrigues_round_trip(self) -> None:
        for rvec in [
            np.zeros(3),
            np.array([0.2, -0.5, 1.1]),
            np.array([np.pi, 0.0, 0.0]),          # 180° 附近：sin(θ)→0 的退化点
            np.array([0.0, 0.0, np.pi - 1e-7]),
        ]:
            rot = rodrigues(rvec)
            self.assertLess(float(np.abs(rodrigues(rot_to_rvec(rot)) - rot).max()), 1e-6)

    def test_project_points_matches_hand_calculation(self) -> None:
        """原点在光轴上 ⇒ 投影到主点（像素级解析解）。"""
        pt = np.array([[0.0, 0.0, 2.0]])
        uv = project_points(pt, np.zeros(3), np.zeros(3), K_TEST)
        self.assertTrue(np.allclose(uv[0], [K_TEST[0, 2], K_TEST[1, 2]], atol=1e-9))

        # 平移后偏轴：u = fx·x/z + cx
        pt2 = np.array([[0.5, -0.25, 2.0]])
        uv2 = project_points(pt2, np.zeros(3), np.zeros(3), K_TEST)
        self.assertAlmostEqual(float(uv2[0, 0]), K_TEST[0, 0] * 0.25 + K_TEST[0, 2], places=9)
        self.assertAlmostEqual(float(uv2[0, 1]), K_TEST[1, 1] * -0.125 + K_TEST[1, 2], places=9)


class TestDistortion(unittest.TestCase):
    """畸变正/反向映射。"""

    def test_round_trip_is_exact(self) -> None:
        dist = np.array([-0.28, 0.09])
        pts = np.array([[10.0, 10.0], [160.0, 120.0], [310.0, 230.0], [5.0, 235.0]])
        back = distort_points(undistort_points(pts, K_TEST, dist), K_TEST, dist)
        self.assertLess(float(np.abs(back - pts).max()), 1e-9)

    def test_zero_distortion_is_identity(self) -> None:
        pts = np.array([[3.0, 4.0], [100.0, 150.0]])
        self.assertTrue(np.allclose(undistort_points(pts, K_TEST, np.zeros(2)), pts))

    def test_undistort_image_identity_without_distortion(self) -> None:
        rng = np.random.default_rng(0)
        img = rng.random((48, 64))
        out = undistort_image(img, K_TEST, np.zeros(2))
        self.assertEqual(out.shape, img.shape)
        self.assertLess(float(np.abs(out[2:-2, 2:-2] - img[2:-2, 2:-2]).max()), 1e-12)


class TestCalibration(unittest.TestCase):
    """端到端标定流程。"""

    def test_exact_corners_give_exact_calibration(self) -> None:
        """用渲染时的精确角点（无检测误差、无畸变）⇒ 标定应几乎完全正确。"""
        obj, _images, truth, _poses = make_dataset(
            4, rows=5, cols=8, square=0.025, k=K_TEST, dist=np.zeros(2),
            image_size=SMALL, seed=5, supersample=1,
        )
        res = calibrate([obj] * 4, truth, SMALL)
        self.assertLess(res.rms, 1e-6)
        self.assertAlmostEqual(res.fx / K_TEST[0, 0], 1.0, delta=1e-4)
        self.assertAlmostEqual(res.fy / K_TEST[1, 1], 1.0, delta=1e-4)

    def test_full_pipeline_recovers_intrinsics(self) -> None:
        """检测 → 标号 → 标定 全链路，内参误差应在 1% 以内。"""
        obj, images, truth, _poses = make_dataset(
            5, rows=5, cols=8, square=0.025, k=K_TEST, dist=np.array([-0.2, 0.05]),
            image_size=SMALL, seed=6, supersample=2,
        )
        detected = []
        for img in images:
            raw = corner_peaks(shi_tomasi_response(img, 5), threshold_rel=0.03, min_distance=4)
            pts = raw[filter_x_corners(img, raw, radius=4)][: obj.shape[0]]
            ordered, _ = label_checkerboard(refine_subpixel(img, pts, window_radius=4), 5, 8)
            detected.append(ordered)

        res = calibrate([obj] * len(detected), detected, SMALL)
        self.assertLess(res.rms, 0.5)
        self.assertAlmostEqual(res.fx / K_TEST[0, 0], 1.0, delta=0.01)
        self.assertAlmostEqual(res.fy / K_TEST[1, 1], 1.0, delta=0.01)
        self.assertLess(abs(res.dist[0] + 0.2), 0.1)

        # 角点真值与检测值的偏差也顺带钉一下（这才是精度的源头）
        err = np.concatenate([np.linalg.norm(d - t, axis=1) for d, t in zip(detected, truth)])
        self.assertLess(float(err.mean()), 0.35)

    def test_distortion_improves_residual(self) -> None:
        """解出 k1/k2 后重投影 RMS 必须明显低于"假设无畸变"。"""
        obj, _images, truth, _poses = make_dataset(
            4, rows=5, cols=8, square=0.025, k=K_TEST, dist=np.array([-0.25, 0.08]),
            image_size=SMALL, seed=7, supersample=1,
        )
        no_dist = calibrate([obj] * 4, truth, SMALL, estimate_distortion=False)
        with_dist = calibrate([obj] * 4, truth, SMALL, estimate_distortion=True)
        self.assertLess(with_dist.rms, no_dist.rms * 0.2)
        self.assertLess(abs(with_dist.dist[0] + 0.25), 0.05)

    def test_undistort_image_matches_ideal_render(self) -> None:
        """去畸变结果 vs 同视角 dist=0 的渲染图：PSNR 应 > 30 dB。"""
        obj, images, _truth, poses = make_dataset(
            1, rows=5, cols=8, square=0.025, k=K_TEST, dist=np.array([-0.25, 0.08]),
            image_size=SMALL, seed=8, supersample=2,
        )
        rvec, tvec = poses[0]
        ideal = render_checkerboard(
            5, 8, 0.025, rvec, tvec, K_TEST, np.zeros(2), image_size=SMALL, supersample=2
        )
        corrected = undistort_image(images[0], K_TEST, np.array([-0.25, 0.08]))
        inner = (slice(6, SMALL[0] - 6), slice(6, SMALL[1] - 6))
        self.assertGreater(psnr(ideal[inner] * 255, corrected[inner] * 255), 30.0)
        # 反过来：不矫正的话必须明显更差（否则这条断言就没有说服力）
        self.assertLess(psnr(ideal[inner] * 255, images[0][inner] * 255), 26.0)

    def test_inconsistent_input_raises(self) -> None:
        obj = checkerboard_object_points(5, 8, 0.025)
        with self.assertRaises(ValueError):
            calibrate([obj, obj], [obj[:, :2]], SMALL)      # 视角数不一致
        with self.assertRaises(ValueError):
            calibrate([obj], [obj[:3, :2]], SMALL)          # 点数不足


class TestFullDistortionModel(unittest.TestCase):
    """5 参数 Brown–Conrady 畸变（k1, k2, p1, p2, k3）与牛顿法去畸变。"""

    DIST5 = np.array([-0.30, 0.10, 0.0015, -0.0012, -0.02])

    def test_tangential_and_k3_match_hand_formula(self) -> None:
        """切向项与 k3 项必须能对上一组手算的归一化坐标。"""
        x, y = 0.5, 0.2
        pix = np.array([[K_TEST[0, 0] * x + K_TEST[0, 2], K_TEST[1, 1] * y + K_TEST[1, 2]]])
        p1, p2, k3 = 0.002, -0.001, -0.03
        r2 = x * x + y * y
        xd = x + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        out = distort_points(pix, K_TEST, np.array([0.0, 0.0, p1, p2, 0.0]))
        self.assertAlmostEqual(float(out[0, 0]), K_TEST[0, 0] * xd + K_TEST[0, 2], places=10)
        self.assertAlmostEqual(float(out[0, 1]), K_TEST[1, 1] * yd + K_TEST[1, 2], places=10)

        # k3 只乘 r⁶：y = 0 时 x_d = x · (1 + k3 r⁶)，r² = x²
        pix_axis = np.array([[K_TEST[0, 0] * 0.5 + K_TEST[0, 2], K_TEST[1, 2]]])
        got = distort_points(pix_axis, K_TEST, np.array([0.0, 0.0, 0.0, 0.0, k3]))
        expect_x = K_TEST[0, 0] * 0.5 * (1.0 + k3 * (0.5**6)) + K_TEST[0, 2]
        self.assertAlmostEqual(float(got[0, 0]), expect_x, places=10)
        self.assertAlmostEqual(float(got[0, 1]), K_TEST[1, 2], places=10)

        # project_points 与 distort_points 必须用同一模型：把理想像素还原成 z=1 的三维点
        pt3 = np.array([[x, y, 1.0]])
        uv_proj = project_points(pt3, np.zeros(3), np.zeros(3), K_TEST, np.array([0.0, 0.0, p1, p2, 0.0]))
        self.assertLess(float(np.abs(uv_proj - out).max()), 1e-9)

    def test_five_param_round_trip_is_exact(self) -> None:
        """正→反与反→正都必须回到机器精度（牛顿法 Jacobian 写错会这里露馅）。"""
        grid_u, grid_v = np.meshgrid(np.linspace(0, 319, 17), np.linspace(0, 239, 13))
        grid = np.stack([grid_u.ravel(), grid_v.ravel()], axis=1)
        back = distort_points(undistort_points(grid, K_TEST, self.DIST5), K_TEST, self.DIST5)
        self.assertLess(float(np.abs(back - grid).max()), 1e-9)

        ideal = grid  # 同一批坐标当作理想点：distort 后再反解
        round_trip = undistort_points(distort_points(ideal, K_TEST, self.DIST5), K_TEST, self.DIST5)
        self.assertLess(float(np.abs(round_trip - ideal).max()), 1e-9)

    def test_two_param_dist_is_backward_compatible(self) -> None:
        pts = np.array([[10.0, 10.0], [160.0, 120.0], [310.0, 230.0]])
        d2 = np.array([-0.25, 0.08])
        d5 = np.array([-0.25, 0.08, 0.0, 0.0, 0.0])
        self.assertTrue(np.allclose(distort_points(pts, K_TEST, d2), distort_points(pts, K_TEST, d5), atol=1e-12))
        self.assertTrue(np.allclose(undistort_points(pts, K_TEST, d2), undistort_points(pts, K_TEST, d5), atol=1e-12))
        with self.assertRaises(ValueError):
            distort_points(pts, K_TEST, np.zeros(6))

    def test_undistort_image_with_tangential_and_k3(self) -> None:
        """带切向+k3 的渲染图，牛顿法去畸变后必须明显胜过未矫正。"""
        poses = sample_poses(8, 5, 8, 0.025, K_TEST, SMALL, seed=7, dist=self.DIST5)
        rvec, tvec = poses[0]
        ideal = render_checkerboard(
            5, 8, 0.025, rvec, tvec, K_TEST, np.zeros(5), image_size=SMALL, supersample=2
        )
        distorted = render_checkerboard(
            5, 8, 0.025, rvec, tvec, K_TEST, self.DIST5, image_size=SMALL, supersample=2
        )
        corrected = undistort_image(distorted, K_TEST, self.DIST5)
        inner = (slice(12, SMALL[0] - 12), slice(12, SMALL[1] - 12))
        ref = ideal[inner] * 255.0
        self.assertLess(psnr(ref, distorted[inner] * 255.0), 20.0)
        self.assertGreater(psnr(ref, corrected[inner] * 255.0), 27.0)

    def _wide_corners(self) -> tuple[np.ndarray, list[np.ndarray]]:
        obj = checkerboard_object_points(5, 8, 0.025)
        poses = sample_poses(8, 5, 8, 0.025, K_TEST, SMALL, seed=7, dist=self.DIST5)
        truth = [project_points(obj, r, t, K_TEST, self.DIST5) for r, t in poses]
        return obj, truth

    def test_calibrate_modes_recover_parameters(self) -> None:
        """四种 dist_mode 各自能解出什么、留下多少残差。"""
        obj, truth = self._wide_corners()
        args = ([obj] * len(truth), truth, SMALL)

        none = calibrate(*args, dist_mode="none")
        self.assertTrue(np.all(none.dist == 0.0))
        self.assertEqual(none.dist.shape, (5,))
        self.assertGreater(none.rms, 0.2)

        radial = calibrate(*args, dist_mode="radial2")
        self.assertLess(radial.rms, 0.05)
        self.assertGreater(radial.rms, 1e-4)  # 切向与 k3 没建模，残差降不到 0
        self.assertTrue(np.all(radial.dist[2:] == 0.0))
        self.assertAlmostEqual(radial.k1, self.DIST5[0], delta=0.02)

        tang = calibrate(*args, dist_mode="tangential")
        self.assertLess(tang.rms, 1e-3)
        self.assertEqual(tang.k3, 0.0)
        self.assertAlmostEqual(tang.k1, self.DIST5[0], delta=0.01)
        self.assertAlmostEqual(tang.k2, self.DIST5[1], delta=0.01)
        self.assertAlmostEqual(tang.p1, self.DIST5[2], delta=1e-4)
        self.assertAlmostEqual(tang.p2, self.DIST5[3], delta=1e-4)

        full = calibrate(*args, dist_mode="full")
        self.assertLess(full.rms, 1e-6)
        for idx in range(5):
            self.assertAlmostEqual(float(full.dist[idx]), float(self.DIST5[idx]), delta=1e-3)
        self.assertAlmostEqual(full.fx, K_TEST[0, 0], delta=0.05)
        self.assertAlmostEqual(full.fy, K_TEST[1, 1], delta=0.05)
        # 属性与 dist 一致
        self.assertEqual((full.k1, full.k2, full.p1, full.p2, full.k3), tuple(full.dist.tolist()))

        # 旧参数 estimate_distortion=False 优先级高于 dist_mode
        off = calibrate(*args, estimate_distortion=False, dist_mode="full")
        self.assertTrue(np.all(off.dist == 0.0))

    def test_invalid_dist_mode_raises(self) -> None:
        obj, truth = self._wide_corners()
        with self.assertRaises(ValueError):
            calibrate([obj] * len(truth), truth, SMALL, dist_mode="bogus")


class TestGridLabeling(unittest.TestCase):
    """棋盘格网格标号。"""

    def test_orders_points_row_major(self) -> None:
        """把完美网格做仿射变换 + 打乱顺序，标号必须还原出行优先顺序。"""
        rows, cols = 4, 6
        obj = checkerboard_object_points(rows, cols, 1.0)[:, :2]
        # 网格坐标 → "图像"坐标（含旋转、缩放、平移）
        ang = np.radians(13.0)
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        image_pts = obj @ (rot * 37.0).T + np.array([210.0, 95.0])

        rng = np.random.default_rng(0)
        shuffled = image_pts[rng.permutation(rows * cols)]
        ordered, order = label_checkerboard(shuffled, rows, cols)
        self.assertEqual(ordered.shape, (rows * cols, 2))
        self.assertTrue(np.allclose(ordered, image_pts, atol=1e-9))
        self.assertEqual(sorted(order.tolist()), list(range(rows * cols)))

    def test_wrong_count_raises(self) -> None:
        pts = np.zeros((7, 2))
        with self.assertRaises(ValueError):
            label_checkerboard(pts, 3, 3)

    def test_non_grid_layout_raises(self) -> None:
        """点集不构成完整网格（漏检/误检）时必须报错。"""
        rng = np.random.default_rng(1)
        pts = rng.uniform(0, 100, (9, 2))
        with self.assertRaises(ValueError):
            label_checkerboard(pts, 3, 3)


if __name__ == "__main__":
    unittest.main()
