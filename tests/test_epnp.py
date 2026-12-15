"""EPnP（``algobox.vision.minimal_solvers.epnp``）的单元测试。

判据同样锚在真值/解析性质上：

* 无噪声时 4 点最小配置也必须到**机器精度**（1e-6 度量级）。只到 1e-2
  说明 β 精化过早停止（本仓库试过把 Gauss–Newton 截到 8 轮，旋转误差
  立刻从 1e-13 掉到 1e-2 度）或近似初值不对。
* 噪声下**全点解必须显著优于只用 4 点**——这是 EPnP 相对 P3P 的全部价值
  （O(n) 平均噪声），如果实现里错误地只用了最小样本，这条会直接失败。
* 世界坐标整体缩放 100 倍，旋转误差与平移应按比例不变（相对残差归一化
  的正确性）。

运行：``python -m unittest tests.test_epnp -v``
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision.geometry import (
    pnp_ransac,
    pnp_refine,
    project_to_so3,
    reprojection_error,
    rodrigues,
)
from algobox.vision.minimal_solvers import epnp

K_TEST = np.array([[800.0, 0.0, 319.5], [0.0, 800.0, 239.5], [0.0, 0.0, 1.0]])
R_GT = project_to_so3(rodrigues(np.array([0.12, -0.08, 0.15])))
T_GT = np.array([0.10, 0.05, 0.40])


def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """旋转夹角（度），用 atan2 规避 0 附近 arccos 的 √ε 放大。"""
    rel = np.asarray(rot_a, dtype=np.float64).T @ np.asarray(rot_b, dtype=np.float64)
    cos_t = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    skew_norm = float(np.linalg.norm(
        [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]
    ))
    return float(np.degrees(np.arctan2(0.5 * skew_norm, cos_t)))


def _cloud(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.column_stack(
        [rng.uniform(-1.5, 1.5, n), rng.uniform(-1.0, 1.0, n), rng.uniform(3.0, 7.0, n)]
    )


def _project(points: np.ndarray, rot: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    xc = points @ rot.T + tvec
    uv = (K_TEST @ xc.T).T
    return uv[:, :2] / uv[:, 2:3]


def _reproj_rms(points: np.ndarray, uv: np.ndarray, rot: np.ndarray, tvec: np.ndarray) -> float:
    xc = points @ rot.T + tvec
    pred = xc[:, :2] / xc[:, 2:3] * K_TEST[0, 0] + K_TEST[:2, 2]
    return float(np.sqrt(np.mean(np.sum((pred - uv) ** 2, axis=1))))


class TestEpnpNoiseless(unittest.TestCase):
    """无噪声：4 点最小配置与多点的解都必须精确。"""

    def test_four_points_machine_precision(self) -> None:
        pts = _cloud(4, seed=0)
        uv = _project(pts, R_GT, T_GT)
        sols = epnp(pts, uv, K_TEST)
        self.assertGreaterEqual(len(sols), 1)
        rot, tvec = sols[0]
        self.assertLess(_rotation_angle_deg(R_GT, rot), 1e-6)
        np.testing.assert_allclose(tvec, T_GT, atol=1e-6)
        self.assertLess(_reproj_rms(pts, uv, rot, tvec), 1e-7)

    def test_many_points_single_solution(self) -> None:
        """n≥6 时零空间被压到 1 维，应只剩一个解，且到机器精度。"""
        pts = _cloud(50, seed=1)
        uv = _project(pts, R_GT, T_GT)
        sols = epnp(pts, uv, K_TEST)
        self.assertEqual(len(sols), 1)
        rot, tvec = sols[0]
        self.assertLess(_rotation_angle_deg(R_GT, rot), 1e-6)
        np.testing.assert_allclose(tvec, T_GT, atol=1e-6)

    def test_five_points_machine_precision(self) -> None:
        # 5 点：零空间 2 维，是线性化近似最容易翻车的边界
        pts = _cloud(5, seed=2)
        uv = _project(pts, R_GT, T_GT)
        sols = epnp(pts, uv, K_TEST)
        self.assertGreaterEqual(len(sols), 1)
        self.assertLess(_rotation_angle_deg(R_GT, sols[0][0]), 1e-6)

    def test_normalized_input_without_k(self) -> None:
        """k=None 时点按归一化相机坐标处理（与 normalize_observations 约定一致）。"""
        pts = _cloud(20, seed=3)
        uv = _project(pts, R_GT, T_GT)
        xn = np.column_stack(
            [
                (uv[:, 0] - K_TEST[0, 2]) / K_TEST[0, 0],
                (uv[:, 1] - K_TEST[1, 2]) / K_TEST[1, 1],
            ]
        )
        sols = epnp(pts, xn)
        self.assertLess(_rotation_angle_deg(R_GT, sols[0][0]), 1e-6)
        np.testing.assert_allclose(sols[0][1], T_GT, atol=1e-6)

    def test_planar_points(self) -> None:
        """共面点云：第三个特征值为 0，必须靠托底尺度保住四面体非退化。"""
        rng = np.random.default_rng(4)
        pts = np.column_stack(
            [rng.uniform(-1.5, 1.5, 40), rng.uniform(-1.0, 1.0, 40), np.zeros(40)]
        )
        uv = _project(pts, R_GT, T_GT)
        sols = epnp(pts, uv, K_TEST)
        self.assertGreaterEqual(len(sols), 1)
        self.assertLess(_rotation_angle_deg(R_GT, sols[0][0]), 1e-6)
        np.testing.assert_allclose(sols[0][1], T_GT, atol=1e-6)

    def test_returned_poses_are_proper_rotations(self) -> None:
        pts = _cloud(4, seed=0)
        sols = epnp(pts, _project(pts, R_GT, T_GT), K_TEST)
        for rot, _t in sols:
            np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-10)
            self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=10)

    def test_candidates_sorted_by_reprojection_rms(self) -> None:
        """4 点有多解，返回顺序必须按全体点重投影 RMS 升序。"""
        pts = _cloud(4, seed=0)
        uv = _project(pts, R_GT, T_GT) + np.random.default_rng(1).normal(0, 1.0, (4, 2))
        sols = epnp(pts, uv, K_TEST)
        self.assertGreaterEqual(len(sols), 2)
        rms_list = [_reproj_rms(pts, uv, r, t) for r, t in sols]
        self.assertEqual(rms_list, sorted(rms_list))

    def test_scale_invariance(self) -> None:
        """场景整体放大 100 倍：相对形式下距离残差不变量，旋转应不变、t 同倍放大。"""
        pts = _cloud(30, seed=5)
        uv = _project(pts, R_GT, T_GT) + np.random.default_rng(5).normal(0, 0.5, (30, 2))
        rot1, t1 = epnp(pts, uv, K_TEST)[0]
        rot2, t2 = epnp(pts * 100.0, uv, K_TEST)[0]
        self.assertLess(_rotation_angle_deg(rot1, rot2), 1e-6)
        np.testing.assert_allclose(t2, t1 * 100.0, rtol=1e-6)


class TestEpnpNoisy(unittest.TestCase):
    def test_all_points_beat_minimal_sample(self) -> None:
        """EPnP 的价值：同样 1 px 噪声，100 点解应比只用 4 点准一个量级。"""
        errs_all = []
        errs_four = []
        for seed in range(100, 108):
            pts = _cloud(100, seed)
            rng = np.random.default_rng(seed + 1000)
            uv = _project(pts, R_GT, T_GT) + rng.normal(0, 1.0, (100, 2))
            errs_all.append(_rotation_angle_deg(R_GT, epnp(pts, uv, K_TEST)[0][0]))
            errs_four.append(_rotation_angle_deg(R_GT, epnp(pts[:4], uv[:4], K_TEST)[0][0]))
        mean_all = float(np.mean(errs_all))
        mean_four = float(np.mean(errs_four))
        self.assertLess(mean_all, 0.25)                 # 实测约 0.07°
        self.assertLess(mean_all, 0.35 * mean_four)     # 实测约 0.11×

    def test_refine_improves_or_keeps_reprojection(self) -> None:
        """LM 精化以重投影误差为目标，从 EPnP 解出发不应变差。"""
        pts = _cloud(60, seed=9)
        uv = _project(pts, R_GT, T_GT) + np.random.default_rng(3).normal(0, 1.0, (60, 2))
        rot, tvec = epnp(pts, uv, K_TEST)[0]
        before = _reproj_rms(pts, uv, rot, tvec)
        rot2, t2, after = pnp_refine(pts, uv, K_TEST, rot, tvec)
        self.assertLessEqual(after, before + 1e-6)
        self.assertLess(_reproj_rms(pts, uv, rot2, t2), 1.9)

    def test_planar_noisy(self) -> None:
        rng = np.random.default_rng(6)
        pts = np.column_stack(
            [rng.uniform(-1.5, 1.5, 60), rng.uniform(-1.0, 1.0, 60), np.zeros(60)]
        )
        uv = _project(pts, R_GT, T_GT) + rng.normal(0, 1.0, (60, 2))
        sols = epnp(pts, uv, K_TEST)
        self.assertGreaterEqual(len(sols), 1)
        self.assertLess(_rotation_angle_deg(R_GT, sols[0][0]), 1.0)


class TestEpnpInvalidInput(unittest.TestCase):
    def test_three_points_raise(self) -> None:
        pts = _cloud(3, seed=0)
        with self.assertRaises(ValueError):
            epnp(pts, _project(pts, R_GT, T_GT), K_TEST)

    def test_identical_points_raise(self) -> None:
        with self.assertRaises(ValueError):
            epnp(np.ones((6, 3)), np.zeros((6, 2)), K_TEST)

    def test_shape_mismatch_raise(self) -> None:
        pts = _cloud(6, seed=0)
        with self.assertRaises(ValueError):
            epnp(pts, np.zeros((5, 2)), K_TEST)

    def test_bad_point_shape_raise(self) -> None:
        with self.assertRaises(ValueError):
            epnp(np.zeros((6, 2)), np.zeros((6, 2)), K_TEST)


class TestEpnpRansac(unittest.TestCase):
    """``pnp_ransac(solver="epnp")``：4 点采样接入 RANSAC 主循环。"""

    def _data(self, outlier_ratio: float = 0.3):
        rng = np.random.default_rng(0)
        pts = np.column_stack(
            [
                rng.uniform(-1.4, 1.4, 120),
                rng.uniform(-0.9, 0.9, 120),
                rng.uniform(2.0, 7.0, 120),
            ]
        )
        uv = _project(pts, R_GT, T_GT)
        n_out = int(round(outlier_ratio * uv.shape[0]))
        idx = rng.choice(uv.shape[0], size=n_out, replace=False)
        uv[idx, 0] = rng.uniform(0, 639, n_out)
        uv[idx, 1] = rng.uniform(0, 479, n_out)
        return pts, uv

    def test_epnp_solver_recovers(self) -> None:
        pts, uv = self._data(0.3)
        rot, tvec, mask, rms = pnp_ransac(
            pts, uv, K_TEST, threshold=2.0, seed=7, solver="epnp", max_iters=600
        )
        self.assertLess(_rotation_angle_deg(R_GT, rot), 0.5)
        np.testing.assert_allclose(tvec, T_GT, atol=0.02)
        self.assertGreater(int(mask.sum()), 70)
        self.assertLess(rms, 2.0)

    def test_agrees_with_dlt(self) -> None:
        pts, uv = self._data(0.2)
        r1, t1, _m1, _r1 = pnp_ransac(pts, uv, K_TEST, threshold=2.0, seed=3)
        r2, t2, _m2, _r2 = pnp_ransac(
            pts, uv, K_TEST, threshold=2.0, seed=3, solver="epnp", max_iters=600
        )
        self.assertLess(_rotation_angle_deg(r1, r2), 0.1)
        self.assertLess(float(np.linalg.norm(t1 - t2)), 5e-3)

    def test_too_few_points_raise(self) -> None:
        pts = _cloud(3, seed=0)
        with self.assertRaises(ValueError):
            pnp_ransac(pts, _project(pts, R_GT, T_GT), K_TEST, solver="epnp")


if __name__ == "__main__":
    unittest.main()
