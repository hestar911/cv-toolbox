"""光束法平差（``bundle_adjust``）与增量式 SfM（``incremental_sfm``）的单元测试。

判据同样锚在真值/解析性质上，而不是"跑通不报错"：

* **BA 的无噪声不动点与收敛**：真值处 cost 必须是 ~1e-24（残差为 0，一步都不该走）；
  从"位姿错 2°、点错 0.1"出发，LM 必须二次收敛到 cost ~1e-21、旋转误差 ~1e-10°。
  如果 Schur 补少算了相机之间的交叉块（共享点的相机通过 W V⁻¹ Wᵀ 耦合），
  收敛会退化成线性：cost 掉到 1e-4 就卡住，这条测试会直接失败。
* **规范自由度**：固定相机下标对应的输出必须与输入逐位相等；单目尺度仍不可观，
  点坐标要先相似对齐再比（对齐后误差 < 1e-5）。
* **Huber 的鲁棒性**：10% 观测错 40 px 时，Huber(δ=2) 的旋转/点误差必须明显小于
  普通最小二乘（实测线性 3.4° / 0.186，Huber 1.16° / 0.096），且尺度漂移被拉回 1 附近。
* **增量式 SfM**：无噪声 5 相机必须回到机器精度；0.5 px 噪声下全部注册、旋转误差
  < 0.25°；双相机最小场景必须能初始化（E 代数解的 0.77° 偏差要靠两视图 BA 拉回）；
  观测缺 30% 仍能重建；只看到 2 条轨迹的相机必须保持未注册。
"""

from __future__ import annotations

import unittest

import numpy as np

from algobox.vision.geometry import rodrigues, triangulate_dlt
from algobox.vision.sfm import (
    BundleAdjustResult,
    SfmResult,
    align_similarity,
    bundle_adjust,
    incremental_sfm,
    triangulate_multiview,
)
from projects.sfm.scene import (
    add_outlier_observations,
    drop_observations,
    evaluate_reconstruction,
    make_orbit_scene,
    rotation_angle_deg,
)


def _observations(uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把观测矩阵 (m, n, 2) 展开成 BA 需要的 (cam_idx, pt_idx, uv)。"""
    obs = np.isfinite(uvs).all(axis=2)
    cam_idx, pt_idx = np.nonzero(obs)
    return cam_idx.astype(np.intp), pt_idx.astype(np.intp), uvs[cam_idx, pt_idx]


def _perturb(scene: dict, seed: int = 0):
    """给真值位姿/点加扰动当 BA 初值；0 号相机保持真值（它是固定的规范相机）。"""
    rng = np.random.default_rng(seed)
    m = scene["R"].shape[0]
    rots = np.array([rodrigues(rng.normal(0.0, 0.03, 3)) @ scene["R"][c] for c in range(m)])
    tvecs = scene["T"] + rng.normal(0.0, 0.1, (m, 3))
    pts = scene["X"] + rng.normal(0.0, 0.1, scene["X"].shape)
    rots[0], tvecs[0] = scene["R"][0], scene["T"][0]
    return rots, tvecs, pts


def _aligned_point_rms(est: np.ndarray, gt: np.ndarray) -> float:
    """相似对齐后的点 RMS（单目重建尺度不可观，必须对齐后再比）。"""
    rot, tvec, scale = align_similarity(est, gt)
    aligned = scale * est @ rot.T + tvec
    err = np.linalg.norm(aligned - gt, axis=1)
    return float(np.sqrt(np.mean(err * err)))


def _pose_and_point_errors(res, scene: dict) -> tuple[float, float, float]:
    """把 BA 结果与真值做相似对齐，返回 (旋转误差 max(°), 点 RMS, 对齐尺度)。"""
    rot_a, t_a, scale = align_similarity(res.points3d, scene["X"])
    aligned = scale * res.points3d @ rot_a.T + t_a
    pt_rms = float(np.sqrt(np.mean(np.sum((aligned - scene["X"]) ** 2, axis=1))))
    rot_max = max(
        rotation_angle_deg(res.rots[c] @ rot_a.T, scene["R"][c])
        for c in range(scene["R"].shape[0])
    )
    return rot_max, pt_rms, scale


class TestBundleAdjust(unittest.TestCase):
    """光束法平差：不动点、收敛、固定相机、Huber、输入校验。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = make_orbit_scene(n_points=60, n_cameras=4, noise=0.0, seed=1)
        cls.cam_idx, cls.pt_idx, cls.uv = _observations(cls.scene["uvs"])

    def test_ground_truth_is_fixed_point(self) -> None:
        """真值处重投影残差为 0，BA 不应移动任何参数。"""
        sc = self.scene
        res = bundle_adjust(
            sc["R"], sc["T"], sc["X"], self.cam_idx, self.pt_idx, self.uv, sc["K"], iters=10
        )
        self.assertIsInstance(res, BundleAdjustResult)
        self.assertLess(res.initial_cost, 1e-20)
        self.assertLess(res.final_cost, 1e-20)
        self.assertTrue(res.converged)
        self.assertLess(np.abs(res.points3d - sc["X"]).max(), 1e-9)
        self.assertLess(np.abs(res.rots - sc["R"]).max(), 1e-9)
        self.assertLess(np.abs(res.tvecs - sc["T"]).max(), 1e-9)

    def test_converges_from_perturbed_start(self) -> None:
        """从扰动初值出发必须二次收敛到真解（无噪声）。"""
        sc = self.scene
        rots_p, tvecs_p, pts_p = _perturb(sc, seed=0)
        self.assertGreater(rotation_angle_deg(rots_p[1], sc["R"][1]), 0.5, "初值扰动应足够明显")

        res = bundle_adjust(
            rots_p, tvecs_p, pts_p, self.cam_idx, self.pt_idx, self.uv, sc["K"], iters=50
        )
        self.assertTrue(res.converged, "无噪声 BA 应在 50 轮内收敛")
        self.assertLess(res.final_cost, 1e-12, "无噪声解的目标值应到机器精度附近")
        self.assertLess(res.final_cost, res.initial_cost * 1e-12)
        self.assertLess(res.rms, 1e-5)
        for c in range(sc["R"].shape[0]):
            self.assertLess(rotation_angle_deg(res.rots[c], sc["R"][c]), 1e-4)
        self.assertLess(_aligned_point_rms(res.points3d, sc["X"]), 1e-5)

    def test_fixed_cameras_stay_unchanged(self) -> None:
        """fixed_cameras 里的相机必须与输入逐位相等，其余相机收敛到真值。"""
        sc = self.scene
        rots_p, tvecs_p, pts_p = _perturb(sc, seed=3)
        rots_p[2], tvecs_p[2] = sc["R"][2], sc["T"][2]     # 固定 2 号相机时它必须自洽

        res = bundle_adjust(
            rots_p, tvecs_p, pts_p, self.cam_idx, self.pt_idx, self.uv, sc["K"],
            iters=50, fixed_cameras=(0, 2),
        )
        np.testing.assert_array_equal(res.rots[0], rots_p[0])
        np.testing.assert_array_equal(res.tvecs[0], tvecs_p[0])
        np.testing.assert_array_equal(res.rots[2], rots_p[2])
        np.testing.assert_array_equal(res.tvecs[2], tvecs_p[2])
        for c in (1, 3):
            self.assertLess(rotation_angle_deg(res.rots[c], sc["R"][c]), 1e-3)
        self.assertLess(res.final_cost, 1e-10)

    def test_all_cameras_fixed_optimizes_points_only(self) -> None:
        """所有相机都固定时，只优化点：位姿逐位不变，点被拉回真值。"""
        sc = self.scene
        _, _, pts_p = _perturb(sc, seed=4)
        res = bundle_adjust(
            sc["R"], sc["T"], pts_p, self.cam_idx, self.pt_idx, self.uv, sc["K"],
            iters=30, fixed_cameras=tuple(range(sc["R"].shape[0])),
        )
        np.testing.assert_array_equal(res.rots, sc["R"])
        np.testing.assert_array_equal(res.tvecs, sc["T"])
        self.assertLess(res.final_cost, 1e-12)
        self.assertLess(np.abs(res.points3d - sc["X"]).max(), 1e-6)

    def test_huber_downweights_outliers(self) -> None:
        """10% 观测错 40 px：Huber(δ=2) 必须显著优于普通最小二乘。"""
        sc = make_orbit_scene(n_points=120, n_cameras=4, noise=0.5, seed=5)
        clean = sc["uvs"]
        bad = add_outlier_observations(clean, ratio=0.1, magnitude=40.0, seed=1)
        cam_idx, pt_idx, uv = _observations(bad)

        lin = bundle_adjust(
            sc["R"], sc["T"], sc["X"], cam_idx, pt_idx, uv, sc["K"], iters=60, loss="linear"
        )
        hub = bundle_adjust(
            sc["R"], sc["T"], sc["X"], cam_idx, pt_idx, uv, sc["K"],
            iters=60, loss="huber", f_scale=2.0,
        )
        rot_lin, pt_lin, scale_lin = _pose_and_point_errors(lin, sc)
        rot_hub, pt_hub, scale_hub = _pose_and_point_errors(hub, sc)

        self.assertGreater(rot_lin, 1.0, "线性最小二乘应被粗差明显拉偏")
        self.assertLess(rot_hub, 0.6 * rot_lin)
        self.assertLess(pt_hub, 0.7 * pt_lin)
        self.assertLess(abs(scale_hub - 1.0), 0.05, "Huber 应把尺度漂移拉回 1 附近")
        self.assertGreater(abs(scale_lin - 1.0), 0.1, "线性解的尺度应被粗差明显拉偏")

    def test_rejects_invalid_inputs(self) -> None:
        sc = self.scene
        ci, pi, uv = self.cam_idx, self.pt_idx, self.uv
        with self.assertRaises(ValueError):              # rots 形状不对
            bundle_adjust(sc["R"][:-1], sc["T"], sc["X"], ci, pi, uv, sc["K"])
        with self.assertRaises(ValueError):              # 没有观测
            bundle_adjust(
                sc["R"], sc["T"], sc["X"],
                np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp), np.zeros((0, 2)), sc["K"],
            )
        with self.assertRaises(ValueError):              # 相机下标越界
            bundle_adjust(sc["R"], sc["T"], sc["X"], ci + 99, pi, uv, sc["K"])
        with self.assertRaises(ValueError):              # 点下标为负
            bundle_adjust(sc["R"], sc["T"], sc["X"], ci, pi - 1, uv, sc["K"])
        with self.assertRaises(ValueError):              # uv 形状不匹配
            bundle_adjust(sc["R"], sc["T"], sc["X"], ci, pi, uv[:-1], sc["K"])
        with self.assertRaises(ValueError):              # uv 含 nan
            uv_nan = uv.copy()
            uv_nan[0, 0] = np.nan
            bundle_adjust(sc["R"], sc["T"], sc["X"], ci, pi, uv_nan, sc["K"])
        with self.assertRaises(ValueError):              # 未知损失
            bundle_adjust(sc["R"], sc["T"], sc["X"], ci, pi, uv, sc["K"], loss="cauchy")
        with self.assertRaises(ValueError):              # Huber 阈值非正
            bundle_adjust(sc["R"], sc["T"], sc["X"], ci, pi, uv, sc["K"], loss="huber", f_scale=0.0)
        with self.assertRaises(ValueError):              # 迭代次数为负
            bundle_adjust(sc["R"], sc["T"], sc["X"], ci, pi, uv, sc["K"], iters=-1)
        with self.assertRaises(ValueError):              # 固定相机越界
            bundle_adjust(sc["R"], sc["T"], sc["X"], ci, pi, uv, sc["K"], fixed_cameras=(9,))


class TestTriangulateMultiview(unittest.TestCase):
    """多视图三角化：与两视图 DLT 一致、多视角平均降噪、形状校验。"""

    def test_matches_two_view_triangulate_dlt(self) -> None:
        sc = make_orbit_scene(n_points=40, n_cameras=3, noise=0.0, seed=2)
        projs = np.array([
            sc["K"] @ np.hstack([sc["R"][c], sc["T"][c].reshape(3, 1)]) for c in range(3)
        ])
        n = sc["X"].shape[0]
        projs2 = np.broadcast_to(projs[:2][None], (n, 2, 3, 4)).copy()
        uvs2 = sc["uvs"][:2].transpose(1, 0, 2)
        x_multi = triangulate_multiview(projs2, uvs2)
        x_dlt = triangulate_dlt(projs[0], projs[1], sc["uvs"][0], sc["uvs"][1])
        np.testing.assert_allclose(x_multi, x_dlt, rtol=1e-9, atol=1e-8)
        self.assertLess(np.abs(x_multi - sc["X"]).max(), 1e-6)

    def test_multiview_reduces_noise(self) -> None:
        """5 个视角的线性三角化应明显优于只用前 2 个视角。"""
        sc = make_orbit_scene(n_points=120, n_cameras=5, noise=1.0, seed=1)
        projs = np.array([
            sc["K"] @ np.hstack([sc["R"][c], sc["T"][c].reshape(3, 1)]) for c in range(5)
        ])
        n = sc["X"].shape[0]
        projs_all = np.tile(projs[None], (n, 1, 1, 1))
        uvs_all = sc["uvs"].transpose(1, 0, 2)

        x_2 = triangulate_dlt(projs[0], projs[1], sc["uvs"][0], sc["uvs"][1])
        x_5 = triangulate_multiview(projs_all, uvs_all)
        rms_2 = float(np.sqrt(np.mean(np.sum((x_2 - sc["X"]) ** 2, axis=1))))
        rms_5 = float(np.sqrt(np.mean(np.sum((x_5 - sc["X"]) ** 2, axis=1))))
        self.assertLess(rms_5, 0.5 * rms_2, "5 视角应把三角化误差降到两视角的一半以下")
        self.assertLess(rms_5, 0.03)

    def test_rejects_bad_shapes(self) -> None:
        sc = make_orbit_scene(n_points=10, n_cameras=3, noise=0.0, seed=0)
        projs = np.array([
            sc["K"] @ np.hstack([sc["R"][c], sc["T"][c].reshape(3, 1)]) for c in range(3)
        ])
        projs_all = np.tile(projs[None], (10, 1, 1, 1))
        uvs_all = sc["uvs"].transpose(1, 0, 2)
        with self.assertRaises(ValueError):              # 只有 1 个视角
            triangulate_multiview(projs_all[:, :1], uvs_all[:, :1])
        with self.assertRaises(ValueError):              # 投影矩阵形状不对
            triangulate_multiview(projs_all[..., :3, :3], uvs_all)
        with self.assertRaises(ValueError):              # 观测数量不匹配
            triangulate_multiview(projs_all, uvs_all[:, :2])


class TestAlignSimilarity(unittest.TestCase):
    """Umeyama 相似对齐：精确恢复（R, t, s）且 R 一定是真旋转。"""

    def test_recovers_planted_similarity(self) -> None:
        rng = np.random.default_rng(0)
        est = rng.normal(0.0, 1.0, (50, 3))
        rot0 = rodrigues(np.array([0.3, -0.2, 0.5]))
        t0 = np.array([1.0, 2.0, -1.0])
        s0 = 2.5
        gt = s0 * est @ rot0.T + t0

        rot, tvec, scale = align_similarity(est, gt)
        self.assertLess(rotation_angle_deg(rot, rot0), 1e-10)
        np.testing.assert_allclose(tvec, t0, atol=1e-12)
        self.assertAlmostEqual(scale, s0, places=12)

    def test_rotation_is_proper_even_for_mirrored_data(self) -> None:
        rng = np.random.default_rng(1)
        est = rng.normal(0.0, 1.0, (30, 3))
        mirrored = est * np.array([1.0, 1.0, -1.0])
        rot, _t, _s = align_similarity(est, mirrored)
        self.assertAlmostEqual(float(np.linalg.det(rot)), 1.0, places=9)
        rot2, _t2, _s2 = align_similarity(est, rng.normal(0.0, 1.0, (30, 3)))
        self.assertAlmostEqual(float(np.linalg.det(rot2)), 1.0, places=9)

    def test_without_scale(self) -> None:
        rng = np.random.default_rng(2)
        est = rng.normal(0.0, 1.0, (40, 3))
        rot0 = rodrigues(np.array([-0.4, 0.1, 0.2]))
        t0 = np.array([0.5, -1.0, 3.0])
        gt = est @ rot0.T + t0
        rot, tvec, scale = align_similarity(est, gt, with_scale=False)
        self.assertEqual(scale, 1.0)
        self.assertLess(rotation_angle_deg(rot, rot0), 1e-10)
        np.testing.assert_allclose(tvec, t0, atol=1e-12)

    def test_rejects_invalid_inputs(self) -> None:
        est = np.zeros((5, 3))
        with self.assertRaises(ValueError):              # 形状不一致
            align_similarity(est, np.zeros((6, 3)))
        with self.assertRaises(ValueError):              # 少于 2 个点
            align_similarity(est[:1], est[:1])
        with self.assertRaises(ValueError):              # 点云方差为 0，定不了尺度
            align_similarity(np.ones((5, 3)), np.random.default_rng(0).normal(size=(5, 3)))


class TestIncrementalSfm(unittest.TestCase):
    """增量式 SfM：无噪声精度、噪声/缺失观测、双相机、未注册相机、异常输入。"""

    def test_noiseless_reconstruction(self) -> None:
        sc = make_orbit_scene(n_points=150, n_cameras=5, noise=0.0, seed=0)
        res = incremental_sfm(sc["uvs"], sc["K"], seed=0)
        self.assertIsInstance(res, SfmResult)
        self.assertTrue(res.registered.all())
        self.assertLess(res.rms, 1e-6)
        self.assertEqual(len(set(res.initial_pair)), 2)
        self.assertEqual(res.ba_runs, 4, "初始像对 1 次 + 其余 3 台相机各 1 次")
        self.assertLess(rotation_angle_deg(res.rots[0], np.eye(3)), 1e-12)
        np.testing.assert_array_equal(res.rots[0], np.eye(3))
        np.testing.assert_array_equal(res.tvecs[0], np.zeros(3))
        ev = evaluate_reconstruction(res, sc)
        self.assertEqual(ev["n_points"], 150)
        self.assertLess(ev["rot_max_deg"], 1e-3)
        self.assertLess(ev["point_rms"], 1e-3)
        self.assertLess(ev["center_rms"], 1e-3)

    def test_two_cameras_minimal_case(self) -> None:
        """只有两台相机也要能初始化：E 代数解偏 0.77° 时靠两视图 BA 拉回。"""
        sc = make_orbit_scene(n_points=150, n_cameras=2, noise=0.5, seed=0)
        res = incremental_sfm(sc["uvs"], sc["K"], seed=0)
        self.assertTrue(res.registered.all())
        self.assertEqual(res.initial_pair, (0, 1))
        self.assertEqual(res.ba_runs, 1)
        ev = evaluate_reconstruction(res, sc)
        self.assertLess(ev["rot_mean_deg"], 0.4)
        self.assertLess(ev["point_rms"], 0.03)
        self.assertLess(res.rms, 0.6)

    def test_noisy_reconstruction(self) -> None:
        sc = make_orbit_scene(n_points=150, n_cameras=5, noise=0.5, seed=0)
        res = incremental_sfm(sc["uvs"], sc["K"], seed=0)
        self.assertTrue(res.registered.all())
        self.assertEqual(res.ba_runs, 4)
        ev = evaluate_reconstruction(res, sc)
        self.assertEqual(ev["n_points"], 150)
        self.assertLess(ev["rot_mean_deg"], 0.25)
        self.assertLess(ev["point_rms"], 0.03)
        self.assertLess(ev["center_rms"], 0.08)
        self.assertLess(res.rms, 0.9)

    def test_ba_improves_points_and_reprojection(self) -> None:
        """ba_iters=0 是"不做 BA 的增量式 SfM"对照：加 BA 后点与重投影应更好。"""
        sc = make_orbit_scene(n_points=200, n_cameras=6, noise=0.5, seed=7)
        res_no = incremental_sfm(sc["uvs"], sc["K"], seed=0, ba_iters=0)
        res_ba = incremental_sfm(sc["uvs"], sc["K"], seed=0, ba_iters=30)

        self.assertEqual(res_no.ba_runs, 0)
        self.assertEqual(res_ba.ba_runs, 5)
        self.assertTrue(res_no.registered.all())
        self.assertTrue(res_ba.registered.all())

        ev_no = evaluate_reconstruction(res_no, sc)
        ev_ba = evaluate_reconstruction(res_ba, sc)
        self.assertLess(res_ba.rms, res_no.rms)
        self.assertLess(ev_ba["point_rms"], 0.95 * ev_no["point_rms"])

    def test_missing_observations_still_reconstruct(self) -> None:
        sc = make_orbit_scene(n_points=150, n_cameras=6, noise=0.5, seed=3)
        uvs = drop_observations(sc["uvs"], ratio=0.3, seed=1)
        observed = np.isfinite(uvs).all(axis=2)
        self.assertTrue((observed.sum(axis=0) >= 2).all(), "每条轨迹至少保留 2 个视角")
        self.assertLess(observed.mean(), 0.85)

        res = incremental_sfm(uvs, sc["K"], seed=0)
        self.assertTrue(res.registered.all())
        ev = evaluate_reconstruction(res, sc)
        self.assertEqual(ev["n_points"], 150)
        self.assertLess(ev["rot_mean_deg"], 0.3)
        self.assertLess(ev["point_rms"], 0.04)

    def test_unregisterable_camera_stays_out(self) -> None:
        """只看到 2 条轨迹的相机不够 PnP 点数，必须保持未注册且不污染其余相机。"""
        sc = make_orbit_scene(n_points=150, n_cameras=5, noise=0.5, seed=4)
        m, n, _ = sc["uvs"].shape
        uvs = np.concatenate([sc["uvs"], np.full((1, n, 2), np.nan)], axis=0)
        uvs[m, :2] = sc["uvs"][0, :2]

        res = incremental_sfm(uvs, sc["K"], seed=0)
        self.assertEqual(res.registered.tolist(), [True] * m + [False])
        np.testing.assert_array_equal(res.rots[m], np.eye(3))
        np.testing.assert_array_equal(res.tvecs[m], np.zeros(3))
        # 其余 5 台仍能对齐真值（未注册相机不参与 evaluate 的循环）
        ev = evaluate_reconstruction(res, sc)
        self.assertEqual(ev["n_registered"], 5)
        self.assertLess(ev["rot_mean_deg"], 0.3)

    def test_init_pair_is_respected(self) -> None:
        sc = make_orbit_scene(n_points=150, n_cameras=5, noise=0.5, seed=0)
        res = incremental_sfm(sc["uvs"], sc["K"], init_pair=(1, 3), seed=0)
        self.assertEqual(res.initial_pair, (1, 3))
        self.assertTrue(res.registered.all())
        ev = evaluate_reconstruction(res, sc)
        self.assertLess(ev["rot_mean_deg"], 0.4)

    def test_rejects_invalid_inputs(self) -> None:
        sc = make_orbit_scene(n_points=40, n_cameras=3, noise=0.0, seed=0)
        uvs, k = sc["uvs"], sc["K"]
        with self.assertRaises(ValueError):              # 观测张量形状不对
            incremental_sfm(uvs[:, :, :1], k)
        with self.assertRaises(ValueError):              # 只有 1 台相机
            incremental_sfm(uvs[:1], k)
        with self.assertRaises(ValueError):              # 全是 nan
            incremental_sfm(np.full_like(uvs, np.nan), k)
        with self.assertRaises(ValueError):              # 曝光矩阵 / 参数非法
            incremental_sfm(uvs, k.reshape(9))
        with self.assertRaises(ValueError):
            incremental_sfm(uvs, k, max_reproj_error=0.0)
        with self.assertRaises(ValueError):
            incremental_sfm(uvs, k, min_parallax_deg=0.0)
        with self.assertRaises(ValueError):
            incremental_sfm(uvs, k, ba_iters=-1)
        with self.assertRaises(ValueError):
            incremental_sfm(uvs, k, min_pnp_points=2)
        with self.assertRaises(ValueError):              # 初始像对下标非法
            incremental_sfm(uvs, k, init_pair=(0, 0))
        with self.assertRaises(ValueError):
            incremental_sfm(uvs, k, init_pair=(0, 9))
        # 两台相机各看各的轨迹，没有公共轨迹 → 选不出初始像对
        split = np.full_like(uvs[:2], np.nan)
        half = uvs.shape[1] // 2
        split[0, :half] = uvs[0, :half]
        split[1, half:] = uvs[1, half:]
        with self.assertRaises(ValueError):
            incremental_sfm(split, k)


if __name__ == "__main__":
    unittest.main()
