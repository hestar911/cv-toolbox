"""位姿估计演示用的合成场景（带真值，可复现）。

为什么全用合成数据
------------------
位姿估计的"准不准"必须对着**真值**量：真实照片拿不到精确的三维点坐标与
相机位姿，只能靠重投影误差间接判断——而重投影误差小的解仍可能位姿错得离谱
（平面场景尤其如此）。合成场景里 ``R``、``t``、三维点全部已知，
于是每一项误差都能直接算出来，也就能诚实地说"这个方法在这个配置下差多少"。

坐标约定统一为 ``X_c = R X_w + t``，像素投影 ``x = K X_c / X_c^z``。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "camera_matrix",
    "scene_points",
    "project",
    "projection_matrix",
    "make_two_view",
    "add_outliers",
    "pose_error",
    "rotation_angle_deg",
    "direction_angle_deg",
    "make_handeye_problem",
    "make_depth_layers",
]

# 演示用的默认内参：640×480，焦距 800 px（约 45° 水平视场）
IMAGE_SIZE = (480, 640)


def camera_matrix(focal: float = 800.0, image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """构造内参矩阵：主点在图像中心，``fx = fy = focal``，无倾斜。"""
    h, w = image_size
    return np.array(
        [[focal, 0.0, (w - 1) / 2.0], [0.0, focal, (h - 1) / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def scene_points(n: int = 120, seed: int = 0, box: tuple = (1.4, 0.9, 2.0, 7.0)) -> np.ndarray:
    """在相机前方的一个长方体里撒点，保证所有点深度为正（都在相机前面）。

    Args:
        n: 点数。
        seed: 随机种子。
        box: ``(x_half, y_half, z_min, z_max)``。
    """
    rng = np.random.default_rng(seed)
    xh, yh, z0, z1 = box
    return np.stack(
        [
            rng.uniform(-xh, xh, n),
            rng.uniform(-yh, yh, n),
            rng.uniform(z0, z1, n),
        ],
        axis=1,
    )


def project(points3d: np.ndarray, rot: np.ndarray, tvec: np.ndarray, k: np.ndarray) -> np.ndarray:
    """世界点 → 像素：``x = K (R X + t)``，齐次归一化后取前两维。"""
    xc = np.asarray(points3d, dtype=np.float64) @ np.asarray(rot, dtype=np.float64).T + np.asarray(
        tvec, dtype=np.float64
    ).reshape(1, 3)
    uv = xc[:, :2] / xc[:, 2:3]
    kk = np.asarray(k, dtype=np.float64)
    return uv @ kk[:2, :2].T + kk[:2, 2]


def projection_matrix(rot: np.ndarray, tvec: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``P = K [R | t]``。"""
    return np.asarray(k, dtype=np.float64) @ np.hstack(
        [np.asarray(rot, dtype=np.float64), np.asarray(tvec, dtype=np.float64).reshape(3, 1)]
    )


def make_two_view(
    n_points: int = 120,
    rot_vec: np.ndarray | None = None,
    tvec: np.ndarray | None = None,
    focal: float = 800.0,
    seed: int = 0,
) -> dict:
    """生成一对带真值的两视图观测。

    Returns:
        字典：``X``（世界点）、``K``、``R``、``t``（右相机相对左相机）、
        ``uv1``/``uv2``（像素）、``P1``/``P2``（投影矩阵）。
    """
    r = np.array([0.05, -0.12, 0.03]) if rot_vec is None else np.asarray(rot_vec, dtype=np.float64)
    tt = np.array([-0.45, 0.02, 0.08]) if tvec is None else np.asarray(tvec, dtype=np.float64)
    k = camera_matrix(focal)
    x = scene_points(n_points, seed=seed)

    from algobox.vision.geometry import rodrigues

    rot = rodrigues(r)
    uv1 = project(x, np.eye(3), np.zeros(3), k)
    uv2 = project(x, rot, tt, k)
    return {
        "X": x,
        "K": k,
        "R": rot,
        "t": tt,
        "uv1": uv1,
        "uv2": uv2,
        "P1": projection_matrix(np.eye(3), np.zeros(3), k),
        "P2": projection_matrix(rot, tt, k),
    }


def add_outliers(
    points: np.ndarray,
    ratio: float,
    image_size: tuple[int, int] = IMAGE_SIZE,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """把 ``ratio`` 比例的观测替换成图像范围内的均匀随机点（模拟误匹配）。

    返回 ``(污染后的点, 外点掩码)``——掩码便于事后单独统计内点上的误差，
    否则"平均误差"会被离群的错误匹配带偏，看不出算法本身好不好。
    """
    pts = np.asarray(points, dtype=np.float64).copy()
    n = pts.shape[0]
    count = int(round(ratio * n))
    if count <= 0:
        return pts, np.zeros(n, dtype=bool)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=count, replace=False)
    h, w = image_size
    pts[idx, 0] = rng.uniform(0, w - 1, count)
    pts[idx, 1] = rng.uniform(0, h - 1, count)
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return pts, mask


def rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """两个旋转之间的夹角（度）。

    用 ``atan2`` 而不是 ``arccos``：夹角趋近 0 时 ``cosθ`` 会算成 ``1 − ε``，
    ``arccos`` 把它开方放大成 ``√(2ε) ≈ 1.5e-8 rad ≈ 8.6e-7°`` 的假误差，
    于是"误差为 0"的结果会被报成 1.2e-6°，演示表格里就会出现不存在的残差。
    """
    rel = np.asarray(rot_a, dtype=np.float64).T @ np.asarray(rot_b, dtype=np.float64)
    cos_t = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    skew_norm = float(np.linalg.norm(
        [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]
    ))
    return float(np.degrees(np.arctan2(0.5 * skew_norm, cos_t)))


def direction_angle_deg(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """两个方向向量的夹角（度），同样用 ``atan2`` 规避 0 附近的 ``arccos`` 放大。"""
    a = np.asarray(vec_a, dtype=np.float64).reshape(3)
    b = np.asarray(vec_b, dtype=np.float64).reshape(3)
    norm_a, norm_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    a, b = a / norm_a, b / norm_b
    return float(np.degrees(np.arctan2(float(np.linalg.norm(np.cross(a, b))), float(a @ b))))


def pose_error(
    rot: np.ndarray, tvec: np.ndarray, rot_gt: np.ndarray, t_gt: np.ndarray
) -> dict[str, float]:
    """位姿误差三项：旋转角误差（度）、平移方向误差（度）、平移绝对误差。

    单目位姿的平移只有**方向**有意义（尺度不可观），所以必须分开报
    "方向误差"和"绝对误差"，否则会拿一个没有尺度的 ``t`` 去比有尺度的真值，
    得出虚假的 0.9 误差或者虚假的 0.0001 误差。
    """
    t = np.asarray(tvec, dtype=np.float64).reshape(3)
    tg = np.asarray(t_gt, dtype=np.float64).reshape(3)
    nt, ntg = np.linalg.norm(t), np.linalg.norm(tg)
    dir_deg = 0.0 if (nt < 1e-12 or ntg < 1e-12) else direction_angle_deg(t, tg)
    return {
        "rotation_deg": rotation_angle_deg(rot, rot_gt),
        "translation_dir_deg": dir_deg,
        "translation_abs": float(np.linalg.norm(t - tg)),
    }


def make_handeye_problem(
    n_motions: int = 6, seed: int = 0, noise_deg: float = 0.0, noise_m: float = 0.0
) -> dict:
    """构造 ``A X = X B`` 的手眼标定问题，返回真值与观测。

    物理含义：机械臂动一次，末端位姿变化为 ``A``（正运动学给出，精确）；
    相机看到的标定板位姿变化为 ``B = X⁻¹ A X``（由视觉估计，带噪声）。

    Returns:
        字典：``motions_a``/``motions_b``（``(R, t)`` 列表）、``R_x``/``t_x``（真值）、
        ``axes``（各次运动的旋转轴，用来检查是否退化）。
    """
    from algobox.vision.geometry import compose_pose, invert_pose, rodrigues, rot_to_rvec

    rng = np.random.default_rng(seed)
    rot_x = rodrigues(np.array([0.15, -0.30, 0.22]))
    t_x = np.array([0.08, -0.05, 0.12])

    motions_a: list[tuple[np.ndarray, np.ndarray]] = []
    motions_b: list[tuple[np.ndarray, np.ndarray]] = []
    axes = []
    for _ in range(n_motions):
        # 每次运动：绕一个随机轴转 15°~40°，再带一段平移
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = np.radians(rng.uniform(15.0, 40.0))
        r_a = rodrigues(axis * angle)
        t_a = rng.normal(scale=0.15, size=3)
        motions_a.append((r_a, t_a))
        axes.append(axis)

        # B = X⁻¹ A X（同一物理运动在相机坐标系下的表达）
        b = compose_pose(invert_pose(rot_x, t_x), compose_pose((r_a, t_a), (rot_x, t_x)))

        # 视觉侧加噪声：旋转扰动 + 平移扰动
        if noise_deg > 0 or noise_m > 0:
            d_rot = rodrigues(rng.normal(scale=np.radians(noise_deg) / np.sqrt(3.0), size=3))
            d_t = rng.normal(scale=noise_m, size=3)
            b = (d_rot @ b[0], b[1] + d_t)
        motions_b.append(b)

    return {
        "motions_a": motions_a,
        "motions_b": motions_b,
        "R_x": rot_x,
        "t_x": t_x,
        "axes": np.asarray(axes),
        "rot_deg": float(np.degrees(np.linalg.norm(rot_to_rvec(rot_x)))),
    }


def make_depth_layers(
    depths: list[float], focal: float = 800.0, baseline: float = 0.30, seed: int = 0
) -> list[dict]:
    """在若干深度层上各放一个点，用来展示"视差随深度反比衰减"。

    每层的点数取 40，深度方向留一点抖动，避免完全共面导致退化。
    """
    rng = np.random.default_rng(seed)
    k = camera_matrix(focal)
    layers = []
    for z in depths:
        n = 40
        x = np.stack(
            [
                rng.uniform(-0.15, 0.15, n) * z / 3.0,
                rng.uniform(-0.10, 0.10, n) * z / 3.0,
                np.full(n, z) + rng.uniform(-0.02, 0.02, n),
            ],
            axis=1,
        )
        uv1 = project(x, np.eye(3), np.zeros(3), k)
        uv2 = project(x, np.eye(3), np.array([-baseline, 0.0, 0.0]), k)
        layers.append(
            {
                "depth": float(z),
                "X": x,
                "uv1": uv1,
                "uv2": uv2,
                "disparity": float(np.mean(uv1[:, 0] - uv2[:, 0])),
                "K": k,
                "baseline": baseline,
            }
        )
    return layers
