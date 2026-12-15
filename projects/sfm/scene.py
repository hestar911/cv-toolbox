"""增量式 SfM 演示用的合成环绕场景（带真值，可复现）。

场景设计
--------
* 三维点撒在 ``(0, 0, 6)`` 附近的长方体里；
* ``m`` 台相机沿一段圆弧排开，半径 ``radius``，都看向点云中心；
* 每台相机做真实投影（``K[R|t]``），落在画面外或相机背后的点记为 ``nan``
  （未观测），可以再叠加高斯像素噪声、随机丢弃观测、注入粗差观测；
* 真值 ``X / R / T`` 全保留，所以重建精度可以逐相机、逐点地量。

坐标约定与 :mod:`algobox.vision.geometry` 一致：``X_c = R X_w + t``。
"""

from __future__ import annotations

import numpy as np

from algobox.vision.sfm import align_similarity

__all__ = [
    "camera_matrix",
    "look_at",
    "make_orbit_scene",
    "drop_observations",
    "add_outlier_observations",
    "evaluate_reconstruction",
    "rotation_angle_deg",
]

# 演示用的默认内参：640×480，焦距 800 px（约 45° 水平视场）
IMAGE_SIZE = (480, 640)
SCENE_CENTER = (0.0, 0.0, 6.0)


def camera_matrix(focal: float = 800.0, image_size: tuple[int, int] = IMAGE_SIZE) -> np.ndarray:
    """构造内参矩阵：主点在图像中心，``fx = fy = focal``，无倾斜。"""
    h, w = image_size
    return np.array(
        [[focal, 0.0, (w - 1) / 2.0], [0.0, focal, (h - 1) / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def look_at(
    position: np.ndarray, target: np.ndarray, up: np.ndarray = (0.0, -1.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """相机在 ``position`` 看向 ``target``，返回世界 → 相机的 ``(R, t)``。

    相机坐标轴：``x`` 向右、``y`` 向下（与图像像素方向一致）、``z`` 向前。
    ``R`` 的三行就是这三个轴在世界系下的方向，``t = -R·position``。
    """
    pos = np.asarray(position, dtype=np.float64)
    fwd = np.asarray(target, dtype=np.float64) - pos
    fwd = fwd / np.linalg.norm(fwd)
    right = np.cross(fwd, np.asarray(up, dtype=np.float64))
    right = right / np.linalg.norm(right)
    down = np.cross(fwd, right)
    rot = np.vstack([right, down, fwd])
    return rot, -rot @ pos


def make_orbit_scene(
    n_points: int = 200,
    n_cameras: int = 5,
    span_deg: float = 30.0,
    radius: float = 6.0,
    focal: float = 800.0,
    noise: float = 0.0,
    seed: int = 0,
) -> dict:
    """生成环绕点云的 ``n_cameras`` 个视角及带真值的观测。

    Args:
        n_points: 三维点数。
        n_cameras: 相机数（沿圆弧均匀排布）。
        span_deg: 圆弧总张角（度），相机分布在 ``[-span/2, +span/2]``。
        radius: 相机到点云中心的距离。
        focal: 焦距（像素）。
        noise: 观测像素噪声标准差（像素），0 表示无噪声。
        seed: 随机种子（点云与噪声共用）。

    Returns:
        字典：``uvs`` ``(m, n, 2)``（未观测为 nan）、``K``、``X``（真值点云）、
        ``R`` / ``T``（真值位姿）、``centers``（相机中心）、``visible`` 掩码。
    """
    rng = np.random.default_rng(seed)
    center = np.asarray(SCENE_CENTER, dtype=np.float64)
    pts = center + rng.uniform([-0.9, -0.6, -1.0], [0.9, 0.6, 1.0], size=(n_points, 3))
    angles = np.linspace(-np.radians(span_deg) / 2.0, np.radians(span_deg) / 2.0, n_cameras)
    centers = np.column_stack(
        [radius * np.sin(angles), np.zeros(n_cameras), center[2] - radius * np.cos(angles)]
    )
    k = camera_matrix(focal)
    h, w = IMAGE_SIZE
    rots = np.empty((n_cameras, 3, 3), dtype=np.float64)
    tvecs = np.empty((n_cameras, 3), dtype=np.float64)
    uvs = np.full((n_cameras, n_points, 2), np.nan, dtype=np.float64)
    for c in range(n_cameras):
        rots[c], tvecs[c] = look_at(centers[c], center)
        xc = pts @ rots[c].T + tvecs[c]
        depth = xc[:, 2]
        uv = xc[:, :2] / np.maximum(depth, 1e-12)[:, None]
        uv = uv @ k[:2, :2].T + k[:2, 2]
        in_frame = (
            (depth > 1e-6)
            & (uv[:, 0] >= 0.0) & (uv[:, 0] <= w - 1.0)
            & (uv[:, 1] >= 0.0) & (uv[:, 1] <= h - 1.0)
        )
        uv_in = uv[in_frame]
        if noise > 0.0:
            uv_in = uv_in + rng.normal(0.0, noise, size=uv_in.shape)
        uvs[c, in_frame] = uv_in
    # 把世界坐标系换到 0 号相机：R[0] = I, T[0] = 0（投影结果不变，方便 BA 固定 0 号相机）
    r0 = rots[0].copy()
    t0 = tvecs[0].copy()
    rots = rots @ r0.T
    tvecs = tvecs - np.einsum("cij,j->ci", rots, t0)
    pts = pts @ r0.T + t0
    centers = centers @ r0.T + t0
    return {
        "uvs": uvs,
        "K": k,
        "X": pts,
        "R": rots,
        "T": tvecs,
        "centers": centers,
        "visible": np.isfinite(uvs).all(axis=2),
    }


def drop_observations(
    uvs: np.ndarray, ratio: float = 0.3, seed: int = 0, min_views: int = 2
) -> np.ndarray:
    """随机把 ``ratio`` 比例的观测置为 ``nan``，但每条轨迹至少保留 ``min_views`` 个视角。

    模拟遮挡 / 匹配丢失。每条轨迹先按比例丢弃，若剩得不够再从未被丢弃的观测里
    随机补回，保证不会出现"某条轨迹只剩 0~1 个观测"这种没法三角化的退化。
    """
    arr = np.array(uvs, dtype=np.float64, copy=True)
    if not (0.0 <= ratio < 1.0):
        raise ValueError("ratio 必须在 [0, 1) 内")
    if min_views < 2:
        raise ValueError("min_views 至少为 2")
    rng = np.random.default_rng(seed)
    obs = np.isfinite(arr).all(axis=2)
    roll = rng.random(obs.shape) < ratio
    keep = obs & ~roll
    for p in range(arr.shape[1]):
        seen = np.flatnonzero(obs[:, p])
        kept = np.flatnonzero(keep[:, p])
        if kept.size < min_views:
            # 补回：从被丢弃的观测里随机挑够 min_views 个
            need = min(min_views, seen.size) - kept.size
            if need > 0:
                dropped = np.array([c for c in seen if roll[c, p]], dtype=int)
                if need <= dropped.size:
                    restore = rng.choice(dropped, size=need, replace=False)
                    keep[restore, p] = True
                else:
                    keep[seen, p] = True
        arr[~keep[:, p], p, :] = np.nan
    return arr


def add_outlier_observations(
    uvs: np.ndarray, ratio: float = 0.1, magnitude: float = 40.0, seed: int = 0
) -> np.ndarray:
    """随机挑 ``ratio`` 比例的观测，在像素上平移 ``magnitude`` 像素（随机方向）。

    用来检验 BA 的鲁棒损失：普通最小二乘会被这些粗差拖偏。
    """
    arr = np.array(uvs, dtype=np.float64, copy=True)
    if not (0.0 <= ratio < 1.0):
        raise ValueError("ratio 必须在 [0, 1) 内")
    rng = np.random.default_rng(seed)
    idx = np.argwhere(np.isfinite(arr).all(axis=2))
    n_bad = int(round(ratio * idx.shape[0]))
    if n_bad == 0 or idx.shape[0] == 0:
        return arr
    chosen = idx[rng.choice(idx.shape[0], size=n_bad, replace=False)]
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n_bad)
    arr[chosen[:, 0], chosen[:, 1], 0] += magnitude * np.cos(ang)
    arr[chosen[:, 0], chosen[:, 1], 1] += magnitude * np.sin(ang)
    return arr


def rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """两旋转矩阵的夹角（度）。"""
    rel = np.asarray(rot_a, dtype=np.float64).T @ np.asarray(rot_b, dtype=np.float64)
    cos_t = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    skew_norm = float(np.linalg.norm(
        [rel[2, 1] - rel[1, 2], rel[0, 2] - rel[2, 0], rel[1, 0] - rel[0, 1]]
    ))
    return float(np.degrees(np.arctan2(0.5 * skew_norm, cos_t)))


def evaluate_reconstruction(result, scene: dict) -> dict:
    """把 :class:`algobox.vision.sfm.SfmResult` 与真值对齐后算各项误差。

    单目重建只在相似变换下确定尺度，所以先用已三角化的点做 Umeyama 相似对齐
    ``X' = s·R_a·X_est + t_a``，再把同一相似变换作用到相机上：

    * 相机旋转：``R' = R_est·R_aᵀ``；
    * 相机位姿（在真值世界系下）：``t' = s·t_est − R'·t_a``，中心 ``C' = −R'ᵀ·t'``；
    * 三维点：``‖X' − X_gt‖``（真值单位）。

    Returns:
        字典：``n_registered``、``n_points``、``scale``、``point_rms``、
        ``point_max``、``rot_mean_deg``、``rot_max_deg``、``center_rms``、
        ``reproj_rms``。没有有效点时误差项为 ``nan``。
    """
    reg = np.asarray(result.registered, dtype=bool)
    pts_est = np.asarray(result.points3d, dtype=np.float64)
    valid = np.isfinite(pts_est).all(axis=1)
    out = {
        "n_registered": int(reg.sum()),
        "n_points": int(valid.sum()),
        "scale": float("nan"),
        "point_rms": float("nan"),
        "point_max": float("nan"),
        "rot_mean_deg": float("nan"),
        "rot_max_deg": float("nan"),
        "center_rms": float("nan"),
        "reproj_rms": float(result.rms),
    }
    if valid.sum() < 3 or not reg.any():
        return out
    rot_a, t_a, scale = align_similarity(pts_est[valid], scene["X"][valid])
    aligned = scale * pts_est[valid] @ rot_a.T + t_a
    per_pt = np.linalg.norm(aligned - scene["X"][valid], axis=1)
    out["scale"] = float(scale)
    out["point_rms"] = float(np.sqrt(np.mean(per_pt * per_pt)))
    out["point_max"] = float(per_pt.max())

    rot_errs = []
    center_errs = []
    for c in np.flatnonzero(reg):
        rot_world = result.rots[c] @ rot_a.T
        t_world = scale * result.tvecs[c] - rot_world @ t_a
        center_est = -rot_world.T @ t_world
        rot_errs.append(rotation_angle_deg(rot_world, scene["R"][c]))
        center_errs.append(float(np.linalg.norm(center_est - scene["centers"][c])))
    out["rot_mean_deg"] = float(np.mean(rot_errs))
    out["rot_max_deg"] = float(np.max(rot_errs))
    out["center_rms"] = float(np.sqrt(np.mean(np.square(center_errs))))
    return out
