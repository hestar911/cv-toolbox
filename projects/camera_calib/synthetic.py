"""合成棋盘格靶标：给标定实验提供**带真值**的输入。

为什么要有合成数据
------------------
真实标定的问题是"没有真值"——你拿到一组内参，没人能告诉你它偏了多少。
合成数据可以反过来：先给定 ``K``、畸变系数和一组位姿，用**精确的相机模型**
渲染出照片，于是内参、畸变、角点坐标全部是已知量，标定结果的好坏可以直接量化。

渲染方式：逐像素**逆向光线追踪**
--------------------------------
正向渲染（画棋盘格 → 投影到图像）在畸变和透视下会把三角形拉坏、留空洞。
这里反过来做：对每个像素，先用不动点迭代把**带畸变的像素坐标**还原成
归一化光线 ``(x, y, 1)``，再看这条光线打到靶标平面 ``z = 0`` 的哪一点，
由落在哪个格子决定黑白：

.. math::

    X_b = C + s\\,d, \\quad s = -\\frac{C_z}{d_z}

其中 ``C`` 是相机中心（靶标坐标系）、``d`` 是光线方向。这样渲染出来的图像
**与标定用的畸变模型严格一致**，角点真值也不会和渲染图对不上。

为了让边缘不发虚（抗锯齿），每个像素取 ``supersample × supersample`` 个子采样点
求平均——否则硬边界的量化会把角点系统性拉偏零点几个像素，正好落在我们要
测量的精度量级上。
"""

from __future__ import annotations

import numpy as np

from projects.camera_calib.calib import (
    homography_dlt,
    project_points,
    undistort_points,
)

__all__ = [
    "checkerboard_object_points",
    "sample_poses",
    "render_checkerboard",
    "make_dataset",
    "label_checkerboard",
]


def checkerboard_object_points(rows: int, cols: int, square: float = 0.025) -> np.ndarray:
    """棋盘格**内角点**的靶标坐标，``rows × cols`` 个，``z = 0``。

    注意 ``rows/cols`` 指**内角点**数目（不是方格数）。OpenCV 的惯例是传方格数
    ``(9, 6)`` 表示 9×6 个方格、内角点 8×5 个——这里直接用内角点数，避免
    差一错误。编号顺序：先沿 x 走完一行再换行（行优先），``(i, j) → (j·s, i·s, 0)``。

    Args:
        rows: 内角点的行数。
        cols: 内角点的列数。
        square: 方格物理边长（米）。

    Returns:
        ``(rows*cols, 3)`` 的 ``float64`` 数组。
    """
    if rows < 2 or cols < 2:
        raise ValueError("棋盘格内角点每维至少 2 个")
    # 内角点位于格线交点、且**不在棋盘外边界上**：所以偏移一个方格
    pts = [
        ((j + 1) * square, (i + 1) * square, 0.0)
        for i in range(rows)
        for j in range(cols)
    ]
    return np.asarray(pts, dtype=np.float64)


def _rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    """绕 x/y/z 三个轴的旋转矩阵（角度制），顺序 Rz·Ry·Rx。"""
    ax, ay, az = np.radians([rx, ry, rz])
    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rot_z @ rot_y @ rot_x


def sample_poses(
    n_views: int,
    rows: int,
    cols: int,
    square: float,
    k: np.ndarray,
    image_size: tuple[int, int] = (480, 640),
    seed: int = 0,
    max_tilt: float = 32.0,
    coverage: float = 0.62,
    dist: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """随机采样 ``n_views`` 个"靶标看得清"的位姿。

    做法：相机放在靶标中心正前方 ``d`` 处，``d`` 由"靶标宽度占画面 ``coverage``"
    反推（``d ≈ fx·L / (coverage·W)``）；再叠一层 ±``max_tilt`` 度的倾斜。
    采样后**投影校验**：40 个角点必须全在画面内且离边界有余量，否则重采样。
    随机种子固定，保证结果可复现（同一个 seed 每次跑出同样的数字）。

    Args:
        n_views: 需要的视角数。
        rows / cols / square: 靶标参数。
        k: 内参，用于反推距离和做可见性校验。
        image_size: ``(H, W)``。
        seed: 随机种子。
        max_tilt: 每个轴的最大倾角（度）。
        coverage: 靶标在画面中的目标宽度占比。
        dist: 可选畸变向量；有畸变时用**同一畸变模型**做边界校验，避免角点被
            桶形/枕形畸变推出画面。

    Returns:
        ``[(rvec, tvec), ...]``，每个元素满足 ``X_cam = R(rvec) X + tvec``。
    """
    h, w = image_size
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    board_w = (cols + 1) * square       # 棋盘总宽（内角点 cols 个 ⇒ 方格 cols+1 个）
    board_h = (rows + 1) * square
    center = np.array([(cols + 1) * square / 2.0, (rows + 1) * square / 2.0, 0.0])

    rng = np.random.default_rng(seed)
    poses: list[tuple[np.ndarray, np.ndarray]] = []
    obj = checkerboard_object_points(rows, cols, square)

    guard = 0
    while len(poses) < n_views and guard < 20000:
        guard += 1
        rot = _rotation(
            rng.uniform(-max_tilt, max_tilt),
            rng.uniform(-max_tilt, max_tilt),
            rng.uniform(-18.0, 18.0),
        )
        # 距离按需要覆盖的宽度取，再乘随机系数让各视角大小不同
        d = fx * board_w / (coverage * w) * rng.uniform(0.78, 1.22)
        # 相机放在靶标法线方向（−z 侧），并按旋转把位置一起转过去
        cam_pos = center + rot.T @ np.array([0.0, 0.0, -d])
        tvec = -rot @ cam_pos
        rvec = _rot_to_vec(rot)
        proj = project_points(obj, rvec, tvec, k, dist)
        if (
            proj[:, 0].min() > 6
            and proj[:, 0].max() < w - 6
            and proj[:, 1].min() > 6
            and proj[:, 1].max() < h - 6
            and (proj[:, 0].max() - proj[:, 0].min()) > 0.25 * w
        ):
            poses.append((rvec, tvec))
    if len(poses) < n_views:
        raise RuntimeError("采样不到足够多的可见视角，请调小 max_tilt / coverage")
    return poses


def _rot_to_vec(rot: np.ndarray) -> np.ndarray:
    """内部用：旋转矩阵 → 旋转向量（与 ``calib.rot_to_rvec`` 同义，避免循环导入）。"""
    from projects.camera_calib.calib import rot_to_rvec

    return rot_to_rvec(rot)


def render_checkerboard(
    rows: int,
    cols: int,
    square: float,
    rvec: np.ndarray,
    tvec: np.ndarray,
    k: np.ndarray,
    dist: np.ndarray,
    image_size: tuple[int, int] = (480, 640),
    supersample: int = 3,
    dark: float = 0.12,
    bright: float = 0.88,
    background: float = 0.42,
    noise_sigma: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """按精确畸变模型渲染一张棋盘格照片（``float64``，取值 0~1）。

    Args:
        rows / cols / square: 靶标参数（内角点数与方格边长）。
        rvec / tvec: 靶标位姿，``X_cam = R X + t``。
        k / dist: 内参与 ``(k1, k2, p1, p2, k3)`` 畸变——渲染和标定用的是**同一个模型**。
        image_size: ``(H, W)``。
        supersample: 每像素子采样数，3 表示 3×3 抗锯齿。
        dark / bright: 黑白格的灰度。
        background: 靶标以外区域的灰度。
        noise_sigma: 叠加高斯噪声的标准差（灰度单位），0 表示不加。
        seed: 噪声种子。

    Returns:
        ``(H, W)`` 的 ``float64`` 图像，范围 0~1。
    """
    h, w = image_size
    ss = max(1, int(supersample))
    # 连续像素坐标：像素 i 覆盖 [i-0.5, i+0.5)，子采样点取在每个子像素中心
    sub = (np.arange(w * ss) + 0.5) / ss - 0.5
    sub_v = (np.arange(h * ss) + 0.5) / ss - 0.5
    grid_u, grid_v = np.meshgrid(sub, sub_v)
    pixels = np.stack([grid_u.ravel(), grid_v.ravel()], axis=1)

    # ① 带畸变像素 → 无畸变像素（牛顿法反解，广角/切向畸变下 15 次内到机器精度）
    ideal = undistort_points(pixels, k, dist, iterations=15)
    # ② 归一化光线
    xn = (ideal[:, 0] - k[0, 2]) / k[0, 0]
    yn = (ideal[:, 1] - k[1, 2]) / k[1, 1]
    dirs_cam = np.stack([xn, yn, np.ones_like(xn)], axis=1)

    # ③ 换到靶标坐标系：X_cam = R X + t ⇒ 方向 d_b = Rᵀ d_cam，相机中心 C = −Rᵀ t
    from projects.camera_calib.calib import rodrigues

    rot = rodrigues(rvec)
    dirs_b = dirs_cam @ rot                      # 等价于 rotᵀ @ d，这里按行向量右乘
    cam_center = -rot.T @ np.asarray(tvec, dtype=np.float64)

    # ④ 与平面 z = 0 求交
    denom = dirs_b[:, 2]
    s = np.divide(-cam_center[2], denom, out=np.full_like(denom, -1.0), where=np.abs(denom) > 1e-12)
    hit_x = cam_center[0] + s * dirs_b[:, 0]
    hit_y = cam_center[1] + s * dirs_b[:, 1]
    in_front = s > 0

    # ⑤ 落在哪个方格：奇偶决定黑白（内角点 cols×rows ⇒ 方格 (cols+1)×(rows+1)）
    cells_x = np.floor(hit_x / square)
    cells_y = np.floor(hit_y / square)
    on_board = (
        in_front
        & (cells_x >= 0)
        & (cells_x < cols + 1)
        & (cells_y >= 0)
        & (cells_y < rows + 1)
    )
    parity = (np.floor(cells_x) + np.floor(cells_y)) % 2
    values = np.where(on_board, np.where(parity == 0, dark, bright), background)

    # ⑥ 子采样平均 = 抗锯齿，再还原成像素网格
    image = values.reshape(h, ss, w, ss).mean(axis=(1, 3))

    if noise_sigma > 0:
        image = image + np.random.default_rng(seed).normal(0.0, noise_sigma, image.shape)
    return np.clip(image, 0.0, 1.0)


def make_dataset(
    n_views: int = 8,
    rows: int = 5,
    cols: int = 8,
    square: float = 0.025,
    k: np.ndarray | None = None,
    dist: np.ndarray | None = None,
    image_size: tuple[int, int] = (480, 640),
    seed: int = 7,
    supersample: int = 3,
    noise_sigma: float = 0.0,
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """一次生成整套标定数据：靶标点、各视角图像、角点真值、位姿。

    Returns:
        ``(object_points, images, image_points_true, poses)``：

        * ``object_points``：``(N, 3)``，所有视角共用；
        * ``images``：每个视角一张 ``(H, W)`` 浮点图；
        * ``image_points_true``：每个视角的 ``(N, 2)`` **精确投影**角点（真值）；
        * ``poses``：``[(rvec, tvec), ...]``。
    """
    k = np.array([[800.0, 0, 320.0], [0, 800.0, 240.0], [0, 0, 1.0]]) if k is None else np.asarray(k)
    dist = np.array([-0.25, 0.08]) if dist is None else np.asarray(dist)

    obj = checkerboard_object_points(rows, cols, square)
    poses = sample_poses(n_views, rows, cols, square, k, image_size, seed=seed, dist=dist)
    images = []
    corners = []
    for i, (rvec, tvec) in enumerate(poses):
        images.append(
            render_checkerboard(
                rows, cols, square, rvec, tvec, k, dist,
                image_size=image_size, supersample=supersample,
                noise_sigma=noise_sigma, seed=seed * 1000 + i,
            )
        )
        corners.append(project_points(obj, rvec, tvec, k, dist))
    return obj, images, corners, poses


def label_checkerboard(
    points: np.ndarray, rows: int, cols: int, tol: float = 0.35
) -> tuple[np.ndarray, np.ndarray]:
    """把检测到的角点排成 ``rows × cols`` 的网格，并给出每个点的网格标号。

    检测器只会给你一堆坐标，不告诉你"哪个点对应靶标的第几行第几列"。标号错了，
    同一个靶标点在两张图里被当成不同的三维点，标定直接崩。

    这里用的办法是**四极点 + 单应反查**：

    1. 透视变换保持直线和凸包，靶标的四个角落内角点必定是
       ``u+v`` / ``u−v`` 的极值点——先抓出这 4 个点；
    2. 拿"4 个网格角点 → 4 个图像极点"求单应 ``H``，它的逆把任意图像点映射回
       网格坐标；
    3. 四舍五入后若恰好构成 ``rows × cols`` 的一一覆盖，标号有效。

    **已知假设**（写在代码里而不是藏着）：靶标在图像中大致正立，即左上是
    ``(0, 0)``。棋盘格自身左右对称，标号有 4 重旋转 × 2 重镜像的歧义，OpenCV
    靠角点局部黑白极性（箭头/奇偶）来消歧。这里只处理"正立拍摄"这一最常见情形，
    并要求所有视角沿用同一套标号。

    Args:
        points: ``(N, 2)`` 检测到的角点。
        rows / cols: 内角点行列数。
        tol: 反查坐标到最近整数的最大允许距离（网格单位），判断是否"像网格"。

    Returns:
        ``(ordered, labels)``：``ordered`` 是 ``(rows*cols, 2)`` 按行优先排好的
        像素坐标，``labels`` 是每个点在原 ``points`` 中的下标。

    Raises:
        ValueError: 点数不等于 ``rows*cols``，或反查结果不构成完整网格
            （说明漏检/误检，或靶标方向与假设不符）。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape[0] != rows * cols:
        raise ValueError(f"角点数 {pts.shape[0]} 与网格 {rows}×{cols} 不一致（漏检或多检）")

    s = pts[:, 0] + pts[:, 1]
    d = pts[:, 0] - pts[:, 1]
    idx_corners = [int(np.argmin(s)), int(np.argmax(d)), int(np.argmax(s)), int(np.argmin(d))]
    if len(set(idx_corners)) != 4:
        raise ValueError("四极点重合，靶标可能严重退化或被裁剪")

    grid_corners = np.array(
        [[0, 0], [cols - 1, 0], [cols - 1, rows - 1], [0, rows - 1]], dtype=np.float64
    )
    # 单应求的是「图像 → 网格」，这样能直接把所有点映射到整数格点
    h_img2grid = homography_dlt(pts[idx_corners], grid_corners)
    homo = np.hstack([pts, np.ones((pts.shape[0], 1))])
    mapped = (h_img2grid @ homo.T).T
    mapped = mapped[:, :2] / mapped[:, 2:3]

    nearest = np.rint(mapped)
    residual = np.linalg.norm(mapped - nearest, axis=1).max()
    inside = (
        (nearest[:, 0] >= 0) & (nearest[:, 0] <= cols - 1)
        & (nearest[:, 1] >= 0) & (nearest[:, 1] <= rows - 1)
    )
    keys = nearest[:, 1] * cols + nearest[:, 0]  # 行优先 (u, v) → v·cols + u
    if not inside.all() or np.unique(keys).size != rows * cols or residual > tol:
        raise ValueError(
            f"反查网格失败（残差 {residual:.2f} 格，唯一格点 {np.unique(keys).size}/{rows * cols}）："
            "多半是漏检/误检，或靶标方向与“正立”假设不符"
        )

    order = np.argsort(keys)  # 与 checkerboard_object_points 的行优先顺序对齐
    ordered = pts[order]
    return ordered, order
