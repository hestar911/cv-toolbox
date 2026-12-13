"""合成场景：目标在遮挡期间**减速但仍在移动**，两个位置线索同时失效。

为什么必须这样设计（这是场景的第三次迭代，前两版都被实测否掉了）：

1. 目标**匀速**穿遮挡 → 卡尔曼外推准确，SORT 已能保住 ID（见 ``demo_sort``），
   这个场景证明不了外观特征有什么用。
2. 目标在遮挡期间**完全停下** → 卡尔曼飘出去 56 px，SORT 断轨；但朴素的
   IoU 跟踪器（不预测、框原地不动）反而"猜中"了停下的位置，ID 也没断。
   结果是"位置线索全丢"，却会让人误以为外观特征是给 SORT 擦屁股。
3. 目标在遮挡期间**减速到 2 px/帧**（人在障碍物后面放慢脚步）→
   旧框落后 23×2 ≈ 46 px、卡尔曼超前 23×4 ≈ 92 px，两者与真值的 IoU 都是 0，
   此时唯一还能用的线索就是"它长什么样"。本场景采用第 3 种。

场景参数（图像 240×400，80 帧）：
    * 红 A：y≈60、44×44，4 px/帧右移；进遮挡条后降到 **2 px/帧** 走 14 帧，
      再恢复 4 px/帧；
    * 灰色遮挡条：x∈[130, 240]、y∈[0, 130]，只挡 A 那一行；
    * 橙 B：y≈150，从 x=380 左移 4 px/帧，全程可见。颜色刻意靠近红（距离 0.54），
      用来检验"外观阈值放宽后会不会把 B 的检测拿去续 A 的轨迹"。
    A 整框落在遮挡条内的 23 帧**不给检测**（模拟检测器失败，而非跟踪算法漏检）。

真值编号固定（A=1、B=2），ID 跳变可直接由 ``evaluate_tracking`` 统计。
"""

from __future__ import annotations

import numpy as np

__all__ = ["make_slowdown_clip", "SCENE"]

# 场景常量集中放这里：demo、测试共用同一套数字，避免两处各自漂移
SCENE = {
    "image_size": (240, 400),
    "frames": 80,
    "box_size": 44,
    "fast_speed": 4.0,        # 遮挡外的速度
    "slow_speed": 2.0,        # 遮挡内的速度（关键：既不等于 0，也不等于原速）
    "slow_frames": 14,
    "red_y": 60,
    "other_y": 150,
    "red_start_x": 30,
    "other_start_x": 380,
    "bar": (130.0, 0.0, 240.0, 130.0),   # x1, y1, x2, y2
    "jitter": 1.5,
    # 环境光：贴地薄雾把右侧像素整体提亮。它同时改变 V 和 S，于是"同一个目标
    # 走到画面右侧"也会让外观特征漂移若干，阈值才真正被考验。
    "haze": (0.02, 0.12),
}


def _draw_rect(
    image: np.ndarray,
    box: np.ndarray,
    color: tuple[float, float, float],
    split_color: tuple[float, float, float] | None = None,
) -> None:
    """填一个 xyxy 矩形。给 ``split_color`` 时左右各一半，制造一点内部纹理。

    纯色块的直方图是单 bin 的尖峰，任何两个"同色"目标距离都是 0，阈值扫不出
    差别。左右两半色差能让特征带上"比例"，也让同一目标在不同光照下有非零距离。
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return
    if split_color is None:
        image[y1:y2, x1:x2] = color
        return
    mid = x1 + (x2 - x1) // 2
    image[y1:y2, x1:mid] = color
    image[y1:y2, mid:x2] = split_color


def _red_track(n_frames: int, cfg: dict) -> list[float]:
    """红 A 的逐帧左上角 x：先 4 px/帧，进遮挡条后 2 px/帧走 14 帧，再回 4 px/帧。"""
    bar_x1 = cfg["bar"][0]
    x = cfg["red_start_x"]
    slow_left = cfg["slow_frames"]
    xs: list[float] = []
    for _t in range(n_frames):
        xs.append(x)
        if x < bar_x1:
            x += cfg["fast_speed"]            # 还没进遮挡区
        elif slow_left > 0:
            x += cfg["slow_speed"]            # 遮挡期间减速（人放慢脚步）
            slow_left -= 1
        else:
            x += cfg["fast_speed"]            # 出来后恢复
    return xs


def make_slowdown_clip(
    seed: int = 7,
    jitter: float | None = None,
    noise: float = 0.02,
) -> dict:
    """生成序列：RGB 帧 + 真值框/编号 + 检测框（含抖动、遮挡帧缺失）。

    Args:
        seed: 抖动与噪声的随机种子，保证结果可复现。
        jitter: 检测框抖动标准差（像素）。默认取 ``SCENE["jitter"]``；
            传 0 可用于验证"无抖动时位置线索本身够不够"。
        noise: 帧上叠加的高斯噪声标准差（灰度 0~1 尺度）。

    Returns:
        字典，含 ``frames``／``gt_boxes``／``gt_ids``（逐帧真值）、
        ``detections``（逐帧检测，遮挡帧比真值少一个）、``hidden``
        （逐帧 A 是否处于完全遮挡，布尔数组）。
    """
    cfg = SCENE
    h, w = cfg["image_size"]
    n_frames = cfg["frames"]
    side = cfg["box_size"]
    jit = cfg["jitter"] if jitter is None else float(jitter)
    rng = np.random.default_rng(seed)

    red_x = _red_track(n_frames, cfg)
    other_x = [cfg["other_start_x"] - cfg["fast_speed"] * t for t in range(n_frames)]

    # 背景：低饱和渐变 + 轻微噪声（灰背景不带色相，不污染外观特征）
    grad = np.linspace(0.55, 0.68, w)[None, :].repeat(h, axis=0)
    base = np.stack([grad * 0.98, grad, grad * 0.96], axis=-1)
    haze_lo, haze_hi = cfg["haze"]
    haze = np.linspace(haze_lo, haze_hi, w)[None, :, None]

    frames, gt_boxes, gt_ids, dets, hidden = [], [], [], [], []
    bar = cfg["bar"]
    for t in range(n_frames):
        image = base + rng.normal(0.0, noise, base.shape) + haze
        image = np.clip(image, 0.0, 1.0)

        red_box = np.array([red_x[t], cfg["red_y"], red_x[t] + side,
                            cfg["red_y"] + side], dtype=np.float64)
        other_box = np.array([other_x[t], cfg["other_y"], other_x[t] + side,
                              cfg["other_y"] + side], dtype=np.float64)

        _draw_rect(image, red_box, (0.86, 0.10, 0.10), (0.72, 0.22, 0.16))
        _draw_rect(image, other_box, (0.86, 0.44, 0.16), (0.74, 0.50, 0.22))
        _draw_rect(image, np.array(bar, dtype=np.float64), (0.45, 0.45, 0.45))

        # A 是否被完全挡住：整框落在遮挡条内
        fully_hidden = bool(
            red_box[0] >= bar[0] and red_box[2] <= bar[2]
            and red_box[1] >= bar[1] and red_box[3] <= bar[3]
        )

        frame_gt, frame_ids, frame_det = [], [], []
        for box, gid, is_red in ((other_box, 2, False), (red_box, 1, True)):
            frame_gt.append(box)
            frame_ids.append(gid)
            if is_red and fully_hidden:
                continue                       # 检测器在完全遮挡时漏检
            frame_det.append(box + rng.normal(0.0, jit, 2).repeat(2))

        frames.append(image)
        gt_boxes.append(np.stack(frame_gt))
        gt_ids.append(np.array(frame_ids, dtype=np.int64))
        dets.append(np.stack(frame_det) if frame_det else np.zeros((0, 4)))
        hidden.append(fully_hidden)

    return {
        "frames": frames,
        "gt_boxes": gt_boxes,
        "gt_ids": gt_ids,
        "detections": dets,
        "hidden": np.array(hidden, dtype=bool),
    }
