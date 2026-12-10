"""合成测试数据：两目标运动视频。"""

from __future__ import annotations

import numpy as np


def make_background(shape: tuple[int, int] = (120, 160)) -> np.ndarray:
    """静态背景：带轻微渐变与正弦起伏的灰面，模拟不均匀光照。

    单独抽出来是为了能算"背景建模误差"——有了真值背景，才能量化
    滑动平均留下的鬼影有多强。
    """
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    return 100.0 + 12.0 * (xx / w) + 6.0 * np.sin(yy / 14.0)


def make_sequence(
    n_frames: int = 60,
    shape: tuple[int, int] = (120, 160),
    box_size: int = 20,
    noise: float = 3.0,
    speed_a: float = 4.5,
    speed_b: float = 3.5,
    seed: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """合成"固定机位 + 两个匀速目标"的灰度视频。

    目标 A 从左向右、目标 B 从右向左（第 25 帧才进入画面），用来验证
    跟踪器能否给两个目标分配不同 ID、并且在新目标出现时新建轨迹。

    速度不能设得太慢：时间中位数背景要求"任一像素被目标遮挡的帧数少于一半"，
    否则中位数会把目标本身的灰度当成背景，建模结果里留下**鬼影**（实测目标
    每帧只走 2 像素时，60 帧序列会凭空多出一条重复轨迹）。

    Args:
        n_frames: 帧数。
        shape: 帧尺寸 ``(h, w)``。
        box_size: 目标边长（正方形）。
        noise: 高斯噪声标准差（模拟传感器噪声）。
        speed_a / speed_b: 两个目标每帧的位移（像素）。
        seed: 随机种子。

    Returns:
        ``(frames, gt_boxes)``：帧列表，以及每帧的真值框（``(N, 4)`` xyxy，
        目标未出现时为空数组）。
    """
    rng = np.random.default_rng(seed)
    h, w = shape

    # 静态背景（与真值背景一致，便于后续量化建模误差）
    background = make_background(shape)

    frames: list[np.ndarray] = []
    gt: list[np.ndarray] = []
    for t in range(n_frames):
        frame = background.copy()

        # 目标 A：从 x=5 出发，匀速右移
        ax = 5 + speed_a * t
        y_a = int(h * 0.30)
        frame[y_a : y_a + box_size, int(ax) : int(ax) + box_size] = 200.0

        # 目标 B：第 25 帧从右边界进入，匀速左移
        bx = w + 5 - speed_b * (t - 25)
        y_b = int(h * 0.62)
        if t >= 25 and bx > -box_size:
            frame[y_b : y_b + box_size, int(bx) : int(bx) + box_size] = 215.0

        frame = frame + rng.normal(0.0, noise, frame.shape)
        frames.append(np.clip(frame, 0, 255))

        # 真值框（只记完全在画面内的目标）
        boxes = []
        if ax >= 0 and ax + box_size <= w:
            boxes.append([ax, y_a, ax + box_size, y_a + box_size])
        if t >= 25 and bx >= 0 and bx + box_size <= w:
            boxes.append([bx, y_b, bx + box_size, y_b + box_size])
        gt.append(np.asarray(boxes, dtype=np.float64).reshape(-1, 4))

    return frames, gt
