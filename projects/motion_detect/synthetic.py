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


def make_occlusion_sequence(
    n_frames: int = 40,
    shape: tuple[int, int] = (120, 160),
    box_size: int = 20,
    noise: float = 2.0,
    speed: float = 5.0,
    occl_start: int = 12,
    occl_len: int = 5,
    seed: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """合成"单目标匀速运动、中途被完全遮挡数帧"的视频。

    这是专门为**区分 IoU 跟踪器与 SORT** 设计的场景。关键参数是
    ``speed × occl_len``（遮挡期间目标总共走了多远）：

    * 若总位移小于目标尺寸，遮挡结束后目标仍与"遮挡前的旧框"重叠，纯 IoU
      跟踪器靠旧框也能接上，看不出差别；
    * 一旦总位移超过目标尺寸（默认 5 px/帧 × 5 帧 = 25 px > 20 px 的框），
      旧框与新位置 **IoU 归零**，IoU 跟踪器必然匹配失败、分配新 ID；
      而 SORT 用卡尔曼预测出的位置去接，IoU 仍然很高，ID 保持不变。

    遮挡的实现方式：遮挡期间**不把目标画进画面**（真值里依然记录它的位置）。
    这等价于目标被前景物体完全挡住——检测器看不到它，但它确实还在那里运动。
    因此这段时间内的漏检是**数据固有的**，不是检测器的锅，正好用来考察跟踪器
    的运动外推能力。

    Args:
        n_frames: 帧数。
        shape: 帧尺寸 ``(h, w)``。
        box_size: 目标边长。
        noise: 高斯噪声标准差。
        speed: 目标每帧右移的像素数。
        occl_start: 开始被遮挡的帧号。
        occl_len: 连续遮挡的帧数。
        seed: 随机种子。

    Returns:
        ``(frames, gt_boxes, gt_ids)``：帧列表、每帧真值框、每帧真值对应的
        **固定目标编号**（单目标场景恒为 ``[0]``，供 ID switch 统计使用）。
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    background = make_background(shape)
    y = int(h * 0.42)
    occl_end = occl_start + occl_len

    frames: list[np.ndarray] = []
    gt: list[np.ndarray] = []
    gt_ids: list[np.ndarray] = []

    for t in range(n_frames):
        frame = background.copy()
        x = 8 + speed * t
        visible = not (occl_start <= t < occl_end)

        if visible:
            x0 = int(round(x))
            frame[y : y + box_size, x0 : x0 + box_size] = 205.0

        frame = frame + rng.normal(0.0, noise, frame.shape)
        frames.append(np.clip(frame, 0, 255))

        # 真值始终记录目标（即使这一帧看不见）
        inside = 0 <= x and x + box_size <= w
        if inside:
            gt.append(np.asarray([[x, y, x + box_size, y + box_size]], dtype=np.float64))
            gt_ids.append(np.asarray([0], dtype=np.int64))
        else:
            gt.append(np.zeros((0, 4), dtype=np.float64))
            gt_ids.append(np.zeros((0,), dtype=np.int64))

    return frames, gt, gt_ids
