"""cv-toolbox 使用示例：光照不均条件下的定位（阈值 / 模板匹配 / 圆检测）。

工业视觉里最常撞上的三个问题，正好对应三个算子：

1. **光照不均**——左边背光右边过曝，一个全局阈值必然一半过曝一半欠曝；
2. **目标定位**——已知模板，要在图里找它的位置，且不能受曝光变化影响；
3. **规则几何体测量**——圆孔 / 瓶盖 / 轴承，需要亚像素级的圆心与半径。

直接运行：``python examples/demo_measure.py``（需要 numpy）
"""

from __future__ import annotations

import os
import sys

# 直接以 `python examples/demo_measure.py` 运行时 sys.path[0] 是 examples/，
# 需要手动把项目根目录插到搜索路径最前面，否则 import algobox 会失败。
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Windows 控制台默认 cp936 / cp1252，直接打印中文会抛 UnicodeEncodeError。
# 显式重配为 UTF-8，本地 CMD 与 GitHub Actions 的 windows-latest 都能正常输出。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

from algobox.vision import (
    canny,
    hough_circles,
    local_mean_threshold,
    match_template,
    match_template_multiscale,
    otsu_threshold,
    sauvola_threshold,
    sobel_gradients,
)


def make_illuminated_part(shape: tuple[int, int] = (200, 320), seed: int = 0):
    """合成一张"背光不均的零件图"：亮度沿 x 方向线性变化。

    场景内容：

    * 背景：灰度 30 → 210 的线性渐变（模拟单侧光源）；
    * 两个亮斑（模拟反光点 / 缺陷），分别放在暗侧和亮侧——**同亮度、不同位置**，
      用来检验阈值方法是否真的只看局部对比而不是绝对灰度；
    * 一个圆形孔（用 Hough 圆检测）；
    * 一个方形标记（用模板匹配定位）。

    Returns:
        ``(image, info)``，``info`` 里带各处真值坐标。
    """
    rng = np.random.default_rng(seed)
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]

    image = 30.0 + 180.0 * (xx / (w - 1))  # 线性光照梯度

    # 两个 +55 的亮斑：一个在暗侧、一个在亮侧
    spots = [(60, 60), (250, 130)]
    for cx, cy in spots:
        dist = np.hypot(xx - cx, yy - cy)
        image += 55.0 * np.exp(-(dist**2) / (2 * 4.0**2))

    # 圆孔：圆心 (95, 150)、半径 22，边缘画成 1 像素宽的暗环（孔壁）。
    # 环画太宽（比如 3 像素）会让环带内的梯度方向左右各半，投票被平均到
    # 环两侧，圆心反而偏 1~2 像素——这是 Hough 圆的实际精度瓶颈之一。
    hole_cx, hole_cy, hole_r = 95, 150, 22
    dist = np.hypot(xx - hole_cx, yy - hole_cy)
    image[np.abs(dist - hole_r) < 1.0] -= 45.0

    # 方形标记：6×6 的棋盘格，中心 (240, 60)，供模板匹配定位
    box = np.zeros((16, 16))
    for i in range(4):
        for j in range(4):
            box[i * 4 : (i + 1) * 4, j * 4 : (j + 1) * 4] = 60.0 if (i + j) % 2 == 0 else -60.0
    mark_x, mark_y = 232, 52
    image[mark_y : mark_y + 16, mark_x : mark_x + 16] += box

    image += rng.normal(0.0, 2.5, image.shape)
    info = {
        "spots": spots,
        "hole": (hole_cx, hole_cy, hole_r),
        "mark": (mark_x, mark_y, 16, 16),
        "template": box,
    }
    return np.clip(image, 0, 255), info


def section(title: str) -> None:
    """打印分节标题。"""
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def main() -> None:
    image, info = make_illuminated_part()
    print(f"合成图尺寸 {image.shape}，灰度范围 {image.min():.0f}~{image.max():.0f}")
    print("光照：左暗右亮，灰度 30 → 210")

    # ------------------------------------------------------------------ #
    # 1. 全局阈值 vs 局部阈值
    # ------------------------------------------------------------------ #
    section("① 光照不均：全局 Otsu 为什么必然失效")
    t_global = otsu_threshold(image, return_original_scale=True)
    fg_global = image > t_global
    # 只看左右两半各自的前景比例，就能看出"偏科"
    left_ratio = fg_global[:, : image.shape[1] // 2].mean()
    right_ratio = fg_global[:, image.shape[1] // 2 :].mean()
    print(f"Otsu 阈值 = {t_global:.1f}")
    print(f"  左半（暗）前景占比 {left_ratio * 100:5.1f}%   右半（亮）{right_ratio * 100:5.1f}%")
    print("  → 右半整片背景都超过阈值，左半的弱目标反而被漏掉")

    section("② 局部阈值：只比邻域均值高多少，与绝对灰度无关")
    fg_mean = local_mean_threshold(image, size=25, c=18.0)
    print(f"local_mean(size=25, c=18) 前景像素 = {int(fg_mean.sum())}")
    for (cx, cy) in info["spots"]:
        print(f"  亮斑 ({cx},{cy}) 是否检出: {bool(fg_mean[cy, cx])}")
    print(f"  左/右半前景占比 {fg_mean[:, :160].mean() * 100:.2f}% / "
          f"{fg_mean[:, 160:].mean() * 100:.2f}%  ← 应该接近，说明不再偏科")

    # Sauvola 的 R 必须按对比度量级取：这里对比度约 55，取 R=30
    fg_sauvola = sauvola_threshold(image, size=25, k=0.2, r=30.0)
    print(f"sauvola(size=25, k=0.2, R=30) 前景像素 = {int(fg_sauvola.sum())}")
    hit = sum(bool(fg_sauvola[cy, cx]) for cx, cy in info["spots"])
    print(f"  两个亮斑命中 {hit}/2")

    # ------------------------------------------------------------------ #
    # 2. 模板匹配
    # ------------------------------------------------------------------ #
    section("③ 模板匹配：NCC 对曝光变化免疫")
    tpl = info["template"]
    mx, my, mw, mh = info["mark"]
    matches = match_template(image, tpl, threshold=0.6, max_peaks=3)
    print(f"真值位置 ({mx}, {my})，模板 {mw}×{mh}")
    for x1, y1, x2, y2, s in matches:
        print(f"  检出框 ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})  NCC={s:.4f}")

    # 整图乘 1.6 再加 25（模拟曝光变化），NCC 峰值应几乎不变
    exposed = np.clip(image * 1.6 + 25.0, 0, 255)
    match_exposed = match_template(exposed, tpl, threshold=0.6, max_peaks=1)
    print(f"曝光 ×1.6 +25 后最高 NCC = {match_exposed[0][4]:.4f}"
          f"（位置 {match_exposed[0][0]:.0f},{match_exposed[0][1]:.0f}）")
    print("  → 逐像素求差（SSD/SAD）在这里会直接失效，NCC 完全不变")

    # ------------------------------------------------------------------ #
    # 3. 多尺度
    # ------------------------------------------------------------------ #
    section("④ 多尺度：相机拉近后目标变大，单尺度就失效")
    # 单独造一张干净场景，只放一个 1.25 倍尺寸的标记。
    # 不能直接复用上图——那里原尺寸标记还在，单尺度会先命中它，对比就失去意义。
    from algobox.vision.matching import _resize_bilinear

    rng = np.random.default_rng(11)
    h, w = image.shape
    scaled_scene = 30.0 + 180.0 * (np.arange(w) / (w - 1))[None, :] * np.ones((h, 1))
    big = _resize_bilinear(np.repeat(np.repeat(tpl, 2, axis=0), 2, axis=1), (20, 20))
    scaled_scene[20:40, 20:40] = 150.0 + big
    scaled_scene += rng.normal(0.0, 2.5, scaled_scene.shape)

    single = match_template(scaled_scene, tpl, threshold=0.5, max_peaks=1)
    multi = match_template_multiscale(
        scaled_scene, tpl, scales=(1.0, 1.25), threshold=0.5, min_distance=10, max_peaks=1
    )
    print(f"真值：位置 (20, 20)，尺寸 20×20（模板 16×16 的 1.25 倍）")
    if single:
        print(f"单尺度(scale=1.0) 最高分 {single[0][4]:.3f} @ ({single[0][0]:.0f},{single[0][1]:.0f})"
              f"  ← 尺寸不匹配，分数被拉低")
    else:
        print("单尺度(scale=1.0) 无超过 0.5 的匹配  ← 尺寸不匹配，直接失效")
    if multi:
        x1, y1, x2, y2, s, sc = multi[0]
        print(f"多尺度最高分 {s:.3f} @ scale={sc:.2f} @ ({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f})")

    # ------------------------------------------------------------------ #
    # 4. Hough 圆
    # ------------------------------------------------------------------ #
    section("⑤ Hough 圆检测：用梯度方向把投票量从 180 次降到 2 次")
    # sobel_gradients 返回 (gx, gy, magnitude, direction)，圆心一定在边缘点的
    # 梯度（法线）方向上，所以把 gy / gx 传给圆检测，每个点只需投两票
    gx, gy, mag, _ = sobel_gradients(image)
    edges = mag > np.percentile(mag, 90.0)

    truth = info["hole"]
    circles = hough_circles(
        edges, r_min=14, r_max=30, threshold_ratio=0.45, max_circles=3
    )
    circles_grad = hough_circles(
        edges, r_min=14, r_max=30, threshold_ratio=0.45, max_circles=3, gradient=(gy, gx)
    )
    print(f"真值圆心/半径: ({truth[0]}, {truth[1]}) r={truth[2]}")
    print(f"全角度投票  (cx, cy, r, 票数): {circles}")
    print(f"梯度约束投票(cx, cy, r, 票数): {circles_grad}")

    if circles_grad:
        cx, cy, r, _ = circles_grad[0]
        err = np.hypot(cx - truth[0], cy - truth[1])
        print(f"  梯度模式圆心误差 {err:.1f} px，半径误差 {abs(r - truth[2])} px")
    if circles:
        cx, cy, r, _ = circles[0]
        err = np.hypot(cx - truth[0], cy - truth[1])
        print(f"  全角度模式圆心误差 {err:.1f} px，半径误差 {abs(r - truth[2])} px")
    print("  → 梯度模式每个点只投 2 票（全角度要投 180 票），快一到两个数量级；")
    print("    但它的法线方向会被背景自身的亮度梯度污染——本例背景有 0.56 灰度/像素")
    print("    的光照梯度，圆心因此偏了约 2 px。强光照梯度场景应先做高通抑背景，")
    print("    或退回全角度投票。")

    section("小结")
    print("· 光照不均时，全局阈值不可用，必须换成局部阈值；")
    print("· NCC 对增益/偏置不变，是工业定位的首选相似度；")
    print("· 目标尺度未知时用多尺度金字塔，别指望单一尺寸模板；")
    print("· 圆检测加梯度约束能快一到两个数量级，但精度受背景光照梯度影响，")
    print("  强梯度场景要先把背景高通掉，或退回全角度投票。")


if __name__ == "__main__":
    main()
