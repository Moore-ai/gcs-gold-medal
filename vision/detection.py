"""单帧颜色分割、霍夫圆检测与跨帧稳定性判断。"""
from collections import Counter
from collections.abc import Iterator
from math import dist
from typing import NamedTuple

import cv2
import numpy as np

from . import config as cfg

Point = tuple[int, int]
ROI = tuple[int, int, int, int]


class Target(NamedTuple):
    """保存识别目标的全图位置与颜色。

    Attributes:
        center: 以图像左上角为原点的圆心坐标 (x, y)，单位为像素。
        color: 颜色码，1、2、3 代表红、绿、蓝，码垛另用 4、5、6 表示浅蓝、黄、黑，无彩色同心环用 0。
    """

    center: Point
    color: str

    def payload(self) -> str:
        """将目标位置和末位编号编码为串口载荷。

        Returns:
            依次拼接的横坐标、纵坐标和末位编号，两个坐标分别在左侧补零至四位。
        """
        x, y = self.center
        return f"{x:04}{y:04}{self.color}"


def crop(frame, roi: ROI):
    """按矩形区域裁剪图像。

    Args:
        frame: 原始图像。
        roi: 左上角横坐标、纵坐标、宽和高，单位为像素。

    Returns:
        原图对应区域的数组视图。
    """
    x, y, w, h = roi
    return frame[y:y+h, x:x+w]


def masks(image, palette: cfg.Palette, morph=cfg.STACK_MORPH, size=cfg.KERNEL):
    """按 HSV 区间分割各颜色，并依次腐蚀和膨胀。

    Args:
        image: 待分割的 BGR 图像。
        palette: 各颜色的 HSV 阈值。
        morph: 按颜色码排列的腐蚀和膨胀次数对。
        size: 方形形态学核的边长（像素）。

    Returns:
        从颜色码到单通道二值掩膜的映射。
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((size, size), np.uint8)
    result: dict[str, cv2.typing.MatLike] = {}
    for index, bounds in enumerate(palette):
        if bounds is None:
            continue
        ranges = palette.red if index == 0 else (bounds,)
        erode, dilate = morph[index]
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in ranges:
            # 保留旧调色板的多段红色，同时允许任意单段跨过色相零点。
            if lower[0] > upper[0]:
                high = cv2.inRange(hsv, lower, (179, *upper[1:]))
                low = cv2.inRange(hsv, (0, *lower[1:]), upper)
                part = cv2.bitwise_or(high, low)
            else:
                part = cv2.inRange(hsv, lower, upper)
            mask = cv2.bitwise_or(mask, part)
        mask = cv2.erode(mask, kernel, iterations=erode)
        result[str(index+1)] = cv2.dilate(mask, kernel, iterations=dilate)
    return result


def circle_candidates(gray, radius: Point, hough: cfg.Hough,
                      window: tuple[int, int, int, int, int] | None) -> Iterator[tuple[int, int, int]]:
    """按半径及圆心窗口筛选霍夫圆。

    Args:
        gray: 单通道灰度图。
        radius: 最小和最大半径（像素）。
        hough: 高斯滤波与霍夫圆检测参数。
        window: 圆心窗口的中心横纵坐标、半宽、上距和下距，None 表示不限。

    Yields:
        灰度图内的圆心横纵坐标和半径。
    """
    blur = cv2.GaussianBlur(gray, (hough.blur, hough.blur), hough.sigma)
    found = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, hough.dp, hough.distance,
        param1=hough.edge, param2=hough.votes, minRadius=radius[0], maxRadius=radius[1],
    )
    if found is None:
        return
    for circle in np.rint(found[0]):
        x, y, r = map(int, circle)
        if window:
            cx, cy, half_width, up, down = window
            if abs(x-cx) > half_width or not cy-up <= y <= cy+down:
                continue
        x = min(max(x, 0), gray.shape[1]-1)
        y = min(max(y, 0), gray.shape[0]-1)
        yield x, y, r


def disk_color(colors, center: Point, radius: int) -> str | None:
    """比较圆内各色覆盖面积，供识别和调试共用。

    Args:
        colors: 按颜色码排列的二值掩膜。
        center: 取色圆心。
        radius: 取色半径。

    Returns:
        面积最大者的颜色码，无匹配时返回 None。
    """
    disk = np.zeros_like(next(iter(colors.values())))
    cv2.circle(disk, center, radius, (255,), -1)
    areas = {k: cv2.countNonZero(cv2.bitwise_and(v, disk)) for k, v in colors.items()}
    color = max(areas, key=areas.__getitem__)
    return color if areas[color] else None


def circles(frame, radius: Point, palette: cfg.Palette, *, roi: ROI | None = None,
            window: tuple[int, int, int, int, int] | None = None,
            hough: cfg.Hough = cfg.BLOCK_HOUGH, morph=cfg.STACK_MORPH,
            scale=1.0, require_color=False) -> Iterator[Target]:
    """检测圆形目标，根据圆内各颜色的覆盖面积判定主色。

    Args:
        frame: 原始 BGR 图像。
        radius: 最小和最大检测半径（像素）。
        palette: 颜色分割使用的 HSV 阈值。
        roi: 检测前裁剪的矩形区域，省略时处理全图。
        window: 在检测图像内筛选圆心的窗口，依次为中心 x、中心 y、半宽、上距和下距。
        hough: 高斯滤波与霍夫圆检测参数。
        morph: 各颜色的腐蚀和膨胀次数。
        scale: 取色圆半径相对检测半径的倍率。
        require_color: 为 True 时跳过取色区域内没有任何匹配颜色的圆。

    Yields:
        通过筛选的目标，圆心已换算为原图像素坐标。
    """
    image = crop(frame, roi) if roi else frame
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    colors = None
    for x, y, r in circle_candidates(gray, radius, hough, window):
        if colors is None:
            colors = masks(image, palette, morph)
        color = disk_color(colors, (x, y), int(scale*r))
        if color is None:
            if require_color:
                continue
            color = "1"
        center = (x+roi[0], y+roi[1]) if roi else (x, y)
        yield Target(center, color)


class Stability:
    """根据相邻两次检测的位移统计稳定次数。

    Attributes:
        move: 触发重置的位移阈值（像素）。
        frames: 判定稳定所需的计数。
        reset: 跳变后的起始计数。
        last: 上一次检测的位置，初始为 None。
        count: 当前稳定计数。
    """

    def __init__(self, move: int, frames: int, reset=0):
        """初始化位移判定器。

        Args:
            move: 相邻位置的距离达到该值时重置计数（像素）。
            frames: 稳定计数的达标值。
            reset: 位置跳变后赋给计数器的值。
        """
        self.move = move
        self.frames = frames
        self.reset = reset
        self.last: Point | None = None
        self.count = 0

    def update(self, point: Point) -> bool:
        """用新位置更新稳定计数。

        Args:
            point: 本次检测的像素坐标 (x, y)。

        Returns:
            稳定计数是否达到要求。
        """
        if self.last is None or dist(self.last, point) < self.move:
            self.count += 1
        else:
            self.count = self.reset
        self.last = point
        return self.count >= self.frames


class ColorVote:
    """以首个圆心为参考，在位置稳定期间统计主色。

    Attributes:
        move: 触发重新投票的位移阈值（像素）。
        frames: 所需的位置稳定次数。
        samples: 判定主色所需的最少票数。
        confidence: 主色所需的最低票数占比。
        first: 当前投票周期的参考圆心。
        count: 当前周期的位置计数。
        colors: 各颜色的累计票数。
        confirmed: 当前周期最近一次确认的颜色码，尚未确认时为 None。
    """

    def __init__(self, move: int, frames: int, samples: int, confidence: float):
        """设置位置和颜色的确认条件。

        Args:
            move: 相对参考圆心的位移阈值（像素）。
            frames: 位置稳定所需的检测次数。
            samples: 开始判断主色前所需的总票数。
            confidence: 确认主色所需的最低占比，取值为 0 到 1。
        """
        self.move = move
        self.frames = frames
        self.samples = samples
        self.confidence = confidence
        self.first: Point | None = None
        self.count = 0
        self.colors: Counter[str] = Counter()
        self.confirmed: str | None = None

    def update(self, target: Target) -> Target | None:
        """记录一次检测，位移达到阈值时清空投票并更新参考圆心。

        Args:
            target: 本次检测到的圆心与颜色。

        Returns:
            位置稳定且已有确认颜色时返回当前圆心与确认颜色，否则返回 None。
        """
        if self.first is None:
            self.first = target.center
        self.count += 1
        self.colors[target.color] += 1
        if dist(self.first, target.center) >= self.move:
            self.first = target.center
            self.count = 1
            self.colors.clear()
            self.confirmed = None
        total = sum(self.colors.values())
        if total >= self.samples:
            color, votes = self.colors.most_common(1)[0]
            if votes / total >= self.confidence:
                self.confirmed = color
        if self.count >= self.frames and self.confirmed:
            return Target(target.center, self.confirmed)
        return None
