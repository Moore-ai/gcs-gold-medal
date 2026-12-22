"""色环、码垛的粗定标和精定标。"""
from collections import Counter, deque
from collections.abc import Iterator
from math import dist
import time

import cv2
import numpy as np

from . import config as cfg
from .detection import ColorVote, Point, Target, circle_candidates, circles, masks
from .hardware import FAILED, FrameSource, Sender, frames, resolution


def coarse_rings(frame) -> Iterator[Target]:
    """逐个检测窗口中的彩色环和无彩色同心环。

    Args:
        frame: 上摄像头的标清 BGR 图像。

    Yields:
        各环的圆心和颜色码，未检出颜色的同心环使用 0。
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    outer = cfg.JULY_COARSE[1]
    for x, y, _ in circle_candidates(gray, cfg.JULY_COARSE, cfg.RING_HOUGH, cfg.JULY_WINDOW):
        # 每隔 1 度沿半径取样，跳过中心数字，预留圆心偏差和亮度比较所需的边界。
        polar = cv2.warpPolar(frame, (outer + 6, 360), (x, y), outer + 6,
                              cv2.INTER_LINEAR | cv2.WARP_FILL_OUTLIERS)
        band = polar[:, outer * 2 // 5:]
        # 以覆盖的角度判断颜色，避免局部彩色干扰。细环线不做腐蚀。
        colors = masks(band, cfg.JULY_RING, morph=((0, 0),) * 3)
        coverage = {code: np.mean(np.count_nonzero(mask, axis=1) >= 2)
                    for code, mask in colors.items()}
        color = max(coverage, key=coverage.__getitem__)
        if coverage[color] >= cfg.COARSE_COLOR_COVERAGE:
            yield Target((x, y), color)
            continue
        # 相邻十条射线取均值，抑制暗部噪点，同时保留径向细线。
        values = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        rays = values.reshape(36, 10, -1).mean(axis=1)
        sides = np.minimum(rays[:, :-4], rays[:, 4:])
        dark = sides - rays[:, 2:-2] >= cfg.COARSE_RING_CONTRAST
        # 连续的暗像素只计一次，避免把单个粗圆边缘当成多圈。
        lines = np.count_nonzero(dark[:, 1:] & ~dark[:, :-1], axis=1)
        if np.mean(lines >= 3) >= cfg.COARSE_RING_COVERAGE:
            yield Target((x, y), "0")


class CoarseTracker:
    """累计各颜色的检测次数，用近期同色圆心估算位置。

    Attributes:
        required: 确认位置所需的稳定计数。
        counts: 各颜色的累计出现次数。
        points: 按颜色保存的近期圆心队列。
        history: 用于检查位移的近期位置。
        confirmed: 最近一次确认的主色和平均位置。
        stable: 当前稳定计数。
    """

    def __init__(self, required: int):
        """初始化颜色统计和位置滑动窗口。

        Args:
            required: 输出粗定标结果所需的稳定计数。
        """
        self.required = required
        self.counts: Counter[str] = Counter()
        self.points: dict[str, deque[Point]] = {
            k: deque(maxlen=cfg.AVERAGE_WINDOW) for k in "1230"
        }
        self.history: deque[Point] = deque(maxlen=cfg.POSITION_WINDOW)
        self.confirmed: Target | None = None
        self.stable = 0

    def average(self, code: str) -> Target:
        """计算指定颜色近期圆心的平均位置。

        Args:
            code: 至少已有一个位置样本的颜色码。

        Returns:
            横纵坐标分别向下取整后的平均圆心及其颜色。
        """
        points = self.points[code]
        x = sum(p[0] for p in points) // len(points)
        y = sum(p[1] for p in points) // len(points)
        return Target((x, y), code)

    def update(self, target: Target, frame_index: int) -> Target | None:
        """更新主色统计，并检查近期圆心的位移。

        Args:
            target: 当前帧选中的目标。
            frame_index: 从 1 开始的采集帧序号，包含没有检测到目标的帧。

        Returns:
            达到稳定要求的主色目标，尚未稳定时返回 None。
        """
        self.counts[target.color] += 1
        self.points[target.color].append(target.center)
        for code in self.points:
            if (self.counts[code] >= cfg.COARSE_COLORS
                    and len(self.points[code]) >= cfg.MIN_SAMPLES
                    and self.counts[code]/frame_index >= cfg.COARSE_CONFIDENCE):
                self.confirmed = self.average(code)
                break
        if not self.confirmed:
            return None
        point = target if target.color == self.confirmed.color else self.confirmed
        self.history.append(point.center)
        if len(self.history) >= cfg.MIN_SAMPLES:
            still = all(dist(a, b) < cfg.RING_MOVE
                        for a, b in zip(self.history, list(self.history)[1:]))
            self.stable = max(0, self.stable + (1 if still else -1))
        return self.confirmed if self.stable >= self.required else None

    def fallback(self) -> str:
        """生成粗定标超时后的串口载荷。

        Returns:
            优先返回已确认主色的平均位置载荷，其次采用出现最多的颜色，无样本时返回失败码。
        """
        if not self.counts:
            return FAILED
        code = self.confirmed.color if self.confirmed else max(self.points, key=self.counts.__getitem__)
        return self.average(code).payload()


def july_align(link: Sender, cap: FrameSource, *, stack: bool, fine: bool, preview=None) -> None:
    """定位色环或码垛并发送结果。粗定标超时采用已有样本，精定标超时发送失败码。

    Args:
        link: 用于发送定标结果的串口连接。
        cap: 由控制器管理的上摄像头。
        stack: 为 True 时定位码垛，为 False 时定位色环。
        fine: 为 True 时执行精定标，为 False 时执行粗定标。
        preview: 可选的调试画面回调。
    """
    resolution(cap, cfg.HD if fine and not stack else cfg.SD)
    if stack:
        window = cfg.STACK_FINE_WINDOW if fine else cfg.STACK_WINDOW
        radius = cfg.JULY_STACK
    else:
        window = cfg.JULY_FINE_WINDOW if fine else cfg.JULY_WINDOW
        radius = cfg.JULY_FINE if fine else cfg.JULY_COARSE
    required = cfg.FINE_STABLE[int(stack)]
    vote = ColorVote(cfg.RING_MOVE, required, required, cfg.FINE_CONFIDENCE)
    tracker = CoarseTracker(cfg.COARSE_STABLE[int(stack)])
    previous: Point | None = None
    deadline = time.monotonic() + cfg.JULY_TIMEOUT
    start_index = 0
    for index, frame in enumerate(frames(cap), 1):
        rings = ()
        if not stack and not fine:
            rings = tuple(coarse_rings(frame))
            # 串口每次只能发送一个圆心。优先保持跟踪，切换目标时清空旧样本。
            anchor = previous or (window[0], window[1])
            chosen = min(rings, key=lambda ring: dist(ring.center, anchor), default=None)
            if chosen and previous and dist(chosen.center, previous) > cfg.JULY_COARSE[0]:
                tracker = CoarseTracker(cfg.COARSE_STABLE[0])
                start_index = index - 1
                chosen = min(rings, key=lambda ring: dist(ring.center, window[:2]))
            if chosen:
                previous = chosen.center
            targets = (chosen,) if chosen else ()
        else:
            targets = circles(frame, radius, cfg.JULY_RING, window=window,
                              hough=cfg.RING_HOUGH, scale=cfg.RING_SCALE, require_color=True)
        result = target = None
        for target in targets:
            result = vote.update(target) if fine else tracker.update(target, index - start_index)
            if result or not fine:
                break
        if preview:
            cx, cy, dx, up, down = window
            progress = (f"stable {vote.count}/{required}  votes {dict(vote.colors)}" if fine else
                        f"stable {tracker.stable}/{tracker.required}  hits {dict(tracker.counts)}")
            preview(frame, f"{progress}  {deadline-time.monotonic():.1f}s",
                    roi=(cx-dx, cy-up, dx*2, up+down), target=target, radius=radius,
                    confirmed=result if fine else tracker.confirmed, rings=rings)
        if result:
            link.send(result.payload())
            return
        if time.monotonic() >= deadline:
            link.send(FAILED if fine else tracker.fallback())
            return
        time.sleep(cfg.RING_DELAY if fine else cfg.COARSE_DELAY)
