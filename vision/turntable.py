"""初赛版转盘换色、抓取顺序和到位确认。"""
import time
import cv2

from . import config as cfg
from .detection import ColorVote, ROI, Stability, circles, crop, masks
from .hardware import READY, FrameSource, Link, Sender, camera, frames


def observe(link: Sender, cap: FrameSource, *, first: bool, preview=None) -> str | None:
    """等待物块位置和颜色稳定，识别首块时同时发送坐标及颜色。

    Args:
        link: 用于上报首个物块的串口连接。
        cap: 已打开的上摄像头。
        first: 为 True 时检测首块，否则检测下一块。

    Returns:
        确认的颜色码，读帧提前结束时返回 None。
    """
    roi = cfg.TURN_ROI if first else cfg.NEXT_ROI
    vote = ColorVote(cfg.TURN_MOVE, cfg.TURN_FRAMES[0 if first else 1],
                     cfg.TURN_COLORS, cfg.TURN_CONFIDENCE)
    for frame in frames(cap):
        target = next(circles(frame, cfg.TURN_RADIUS, cfg.COLORS[:3], roi=roi), None)
        result = vote.update(target) if target else None
        if preview:
            preview(frame, f"stable {vote.count}/{vote.frames}  votes {dict(vote.colors)}",
                    roi=roi, target=target, radius=cfg.TURN_RADIUS)
        if result:
            if first:
                link.send(result.payload())
            return result.color
    return None


def scan_color(cap: FrameSource, roi: ROI, preview=None) -> str:
    """持续尝试读取一帧图像，比较指定区域内三色的像素数。

    Args:
        cap: 已打开的上摄像头。
        roi: 扫描区域的左上角坐标及宽高（像素）。

    Returns:
        红或绿严格占优时返回对应颜色码，其余情况返回蓝色码 3。
    """
    while True:
        ok, frame = cap.read()
        if ok:
            color, counts = region_color(frame, roi)
            if preview:
                preview(frame, f"RGB {counts}  color {color}", roi=roi)
            return color
        if preview:
            raise OSError("无法读取转盘画面")
        time.sleep(cfg.POLL_INTERVAL)


def region_color(frame, roi: ROI):
    """统计转盘区域内的红、绿、蓝像素并返回物料编号。

    Args:
        frame: 原始 BGR 图像。
        roi: 扫描区域的左上角坐标及宽高（像素）。

    Returns:
        颜色码和按红、绿、蓝排列的像素数，票数并列时沿用蓝色。
    """
    colors = masks(crop(frame, roi), cfg.COLORS[:3], cfg.SCAN_MORPH)
    red, green, blue = counts = tuple(cv2.countNonZero(colors[k]) for k in cfg.RGB_CODES)
    red_code, green_code, blue_code = cfg.RGB_CODES
    if red > max(green, blue):
        return red_code, counts
    if green > max(red, blue):
        return green_code, counts
    return blue_code, counts


def positions(first: str, left: str, right: str, order: str) -> str | None:
    """根据首块颜色和左右区域颜色推断转向，计算每次抓取的位置。

    Args:
        first: 首个物块的颜色码。
        left: 左侧扫描区域的颜色码。
        right: 右侧扫描区域的颜色码。
        order: 本圈三个目标的颜色顺序，应为 143 的排列。

    Returns:
        按抓取顺序排列的三位位置编码，无法确定布局或顺序无效时返回 None。
    """
    remaining = set(cfg.RGB_CODES) - {left, right}
    if len(remaining) != 1 or set(order) != set(cfg.RGB_CODES):
        return None
    bottom = remaining.pop()
    layouts = [bottom+right+left, right+left+bottom, left+bottom+right]
    if left != first:
        layouts[1], layouts[2] = layouts[2], layouts[1]
    return "".join(str(layout.index(code)+1) for layout, code in zip(layouts, order))


def plan(link: Sender, cap: FrameSource, first: str, order: str, *, preview=None) -> str | None:
    """等待转盘换色，扫描两侧物块并向下位机发送抓取方案。

    Args:
        link: 发送位置编码及固定后缀的串口连接。
        cap: 已打开的上摄像头。
        first: 本圈首个物块的颜色码。
        order: 任务码中本圈的三位颜色顺序。

    Returns:
        三次抓取的位置编码，观察中断或扫描重试耗尽时返回 None。
    """
    while True:
        color = observe(link, cap, first=False, preview=preview)
        if color is None:
            return None
        if color != first:
            break
        time.sleep(cfg.TURN_RETRY)
    for attempt in range(cfg.SCAN_ATTEMPTS):
        if attempt:
            time.sleep(cfg.SCAN_RETRY)
        left = scan_color(cap, cfg.LEFT_ROI, preview)
        time.sleep(cfg.SCAN_DELAY)
        right = scan_color(cap, cfg.RIGHT_ROI, preview)
        result = positions(first, left, right, order)
        if result:
            link.send(result + "456789")
            return result
    print("无法确定三色顺序")
    return None


def confirm(link: Link, position: str, color: str) -> None:
    """复核指定位置的物块，颜色匹配且位置稳定后发送就绪帧。

    Args:
        link: 用于发送就绪帧的串口连接。
        position: 抓取方案中的位置码，取字符串 1、2 或 3。
        color: 本次抓取期望的颜色码。

    Raises:
        OSError: 无法打开上摄像头。
    """
    with camera() as cap:
        confirm_frames(link, cap, position, color)


def confirm_frames(link: Sender, cap: FrameSource, position: str, color: str, preview=None) -> None:
    roi = cfg.GRIP_ROIS[cfg.GRIP_INDEX[int(position)-1]]
    stable = Stability(*cfg.GRIP_STABLE, reset=1)
    for frame in frames(cap):
        target = next(circles(frame, cfg.TURN_RADIUS, cfg.COLORS[:3], roi=roi), None)
        ready = target and target.color == color and stable.update(target.center)
        if preview:
            preview(frame, f"position {position}  want {color}  stable {stable.count}/{stable.frames}",
                    roi=roi, target=target, radius=cfg.TURN_RADIUS)
        if ready:
            link.send(READY)
            return
