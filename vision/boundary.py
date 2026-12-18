"""按线段长度加权估计边界角度。"""
import math
import time

import cv2
import numpy as np

from . import config as cfg
from .hardware import FAILED, Link, resolution


def angle(frame) -> float | None:
    """按线段长度加权计算边界方向。

    Args:
        frame: BGR 格式的摄像头图像。

    Returns:
        图像坐标系中的角度（度），水平向右为零。无有效线段时返回 None。
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    top, bottom, left, right = cfg.LINE_ROI
    roi = gray[int(h*top):int(h*bottom), int(w*left):int(w*right)]
    blurred = cv2.GaussianBlur(roi, (cfg.LINE_BLUR, cfg.LINE_BLUR), 0)
    edges = cv2.Canny(blurred, *cfg.CANNY)
    lines = cv2.HoughLinesP(edges, cfg.LINE_RHO, math.radians(cfg.LINE_THETA),
                             threshold=cfg.LINE_VOTES,
                             minLineLength=cfg.LINE_LENGTH, maxLineGap=cfg.LINE_GAP)
    if lines is None:
        return None
    total = weighted = 0.0
    for line in lines:
        x1, y1, x2, y2 = map(int, line[0])
        length = math.hypot(x2-x1, y2-y1)
        total += length
        weighted += length * math.atan2(y2-y1, x2-x1)
    return math.degrees(weighted/total) if total else None


def correct(link: Link, cap: cv2.VideoCapture) -> None:
    """采集多组角度，发送校准后的纠偏量。重试耗尽后发送失败码。

    Args:
        link: 向下位机发送角度符号和绝对值（单位为 0.1 度）的串口。
        cap: 上摄像头，采样前切换至高清分辨率。
    """
    resolution(cap, cfg.HD)
    for _ in range(cfg.LINE_ATTEMPTS):
        samples = []
        for _ in range(cfg.LINE_SAMPLES):
            ok, frame = cap.read()
            value = angle(frame) if ok else None
            if value is not None:
                samples.append(value)
            time.sleep(cfg.RING_DELAY)
        if len(samples) == cfg.LINE_SAMPLES and np.var(samples) <= cfg.LINE_VARIANCE:
            degrees = round(float(np.mean(samples)), 1) - cfg.LINE_OFFSET
            tenths = min(99, round(abs(degrees)*10))
            link.send(f"000000{int(degrees >= 0)}{tenths:02}")
            return
    link.send(FAILED)
