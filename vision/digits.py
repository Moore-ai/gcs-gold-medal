"""用环心暗笔画与印刷数字模板的相关性识别 1、2、3。"""
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from . import config as cfg
from .detection import Point


def _normalize(mask):
    """将紧包围框内的笔画等比缩放并居中。

    Args:
        mask: 仅包含一个数字的二值图。

    Returns:
        保留数字宽高比的灰度模板。
    """
    x, y, w, h = cv2.boundingRect(mask)
    width = round(36 * w / h)
    glyph = cv2.resize(mask[y:y+h, x:x+w], (width, 36), interpolation=cv2.INTER_AREA)
    left = (48 - width) // 2
    return cv2.copyMakeBorder(glyph, 6, 6, left, 48-width-left, cv2.BORDER_CONSTANT)


@cache
def _templates():
    """生成实拍字体和 OpenCV 字体在小角度偏转时的模板。

    Returns:
        按数字排列的模板组，每组包含同一数字的不同写法和角度。
    """
    # NUC 高清图中的三个数字已分别去除环线，按 1、2、3 拼成等宽三格。
    strip = cv2.imread(str(Path(__file__).with_name("ring_digits.png")), cv2.IMREAD_GRAYSCALE)
    # 部署时遗漏模板文件仍可用内置字体，不中断原有圆心定位。
    samples = np.hsplit(strip, 3) if strip is not None and strip.shape == (64, 192) else []
    groups = []
    for digit in (1, 2, 3):
        printed = np.zeros((64, 64), np.uint8)
        cv2.putText(printed, str(digit), (10, 53), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,), 4)
        variants = []
        for glyph in [printed, *samples[digit-1:digit]]:
            for angle in (-12, -6, 0, 6, 12):
                matrix = cv2.getRotationMatrix2D((32, 32), angle, 1)
                rotated = cv2.warpAffine(glyph, matrix, (64, 64))
                variants.append(_normalize(cv2.threshold(rotated, 127, 255, cv2.THRESH_BINARY)[1]))
        groups.append(variants)
    return groups


def ring_digit(gray, center: Point, radius: int) -> str | None:
    """分离环心数字，拒绝空白、偏离中心或匹配不明确的笔画。

    Args:
        gray: 未绘制标记的单通道原图。
        center: 全图圆心坐标。
        radius: 色环外半径估计值，单位为像素。

    Returns:
        数字字符串 1、2、3，无法确认时返回 None。
    """
    x, y = center
    r = round(radius * cfg.DIGIT_CROP)
    if x < r or y < r or x+r >= gray.shape[1] or y+r >= gray.shape[0]:
        return None
    roi = gray[y-r:y+r+1, x-r:x+r+1]
    _, mask = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    for index, (left, top, w, h, _) in enumerate(stats[1:], 1):
        # 内圈残弧可能比数字面积大，按高度、宽高比和包围框中心排除。
        if not cfg.DIGIT_HEIGHT[0]*radius <= h <= cfg.DIGIT_HEIGHT[1]*radius:
            continue
        if not 0.15*h <= w <= h or max(abs(left+w/2-r), abs(top+h/2-r)) > radius*0.22:
            continue
        ink = np.where(labels == index, 255, 0).astype(np.uint8)
        if cv2.mean(roi, mask=cv2.bitwise_not(mask))[0] - cv2.mean(roi, mask=ink)[0] < cfg.DIGIT_CONTRAST:
            continue
        glyph = _normalize(ink)
        scores = [max(float(cv2.matchTemplate(glyph, t, cv2.TM_CCOEFF_NORMED)[0, 0])
                      for t in group) for group in _templates()]
        second, best = sorted(scores)[-2:]
        if best >= cfg.DIGIT_SCORE and best-second >= cfg.DIGIT_MARGIN:
            return str(scores.index(best) + 1)
    return None
