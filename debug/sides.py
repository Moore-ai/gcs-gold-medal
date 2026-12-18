"""转盘左右区域识别调试。"""
from argparse import Namespace

from vision import config as cfg
from vision.turntable import region_color
from vision.hardware import FrameSource

from .preview import Preview, run


def process(view: Preview, cap: FrameSource, _args: Namespace) -> None:
    """显示左右区域各自的颜色码及红、绿、蓝像素计数。

    Args:
        view: 绘制画面并记录识别输出的窗口。
        cap: 摄像头或静态图片来源。
        _args: 传入的命令行参数，本任务无专用参数。

    Raises:
        OSError: 无法读取转盘画面。
    """
    ok, frame = cap.read()
    if not ok:
        raise OSError("无法读取转盘画面")
    left, a = region_color(frame, cfg.LEFT_ROI)
    right, b = region_color(frame, cfg.RIGHT_ROI)
    view(frame, f"L {left} RGB {a}   R {right} RGB {b}", regions=(cfg.LEFT_ROI, cfg.RIGHT_ROI))


if __name__ == "__main__":
    run("sides", process)
