"""色环精定位调试。"""
from argparse import Namespace

from vision import rings
from vision.hardware import FrameSource

from .preview import Preview, run


def process(view: Preview, cap: FrameSource, _args: Namespace) -> None:
    """显示色环精定位的候选圆心及跨帧稳定计数。

    Args:
        view: 绘制画面并记录识别输出的窗口。
        cap: 摄像头或静态图片来源。
        _args: 传入的命令行参数，本任务无专用参数。
    """
    rings.july_align(view, cap, stack=False, fine=True, preview=view)


if __name__ == "__main__":
    run("ring_fine", process)
