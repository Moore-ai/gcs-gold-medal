"""下一物块识别调试。"""
from argparse import Namespace

from vision import turntable
from vision.hardware import FrameSource

from .preview import Preview, run


def process(view: Preview, cap: FrameSource, _args: Namespace) -> None:
    """等待下一物块稳定，并显示确认的颜色码。

    Args:
        view: 绘制画面并记录识别输出的窗口。
        cap: 摄像头或静态图片来源。
        _args: 传入的命令行参数，本任务无专用参数。
    """
    color = turntable.observe(view, cap, first=False, preview=view)
    if color:
        view.send(color)


if __name__ == "__main__":
    run("next_block", process)
