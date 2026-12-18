"""直线纠偏调试。"""
from argparse import Namespace

from vision import boundary
from vision.hardware import FrameSource

from .preview import Preview, run


def process(view: Preview, cap: FrameSource, _args: Namespace) -> None:
    """显示边界线段、采样组和校准后的角度。

    Args:
        view: 绘制画面并记录识别输出的窗口。
        cap: 摄像头或静态图片来源。
        _args: 传入的命令行参数，本任务无专用参数。
    """
    boundary.correct(view, cap, preview=view)


if __name__ == "__main__":
    run("boundary", process)
