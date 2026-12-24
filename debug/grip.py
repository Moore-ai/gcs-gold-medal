"""抓取复核调试。"""
from argparse import ArgumentParser, Namespace

from vision import config as cfg, turntable
from vision.hardware import FrameSource

from .preview import Preview, run


def options(parser: ArgumentParser) -> None:
    """注册抓取位置码和期望颜色。

    Args:
        parser: 本任务的命令行参数解析器。
    """
    parser.add_argument("--position", choices=list("123"), required=True, help="抓取方案位置码")
    parser.add_argument("--color", choices=list(cfg.RGB_CODES), required=True, help="期望颜色")


def process(view: Preview, cap: FrameSource, args: Namespace) -> None:
    """检查指定抓取位置的物块颜色和位置稳定性。

    Args:
        view: 绘制画面并记录识别输出的窗口。
        cap: 摄像头或静态图片来源。
        args: 包含 position 和 color 的命令行参数。
    """
    turntable.confirm_frames(view, cap, args.position, args.color, preview=view)


if __name__ == "__main__":
    run("grip", process, options=options)
