"""抓取顺序规划调试。"""
from argparse import ArgumentParser, Namespace

from vision import config as cfg, turntable
from vision.hardware import FrameSource

from .preview import Preview, run


def options(parser: ArgumentParser) -> None:
    """注册首块颜色和本圈目标顺序。

    Args:
        parser: 本任务的命令行参数解析器。
    """
    parser.add_argument("--first", choices=list(cfg.RGB_CODES), required=True, help="之前观察到的首块颜色")
    parser.add_argument("--order", default=cfg.DEFAULT_TASK[:3], help="本圈抓取颜色顺序")


def process(view: Preview, cap: FrameSource, args: Namespace) -> None:
    """结合首块颜色和转盘两侧画面计算本圈抓取方案。

    Args:
        view: 绘制画面并记录识别输出的窗口。
        cap: 摄像头或静态图片来源。
        args: 包含 first 和 order 的命令行参数。
    """
    result = turntable.plan(view, cap, args.first, args.order, preview=view)
    if not result:
        view.send("no plan")


if __name__ == "__main__":
    run("plan", process, options=options)
