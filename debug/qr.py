"""二维码任务码识别调试。"""
from argparse import Namespace

from vision import qr
from vision.hardware import FrameSource

from .preview import Preview, run


def main() -> None:
    """初始化解码器并运行二维码识别预览。"""
    read = qr.decoder()

    def process(view: Preview, cap: FrameSource, _args: Namespace) -> None:
        """显示二维码解码文本和任务码的重复确认计数。

        Args:
            view: 绘制画面并记录识别输出的窗口。
            cap: 摄像头或静态图片来源。
            _args: 传入的命令行参数，本任务无专用参数。
        """
        text = qr.scan_frames(cap, read, preview=view)
        if text:
            view.send(text)

    run("qr", process, qr=True)


if __name__ == "__main__":
    main()
