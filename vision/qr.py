"""任务码读取。初赛版优先使用 ZBar。"""
from collections.abc import Callable

import cv2

from . import config as cfg
from .hardware import FrameSource, Link, Sender, camera, frames

Decoder = Callable[[cv2.typing.MatLike], str]


def decoder() -> Decoder:
    """优先加载 ZBar，无法导入时使用 OpenCV。

    Returns:
        接收单帧图像并返回解码文本的函数，未识别时返回空字符串。
    """
    try:
        from pyzbar.pyzbar import decode
    except ImportError:
        print("无法加载 ZBar，改用 OpenCV 扫码")
    else:
        def read_zbar(frame: cv2.typing.MatLike) -> str:
            """从 ZBar 识别结果中选取任务码。

            Args:
                frame: 摄像头采集的 BGR 图像。

            Returns:
                首个去除首尾空白后长度为七的 UTF-8 文本，未找到时返回空字符串。
            """
            for obj in decode(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)):
                try:
                    code = obj.data.decode("utf-8").strip()
                except UnicodeDecodeError:
                    continue
                if len(code) == 7:
                    return code
            return ""
        return read_zbar

    detector = cv2.QRCodeDetector()

    def read_opencv(frame: cv2.typing.MatLike) -> str:
        """使用 OpenCV 解码二维码。

        Args:
            frame: 待识别的图像。

        Returns:
            二维码文本，解码失败时返回空字符串。
        """
        return detector.detectAndDecode(frame)[0]

    return read_opencv


def scan(link: Link) -> str | None:
    """重复核对任务码，确认后在末尾追加字符 0 并发送。

    Args:
        link: 接收扫码结果的下位机串口连接。

    Returns:
        确认的七字符 ASCII 任务码，读帧提前结束时返回 None。
    """
    with camera(qr=True) as cap:
        return scan_frames(link, cap, decoder())


def scan_frames(link: Sender, cap: FrameSource, read: Decoder, preview=None) -> str | None:
    last = ""
    matches = 0
    for frame in frames(cap):
        data = read(frame)
        if len(data) == 7 and data.isascii():
            matches = matches + 1 if data == last else 1
            last = data
        if preview:
            preview(frame, f"QR {data or '-'}   last {last or '-'}   {matches}/{cfg.QR_MATCHES}")
        if matches >= cfg.QR_MATCHES and last:
            link.send(last + "0")
            return last
    return None
