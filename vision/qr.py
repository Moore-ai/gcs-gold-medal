"""任务码读取。初赛版优先使用 ZBar。"""
from collections.abc import Callable

import cv2

from . import config as cfg
from .hardware import FrameSource, Link, camera, frames

Decoder = Callable[[cv2.typing.MatLike], str]


def is_task(data: str) -> bool:
    """检查文本是否符合现有串口任务码的长度和字符集限制。

    Args:
        data: 解码后的文本。

    Returns:
        文本为七个 ASCII 字符时返回 True。
    """
    return len(data) == 7 and data.isascii()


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
            """优先返回两圈任务码，否则保留首个非空文本。

            Args:
                frame: 摄像头采集的 BGR 图像。

            Returns:
                去除首尾空白的 UTF-8 文本，未找到时返回空字符串。
            """
            first = ""
            for obj in decode(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)):
                try:
                    code = obj.data.decode("utf-8").strip()
                except UnicodeDecodeError:
                    continue
                if is_task(code):
                    return code
                first = first or code
            return first
        return read_zbar

    detector = cv2.QRCodeDetector()

    def read_opencv(frame: cv2.typing.MatLike) -> str:
        """使用 OpenCV 解码二维码。

        Args:
            frame: 待识别的图像。

        Returns:
            二维码文本，解码失败时返回空字符串。
        """
        return detector.detectAndDecode(frame)[0].strip()

    return read_opencv


def scan(link: Link) -> str | None:
    """重复核对任务码，确认后在末尾追加字符 0 并发送。

    Args:
        link: 接收扫码结果的下位机串口连接。

    Returns:
        确认的七字符 ASCII 任务码，读帧提前结束时返回 None。
    """
    with camera(qr=True) as cap:
        task = scan_frames(cap, decoder(), task_only=True)
        if task:
            link.send(task + "0")
        return task


def scan_frames(
    cap: FrameSource, read: Decoder, *, task_only: bool = False, preview=None
) -> str | None:
    """重复确认二维码文本，交由调用方决定如何输出。

    Args:
        cap: 摄像头或静态图片来源。
        read: 单帧解码函数。
        task_only: 为 True 时只累计符合两圈串口协议的文本。
        preview: 接收画面和确认进度的调试回调。

    Returns:
        重复确认的完整文本，读帧提前结束时返回 None。
    """
    last = ""
    matches = 0
    for frame in frames(cap):
        data = read(frame)
        if data and (not task_only or is_task(data)):
            matches = matches + 1 if data == last else 1
            last = data
        if preview:
            preview(frame, f"QR {data or '-'}   last {last or '-'}   {matches}/{cfg.QR_MATCHES}")
        if matches >= cfg.QR_MATCHES and last:
            return last
    return None
