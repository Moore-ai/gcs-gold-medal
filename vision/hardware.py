"""串口通信与摄像头资源管理。"""
from typing import Protocol
import os
import sys
import time
from contextlib import contextmanager
from collections.abc import Iterator

import cv2
import serial

from . import config as cfg

READY = "987654321"
FAILED = "000000004"


def packet(data: str) -> bytes:
    """将载荷封装成固定长度的串口帧。

    Args:
        data: ASCII 载荷，仅取前九个字符。

    Returns:
        以 0xFF 开头、0xFE 结尾的 11 字节帧，载荷不足九字节时在右侧补零。

    Raises:
        UnicodeEncodeError: 前九个字符中含有非 ASCII 字符。
    """
    return b"\xff" + data[:9].encode("ascii").ljust(9, b"\0") + b"\xfe"


class Sender(Protocol):
    """识别结果的接收端，可使用串口或调试窗口。"""

    def send(self, data: str) -> None: ...


class FrameSource(Protocol):
    """识别算法所需的图像采集接口。"""

    def read(self) -> tuple[bool, cv2.typing.MatLike]:
        """返回读取是否成功以及采集到的图像。"""
        ...

    def set(self, prop_id: int, value: float, /) -> bool:
        """请求设置采集属性，返回设备是否接受。"""
        ...


class OrientedSource:
    """按相机安装方向校正输入图像，采集属性仍由原设备处理。"""

    def __init__(self, source: FrameSource, *, qr: bool):
        self._source = source
        angle = cfg.QR_CAMERA_ROTATION if qr else cfg.CAMERA_ROTATION
        codes = {
            0: None,
            90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE,
        }
        if angle not in codes:
            name = "QR_CAMERA_ROTATION" if qr else "CAMERA_ROTATION"
            raise ValueError(f"{name} 必须为 0、90、180 或 270，当前为 {angle}")
        self._code = codes[angle]

    def read(self) -> tuple[bool, cv2.typing.MatLike]:
        """只旋转成功读取的帧，保留全部像素。"""
        ok, frame = self._source.read()
        if ok and self._code is not None:
            frame = cv2.rotate(frame, self._code)
        return ok, frame

    def set(self, prop_id: int, value: float, /) -> bool:
        """将分辨率等采集设置转发到图像来源。"""
        return self._source.set(prop_id, value)


class Link:
    """管理与下位机的串口连接。

    Attributes:
        port: 按配置打开的串口实例。
    """

    def __init__(self):
        """按配置的设备路径、波特率和超时时间打开串口。

        Raises:
            serial.SerialException: 无法打开或配置串口。
        """
        self.port = serial.Serial(
            cfg.PORT, cfg.BAUD, bytesize=cfg.DATA_BITS, stopbits=cfg.STOP_BITS,
            parity=cfg.PARITY, timeout=cfg.SERIAL_TIMEOUT,
        )

    def send(self, data: str) -> None:
        """发送串口帧，并按包头、四位、四位、一位、包尾打印。

        Args:
            data: 待发送的 ASCII 载荷。
        """
        message = packet(data)
        self.port.write(message)
        # 将补齐载荷的 NUL 字节显示为可见的转义文本。
        fields = (
            message[start:end].decode("ascii").replace("\0", r"\x00")
            for start, end in ((1, 5), (5, 9), (9, 10))
        )
        print("发送 " + "，".join((f"0x{message[0]:02X}", *fields, f"0x{message[-1]:02X}")))

    def read(self) -> str:
        """读取一行串口数据。

        Returns:
            去除首尾空白的文本，超时且未收到数据时返回空字符串。

        Raises:
            UnicodeDecodeError: 接收内容无法按 UTF-8 解码。
        """
        return self.port.readline().decode("utf-8").strip()

    def restart(self) -> None:
        """关闭串口，等待配置的延时后用原启动参数替换当前进程。"""
        self.port.close()
        time.sleep(cfg.RESTART_DELAY)
        os.execl(sys.executable, sys.executable, *sys.argv)


@contextmanager
def camera(size=cfg.SD, *, qr=False) -> Iterator[FrameSource]:
    """打开 V4L2 摄像头，在退出上下文时释放设备。

    Args:
        size: 上摄像头的采集宽、高（像素）。
        qr: 为 True 时选择扫码摄像头并保留设备默认分辨率。

    Yields:
        按配置校正方向的图像来源，仅在上下文内有效。

    Raises:
        OSError: 无法打开指定设备。
    """
    path = cfg.QR_CAMERA if qr else cfg.CAMERA
    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    try:
        if not cap.isOpened():
            raise OSError(f"无法打开摄像头 {path}")
        if not qr:
            resolution(cap, size)
        yield OrientedSource(cap, qr=qr)
    finally:
        cap.release()


def resolution(cap: FrameSource, size: tuple[int, int]) -> None:
    """请求摄像头切换采集分辨率。

    Args:
        cap: 已打开的摄像头。
        size: 目标宽、高（像素），实际分辨率取决于设备支持情况。
    """
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])


def frames(cap: FrameSource) -> Iterator[cv2.typing.MatLike]:
    """连续读取图像，首次读取失败时结束迭代。

    Args:
        cap: 由调用方管理的摄像头句柄。

    Yields:
        摄像头成功读取的下一帧图像。
    """
    while True:
        ok, frame = cap.read()
        if not ok:
            print("无法读取摄像头帧")
            return
        yield frame
