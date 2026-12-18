"""离线回归测试，不启动真实串口或摄像头。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from vision import boundary, config as cfg, july, qr, turntable
from vision.detection import ColorVote, Stability, Target, circles
from vision.hardware import Link, packet
from vision.rings import CoarseTracker


def scene():
    """生成用于验证圆心坐标和颜色的合成场景。

    Returns:
        从左到右绘有红、绿、蓝三个圆的 BGR 图像。
    """
    image = np.zeros((480, 640, 3), np.uint8)
    for x, color in zip((180, 320, 460), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
        cv2.circle(image, (x, 260), 45, color, -1)
    return image


class DetectionTests(unittest.TestCase):
    """检查单帧识别和跨帧稳定性判断。"""

    def test_circle_global_coordinates(self):
        """验证裁剪区域内的圆心能正确映射回全图。"""
        frame = scene()
        for x, code in zip((180, 320, 460), "123"):
            target = next(circles(frame, cfg.TURN_RADIUS, cfg.TURN,
                                  roi=(x-60, 200, 120, 120)))
            self.assertEqual(target.color, code)
            self.assertLessEqual(abs(target.center[0]-x), 2)
            self.assertLessEqual(abs(target.center[1]-260), 2)

    def test_movement(self):
        """验证位置跳变会重置稳定计数和颜色确认状态。"""
        stable = Stability(5, 2)
        self.assertFalse(stable.update((0, 0)))
        self.assertTrue(stable.update((1, 0)))
        self.assertFalse(stable.update((6, 0)))
        vote = ColorVote(10, 3, 3, 0.6)
        red = Target((100, 100), "1")
        self.assertIsNone(vote.update(red))
        self.assertIsNone(vote.update(Target(red.center, "2")))
        self.assertEqual(vote.update(red), red)
        self.assertIsNone(vote.update(Target((200, 200), "2")))

    def test_coarse_and_timeout(self):
        """验证粗定标的稳定条件以及有无样本时的超时载荷。"""
        tracker = CoarseTracker(3)
        self.assertEqual(tracker.fallback(), "000000004")
        target = Target((320, 240), "3")
        for i in range(1, 9):
            self.assertIsNone(tracker.update(target, i))
        self.assertEqual(tracker.fallback(), "032002403")
        self.assertEqual(tracker.update(target, 9), target)

    def test_boundary(self):
        """验证水平边界的估计角度为零。"""
        frame = np.zeros((480, 640, 3), np.uint8)
        cv2.line(frame, (90, 180), (550, 180), (255, 255, 255), 3)
        self.assertEqual(boundary.angle(frame), 0.0)


class ProtocolTests(unittest.TestCase):
    """检查扫码、串口帧和指令调度。"""

    def test_framing(self):
        """验证帧头、帧尾及九字节载荷的补零和截断。"""
        self.assertEqual(packet("132+3120"), b"\xff132+3120\x00\xfe")
        self.assertEqual(packet("0123456789"), b"\xff012345678\xfe")

    @patch("vision.hardware.cv2.VideoCapture")
    def test_scan(self, capture):
        """验证重复扫码后的载荷和摄像头释放。

        Args:
            capture: 模拟摄像头构造函数，用于提供合成二维码帧。
        """
        code = cv2.QRCodeEncoder.create().encode("132+312")
        image = cv2.resize(np.pad(code, 5, constant_values=255), None,
                           fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        capture.return_value.read.side_effect = [(True, image)]*3
        link = Mock(spec=Link)
        self.assertEqual(qr.scan(link), "132+312")
        link.send.assert_called_once_with("132+3120")
        capture.return_value.release.assert_called_once()

    @patch.dict("sys.modules", {"pyzbar.pyzbar": None})
    def test_july_without_zbar(self):
        """验证无法加载 ZBar 时仍能通过 OpenCV 解码。"""
        code = cv2.QRCodeEncoder.create().encode("123+321")
        image = cv2.resize(np.pad(code, 5, constant_values=255), None,
                           fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
        self.assertEqual(qr.decoder()(image), "123+321")

    def test_rotation(self):
        """验证两种转向下的抓取位置及同色扫描失败情况。"""
        self.assertEqual(turntable.positions("1", "1", "2", "123"), "312")
        self.assertEqual(turntable.positions("2", "1", "2", "123"), "333")
        self.assertIsNone(turntable.positions("1", "1", "1", "123"))

    @patch("vision.july.july_align")
    @patch("vision.july.turntable.confirm")
    @patch("vision.july.Controller.upper")
    def test_july_commands(self, upper, confirm, align):
        """验证两圈抓取复核、码垛精定标和退出时的串口行为。

        Args:
            upper: 模拟获取上摄像头的方法。
            confirm: 记录抓取复核参数的模拟函数。
            align: 记录定标模式的模拟函数。
        """
        link = Mock(spec=Link)
        controller = july.Controller(link)
        controller.plans = {0: "123", 1: "321"}
        controller.dispatch("5")
        confirm.assert_called_with(link, "2", "3")
        controller.dispatch("c")
        confirm.assert_called_with(link, "1", "2")
        controller.dispatch("0")
        align.assert_called_once_with(link, upper.return_value, stack=True, fine=True)
        link.port = Mock(in_waiting=1)
        link.read.return_value = "end"
        controller.run()
        link.send.assert_called_once_with("987654321")
        link.port.close.assert_called_once()
