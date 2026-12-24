"""离线回归测试，不启动真实串口或摄像头。"""
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from debug.preview import source
from vision import boundary, config as cfg, july, qr, turntable
from vision.detection import ColorVote, Stability, Target, circles
from vision.digits import ring_digit
from vision.hardware import Link, camera, packet, resolution
from vision.rings import CoarseTracker, coarse_rings, detect_rings, july_align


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
        for x, code in zip((180, 320, 460), "143"):
            # 合成圆半径固定为 45，坐标映射测试使用与之匹配的范围。
            target = next(circles(frame, (35, 45), cfg.COLORS[:3],
                                  roi=(x-60, 200, 120, 120)))
            self.assertEqual(target.color, code)
            self.assertLessEqual(abs(target.center[0]-x), 2)
            self.assertLessEqual(abs(target.center[1]-260), 2)

    @patch.object(cfg, "JULY_WINDOW", (320, 240, 320, 240, 240))
    def test_planar_ring(self):
        """验证同时检出多个无彩色环，串口只发送距中心最近的目标。"""
        frame = np.full((480, 640, 3), 210, np.uint8)
        for center in ((401, 26), (339, 152), (276, 280)):
            for i, radius in enumerate((24, 27, 30, 35, 40, 45)):
                # 模拟交替的虚实环线。
                for angle in range(0, 360, 12):
                    end = angle + (6 if i % 2 else 12)
                    cv2.ellipse(frame, center, (radius, radius), 0, angle, end,
                                (65, 65, 65), 1, cv2.LINE_AA)
        cv2.line(frame, (0, 360), (510, 0), (10, 10, 10), 55)
        frame = cv2.GaussianBlur(frame, (7, 7), 0.8)
        targets = tuple(coarse_rings(frame))
        self.assertEqual(len(targets), 3)
        self.assertTrue(all(t.color == "0" for t in targets))
        self.assertTrue(all(t.digit is None for t in targets))
        target = min(targets, key=lambda t: np.linalg.norm(np.subtract(t.center, (320, 240))))
        self.assertLessEqual(abs(target.center[0] - 276), 2)
        self.assertLessEqual(abs(target.center[1] - 280), 2)
        cap, link, preview = Mock(), Mock(), Mock()
        cap.read.side_effect = [(True, frame)] * 9 + [(False, None)]
        with patch("vision.rings.time.sleep"):
            july_align(link, cap, stack=False, fine=False, preview=preview)
        self.assertEqual(preview.call_args.kwargs["rings"], targets)
        x, y = target.center
        link.send.assert_called_once_with(f"{x:04}{y:04}0")

    def test_reject_single_circle(self):
        """验证灰色单圈被过滤，画面上方的同心环可以检出。"""
        frame = np.full((480, 640, 3), 210, np.uint8)
        cv2.circle(frame, (276, 280), 40, (0, 0, 0), 3, cv2.LINE_AA)
        for radius in (24, 27, 30, 35, 40, 45):
            cv2.circle(frame, (339, 152), radius, (0, 0, 0), 1, cv2.LINE_AA)
        ring, = coarse_rings(frame)
        self.assertLessEqual(abs(ring.center[0] - 339), 2)
        self.assertLessEqual(abs(ring.center[1] - 152), 2)

    @patch.object(cfg, "JULY_WINDOW", (320, 240, 320, 240, 240))
    def test_all_ring_colors(self):
        """验证全画面同时检测红绿蓝环，颜色与摆放顺序无关。"""
        frame = np.full((480, 640, 3), 210, np.uint8)
        for x, color in zip((70, 320, 560), ((255, 0, 0), (0, 0, 255), (0, 255, 0))):
            cv2.circle(frame, (x, 100), 40, color, 2, cv2.LINE_AA)
        rings = sorted(coarse_rings(frame))
        self.assertEqual([ring.color for ring in rings], ["3", "1", "4"])
        for ring, x in zip(rings, (70, 320, 560)):
            self.assertLessEqual(abs(ring.center[0] - x), 2)
            self.assertLessEqual(abs(ring.center[1] - 100), 2)

    def test_ring_digits(self):
        """验证彩环数字与颜色、位置独立，串口末位保留颜色码。"""
        frame = np.full((480, 640, 3), 215, np.uint8)
        for x, digit in zip((160, 320, 480), "312"):
            cv2.circle(frame, (x, 240), 42, (0, 0, 220), 3, cv2.LINE_AA)
            cv2.putText(frame, digit, (x-15, 256), cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (45, 45, 45), 3, cv2.LINE_AA)
        rings = sorted(coarse_rings(frame))
        self.assertEqual([t.digit for t in rings], list("312"))
        for ring in rings:
            x, y = ring.center
            self.assertEqual(ring.payload(), f"{x:04}{y:04}1")

    def test_digit_rotation_and_contrast(self):
        """验证轻微旋转的数字可以识别，弱对比笔画和越界区域返回未知。"""
        gray = np.full((120, 120), 210, np.uint8)
        cv2.putText(gray, "3", (45, 76), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (40,), 3, cv2.LINE_AA)
        rotated = cv2.warpAffine(gray, cv2.getRotationMatrix2D((60, 60), 10, 1), (120, 120))
        self.assertEqual(ring_digit(rotated, (62, 59), 44), "3")
        self.assertIsNone(ring_digit(gray // 10, (60, 60), 44))
        self.assertIsNone(ring_digit(gray, (5, 60), 44))

    def test_switch_ring(self):
        """验证同色环切换时旧坐标不参与新目标的平均。"""
        cap, link = Mock(), Mock()
        first, second = Target((150, 240), "3"), Target((450, 240), "3")
        samples = [(first,)] * 6 + [(second,)] * 9
        cap.read.side_effect = [(True, None)] * len(samples) + [(False, None)]
        with patch("vision.rings.coarse_rings", side_effect=samples), patch("vision.rings.time.sleep"):
            july_align(link, cap, stack=False, fine=False)
        link.send.assert_called_once_with("045002403")

    def test_planar_ring_fine(self):
        """验证高清精定位识别灰环和彩环，稳定后发送灰环坐标和颜色码 0。"""
        frame = np.full((1080, 1920, 3), 210, np.uint8)
        for radius in (109, 117, 126, 138, 149, 162):
            cv2.circle(frame, (943, 548), radius, (55, 55, 55), 3, cv2.LINE_AA)
        cv2.circle(frame, (1160, 725), 162, (0, 0, 210), 5, cv2.LINE_AA)
        cv2.putText(frame, "2", (883, 611), cv2.FONT_HERSHEY_SIMPLEX,
                    6, (40, 40, 40), 12, cv2.LINE_AA)
        candidates = tuple(detect_rings(frame, cfg.JULY_FINE, cfg.JULY_FINE_WINDOW))
        self.assertEqual(sorted(t.color for t in candidates), ["0", "1"])
        gray = next(t for t in candidates if t.color == "0")
        self.assertEqual(gray.digit, "2")
        self.assertLessEqual(abs(gray.center[0] - 943), 3)
        self.assertLessEqual(abs(gray.center[1] - 548), 3)
        cap, link, preview = Mock(), Mock(), Mock()
        cap.read.side_effect = [(True, frame)] * cfg.FINE_STABLE[0] + [(False, None)]
        with patch("vision.rings.time.sleep"):
            july_align(link, cap, stack=False, fine=True, preview=preview)
        cap.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, cfg.HD[0])
        link.send.assert_called_once_with(gray.payload())
        self.assertEqual(preview.call_count, cfg.FINE_STABLE[0])
        self.assertEqual(preview.call_args.kwargs["rings"], candidates)

    def test_stack_fine_votes_across_frames(self):
        """验证码垛精定位每帧只给被跟踪的物料投票，漏检后重新累计。"""
        near = Target((315, 240), "3")
        far = Target((380, 240), "3")
        required = cfg.FINE_STABLE[1]
        samples = [(far, near)] * (required - 1) + [()] + [(far, near)] * required
        cap, link, preview = Mock(), Mock(), Mock()
        cap.read.side_effect = [(True, None)] * len(samples) + [(False, None)]
        with patch("vision.rings.circles", side_effect=samples), patch("vision.rings.time.sleep"):
            july_align(link, cap, stack=True, fine=True, preview=preview)
        self.assertEqual(preview.call_count, len(samples))
        self.assertEqual(preview.call_args.kwargs["rings"], (far, near))
        link.send.assert_called_once_with(near.payload())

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


class CameraTests(unittest.TestCase):
    """检查主程序与调试工具的图像方向。"""

    @patch("vision.hardware.cv2.VideoCapture")
    def test_camera_rotation(self, capture):
        """验证两路相机互不影响，切换分辨率后仍按配置旋转。"""
        frame = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        device = capture.return_value
        device.read.return_value = True, frame
        with patch.multiple(cfg, CAMERA_ROTATION=90, QR_CAMERA_ROTATION=270):
            with camera() as cap:
                resolution(cap, cfg.HD)
                device.set.assert_any_call(cv2.CAP_PROP_FRAME_WIDTH, cfg.HD[0])
                device.set.assert_any_call(cv2.CAP_PROP_FRAME_HEIGHT, cfg.HD[1])
                np.testing.assert_array_equal(cap.read()[1], np.rot90(frame, -1))
            with camera(qr=True) as cap:
                np.testing.assert_array_equal(cap.read()[1], np.rot90(frame, 1))

    @patch("debug.preview.cv2.imread")
    def test_debug_image_rotation(self, imread):
        """验证调试图片按任务选择角度，重复读取不会累积旋转。"""
        frame = scene()
        imread.return_value = frame
        with patch.multiple(cfg, CAMERA_ROTATION=180, QR_CAMERA_ROTATION=0):
            with source("material.png", qr=False) as cap:
                for _ in range(2):
                    np.testing.assert_array_equal(cap.read()[1], np.rot90(frame, 2))
            with source("qr.png", qr=True) as cap:
                self.assertIs(cap.read()[1], frame)

    @patch("vision.hardware.cv2.VideoCapture")
    def test_camera_errors(self, capture):
        """验证读帧失败时跳过旋转，配置无效时释放设备。"""
        capture.return_value.read.return_value = False, None
        with patch.object(cfg, "CAMERA_ROTATION", 90), camera() as cap:
            self.assertEqual(cap.read(), (False, None))
        with patch.object(cfg, "CAMERA_ROTATION", 45):
            with self.assertRaisesRegex(ValueError, "CAMERA_ROTATION"):
                with camera():
                    self.fail("无效角度不应进入采集流程")
        self.assertEqual(capture.return_value.release.call_count, 2)


class ProtocolTests(unittest.TestCase):
    """检查扫码、串口帧和指令调度。"""

    def test_framing(self):
        """验证帧头、帧尾及九字节载荷的补零和截断。"""
        self.assertEqual(packet("132+3120"), b"\xff132+3120\x00\xfe")
        self.assertEqual(packet("0123456789"), b"\xff012345678\xfe")

    def test_send_log(self):
        """验证串口按原协议写入，日志分段并显示补零字节。"""
        cases = (
            ("036302982", b"\xff036302982\xfe", "发送 0xFF，0363，0298，2，0xFE"),
            ("132+3120", b"\xff132+3120\x00\xfe", r"发送 0xFF，132+，3120，\x00，0xFE"),
        )
        for payload, frame, log in cases:
            with self.subTest(payload=payload):
                with patch("vision.hardware.serial.Serial") as serial_port, patch("builtins.print") as output:
                    Link().send(payload)
                serial_port.return_value.write.assert_called_once_with(frame)
                output.assert_called_once_with(log)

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

    def test_long_qr_preview(self):
        """验证四组二维码可完整预览，且不会被当成两圈任务发送。"""
        text = "123+231+312+123"
        code = cv2.QRCodeEncoder.create().encode(text)
        image = cv2.resize(np.pad(code, 5, constant_values=255), None,
                           fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        read = qr.decoder()
        self.assertEqual(read(image), text)
        cap = Mock()
        cap.read.side_effect = [(True, image)] * cfg.QR_MATCHES
        preview = Mock()
        self.assertEqual(qr.scan_frames(cap, read, preview=preview), text)
        self.assertIn(text, preview.call_args.args[1])

        with patch("vision.hardware.cv2.VideoCapture") as capture:
            capture.return_value.read.side_effect = (
                [(True, image)] * cfg.QR_MATCHES + [(False, None)]
            )
            link = Mock(spec=Link)
            self.assertIsNone(qr.scan(link))
            link.send.assert_not_called()

    @patch.dict("sys.modules", {"pyzbar.pyzbar": None})
    def test_july_without_zbar(self):
        """验证无法加载 ZBar 时仍能通过 OpenCV 解码。"""
        code = cv2.QRCodeEncoder.create().encode("123+321")
        image = cv2.resize(np.pad(code, 5, constant_values=255), None,
                           fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
        self.assertEqual(qr.decoder()(image), "123+321")

    def test_rotation(self):
        """验证两种转向下的抓取位置及同色扫描失败情况。"""
        self.assertEqual(turntable.positions("1", "1", "4", "143"), "312")
        self.assertEqual(turntable.positions("4", "1", "4", "143"), "333")
        self.assertIsNone(turntable.positions("1", "1", "1", "143"))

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
        confirm.assert_called_with(link, "1", "4")
        controller.dispatch("0")
        align.assert_called_once_with(link, upper.return_value, stack=True, fine=True)
        link.port = Mock(in_waiting=1)
        link.read.return_value = "end"
        controller.run()
        link.send.assert_called_once_with("987654321")
        link.port.close.assert_called_once()
