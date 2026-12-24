"""离线检验码垛六色分割、调色界面和串口载荷。"""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from debug.stack_hsv import LEFT, ROWS, WIDTH, Tuner, sample, save
from vision import config as cfg
from vision.detection import circles, masks
from vision.rings import july_align
from vision.turntable import region_color


class StackTests(unittest.TestCase):
    """验证调试和实际码垛使用同一组颜色码。"""

    def test_six_colors(self):
        """验证暗背景不会盖过物料颜色，黑色目标在亮背景上亦能识别。"""
        for code, bgr in zip("143625", [(0, 0, 255), (0, 255, 0), (255, 0, 0),
                                        (255, 200, 0), (0, 255, 255), (10, 10, 10)]):
            with self.subTest(code=code):
                frame = np.full((480, 640, 3), 210 if code == "5" else 0, np.uint8)
                cv2.circle(frame, (320, 240), 30, bgr, -1, cv2.LINE_AA)
                target = next(circles(frame, cfg.JULY_STACK, cfg.COLORS,
                                      window=cfg.STACK_WINDOW, hough=cfg.RING_HOUGH,
                                      scale=cfg.RING_SCALE, require_color=True))
                self.assertEqual(target.color, code)
                self.assertLessEqual(abs(target.center[0]-320), 2)
                self.assertLessEqual(abs(target.center[1]-240), 2)

    def test_green_scan(self):
        """验证转盘扫描以编号 4 上报绿色，统计顺序仍为红、绿、蓝。"""
        frame = np.full((20, 20, 3), (0, 255, 0), np.uint8)
        self.assertEqual(region_color(frame, (0, 0, 20, 20)), ("4", (0, 400, 0)))

    def test_alignment(self):
        """验证六色均能通过粗、精定位投票，坐标和颜色码正确。"""
        for fine in (False, True):
            for code, bgr in zip("123456", [(0, 0, 255), (0, 255, 255), (255, 0, 0),
                                            (0, 255, 0), (0, 0, 0), (255, 200, 0)]):
                frame = np.full((90, 90, 3), bgr, np.uint8)
                cap, link = Mock(), Mock()
                cap.read.side_effect = [(True, frame)]*15 + [(False, None)]
                with patch(
                    "vision.detection.circle_candidates", return_value=[(43, 48, 30)]
                ), patch("vision.rings.time.sleep"):
                    july_align(link, cap, stack=True, fine=fine)
                link.send.assert_called_once_with("00430048"+code)

    def test_red_wrap(self):
        """验证跨零色相的统计和分割不会丢失任一侧的红色。"""
        hsv = np.full((20, 20, 3), (179, 255, 255), np.uint8)
        hsv[:, :10, 0] = 1
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        self.assertIn(sample(frame, (10, 10), 9)[0], (179, 0, 1))
        self.assertEqual(cv2.countNonZero(masks(frame, cfg.COLORS)["1"]), 400)

    def test_edit_and_reload(self):
        """验证未检出圆时仍能取样、拖动、保存和恢复阈值。"""
        tuner = Tuner()
        frame = np.full((480, 640, 3), 55, np.uint8)
        tuner.render(frame)
        tuner.mouse(cv2.EVENT_LBUTTONDOWN, 150, 80, 0, None)
        self.assertEqual(tuner.point, (150, 80))
        self.assertEqual(tuner.bounds(), cfg.LIGHT_BLUE)
        tuner.key(ord("5"))
        tuner.mouse(cv2.EVENT_LBUTTONDOWN, LEFT+WIDTH, ROWS[2]+10, 0, None)
        tuner.mouse(cv2.EVENT_LBUTTONUP, LEFT+180, ROWS[2]+10, 0, None)
        self.assertEqual(tuner.bounds()[1][2], 60)
        self.assertEqual(tuner.render(frame)[100, 720, 0], 255)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"config.py"
            original = Path(cfg.__file__).read_bytes()
            path.write_bytes(original)
            save(tuner.palette, path, cfg.COLORS)
            self.assertEqual(runpy.run_path(str(path))["COLORS"], tuner.palette)
            expected = original.replace(f"BLACK = {cfg.COLORS.black}".encode(),
                                        f"BLACK = {tuner.palette.black}".encode())
            self.assertEqual(path.read_bytes(), expected)
        tuner.key(ord("r"))
        self.assertEqual(tuner.palette, cfg.COLORS)

    def test_conflict(self):
        """验证外部手动修改的同色阈值不会被覆盖。"""
        with TemporaryDirectory() as directory:
            path = Path(directory)/"config.py"
            source = "RED = ((150, 55, 55), (12, 255, 255))  # 手动修改\n"
            path.write_text(source, encoding="utf-8")
            edited = cfg.COLORS._replace(red=((170, 40, 40), (8, 250, 250)))
            with self.assertRaises(ValueError):
                save(edited, path, cfg.COLORS)
            self.assertEqual(path.read_text(encoding="utf-8"), source)

    def test_shared_thresholds(self):
        """验证调色保存后，三色与六色流程读取相同的红色阈值。"""
        frame = np.full((20, 20, 3), (0, 0, 255), np.uint8)
        edited = cfg.COLORS._replace(red=((160, 50, 50), (10, 255, 200)))
        with TemporaryDirectory() as directory:
            path = Path(directory)/"config.py"
            path.write_bytes(Path(cfg.__file__).read_bytes())
            save(edited, path, cfg.COLORS)
            colors = runpy.run_path(str(path))["COLORS"]
        self.assertEqual(colors, edited)
        for palette, codes in ((colors[:3], "143"), (colors, "143625")):
            result = masks(frame, palette)
            self.assertEqual(list(result), list(codes))
            self.assertEqual(cv2.countNonZero(result["1"]), 0)
        with patch.object(cfg, "COLORS", colors):
            self.assertEqual(region_color(frame, (0, 0, 20, 20))[1][0], 0)
