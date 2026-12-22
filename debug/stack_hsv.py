"""使用码垛圆心实时标定物料 HSV 阈值。"""
import argparse
import ast
from tempfile import NamedTemporaryFile
from math import dist
from pathlib import Path

import cv2
import numpy as np

from vision import config as cfg
from vision.detection import circle_candidates, disk_color, masks
from vision.hardware import FrameSource
from .preview import Preview, StopPreview, run

TITLE = "Stack HSV"
NAMES = dict(zip("123456", ("Red", "Green", "Blue", "Light blue", "Yellow", "Black")))
LIMITS = (179, 255, 255)
LEFT, WIDTH = 132, 765
ROWS = (513, 570, 627)
WHITE = (238, 241, 245)
GOLD = (52, 203, 255)
MINT = (177, 231, 96)


def sample(frame, center: tuple[int, int], radius: int) -> cfg.HSV:
    """取圆内中位数，沿主色相附近展开 H，避免红色跨零时算成青色。

    Args:
        frame: 原始 BGR 图像。
        center: 圆心像素坐标。
        radius: 采样半径。

    Returns:
        OpenCV 范围的三个通道代表值。
    """
    disk = np.zeros(frame.shape[:2], np.uint8)
    cv2.circle(disk, center, radius, (255,), -1)
    pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[disk > 0]
    hue = pixels[:, 0].astype(int)
    base = np.bincount(hue).argmax()
    h = round(np.median((hue - base + 90) % 180) - 90 + base) % 180
    return h, round(np.median(pixels[:, 1])), round(np.median(pixels[:, 2]))


def save(palette: cfg.Palette, path: Path, previous: cfg.Palette) -> None:
    """仅替换已调节的码垛常量值，保留其他配置和注释。

    Args:
        palette: 当前六色参数。
        path: 视觉配置模块路径。
        previous: 上次加载或保存时的参数。

    Raises:
        OSError: 读取、写入或替换文件失败。
        SyntaxError: 配置模块语法错误。
        ValueError: 待修改的常量缺失、重复或已在外部修改。
    """
    source = path.read_bytes()
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    for index, field in enumerate(cfg.Palette._fields):
        if palette[index] == previous[index]:
            continue
        name = "STACK_" + field.upper()
        values = [node.value for node in tree.body if isinstance(node, ast.Assign)
                  and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                  and node.targets[0].id == name]
        old = previous.red[0] if index == 0 else previous[index]
        new = palette.red[0] if index == 0 else palette[index]
        if len(values) != 1 or ast.literal_eval(values[0]) != old:
            raise ValueError(f"请检查 {name} 是否被其他编辑修改，重新启动调试工具")
        value = values[0]
        if value.lineno != value.end_lineno:
            raise ValueError(f"请将 {name} 阈值写在同一行")
        # AST 列号按 UTF-8 字节计数，保留原始换行符和中文注释。
        line = lines[value.lineno-1]
        lines[value.lineno-1] = line[:value.col_offset] + repr(new).encode() + line[value.end_col_offset:]
    updated = b"".join(lines)
    if updated == source:
        return
    compile(updated, str(path), "exec")
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        pending.write_bytes(updated)
        pending.chmod(path.stat().st_mode)
        if path.read_bytes() != source:
            raise ValueError("保存期间配置文件已修改，请重新加载")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def label(image, text: str, x: int, y: int, color=WHITE) -> None:
    """绘制界面文字。

    Args:
        image: 界面画布。
        text: 要显示的内容。
        x: 文字左端横坐标。
        y: 基线纵坐标。
        color: 字体 BGR 颜色。
    """
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .51, color, 1, cv2.LINE_AA)


class Tuner:
    """管理当前颜色、采样位置和拖动状态。"""

    def __init__(self) -> None:
        """载入上次保存的阈值，默认编辑浅蓝色。"""
        self.palette = self.saved = cfg.STACK
        self.code = "4"
        self.point: tuple[int, int] | None = None
        self.drag: tuple[int, int] | None = None
        self.paused = False
        self.status = "Ready"
        self.size = cfg.SD

    def bounds(self) -> cfg.HSVRange:
        """获取当前编辑颜色的单段范围。

        Returns:
            当前颜色的 HSV 上下限。
        """
        return self.palette.red[0] if self.code == "1" else self.palette[int(self.code)-1]

    def mouse(self, event: int, x: int, y: int, flags: int, param) -> None:
        """点击画面取样，或在渐变条上下两侧分别拖动下限和上限。

        Args:
            event: OpenCV 鼠标事件。
            x: 窗口横坐标。
            y: 窗口纵坐标。
            flags: 鼠标按键状态。
            param: OpenCV 回调附加参数。
        """
        if event == cv2.EVENT_LBUTTONDOWN:
            if 0 <= x < 640 and 0 <= y < 480:
                self.point = (x*self.size[0]//640, y*self.size[1]//480)
            for i, row in enumerate(ROWS):
                if abs(y-row) <= 25 and LEFT-8 <= x <= LEFT+WIDTH+8:
                    self.drag = (i, int(y >= row))
        if self.drag is None:
            return
        i, side = self.drag
        value = round(max(0, min(WIDTH, x-LEFT))*LIMITS[i]/WIDTH)
        pair = np.array(self.bounds())
        if i:
            value = max(value, pair[0, i]) if side else min(value, pair[1, i])
        pair[side, i] = value
        lo, hi = pair.tolist()
        bounds = (tuple(lo), tuple(hi))
        field = cfg.Palette._fields[int(self.code)-1]
        self.palette = self.palette._replace(**{field: (bounds,) if self.code == "1" else bounds})
        self.status = "Unsaved"
        if event == cv2.EVENT_LBUTTONUP:
            self.drag = None

    def key(self, key: int) -> None:
        """切换颜色、暂停、恢复自动采样或保存标定。

        Args:
            key: 窗口按键码。

        Raises:
            StopPreview: 按下退出键。
        """
        if key in (27, ord("q")):
            raise StopPreview
        if chr(key) in NAMES:
            self.code = chr(key)
        elif key == ord(" "):
            self.paused = not self.paused
        elif key == ord("a"):
            self.point = None
        elif key == ord("r"):
            index = int(self.code)-1
            self.palette = self.palette._replace(**{cfg.Palette._fields[index]: self.saved[index]})
            self.status = "Unsaved" if self.palette != self.saved else "Ready"
        elif key == ord("s"):
            try:
                save(self.palette, Path(cfg.__file__), self.saved)
                self.saved = self.palette
                self.status = "Saved"
            except (OSError, ValueError, SyntaxError) as error:
                print("保存失败", error)
                self.status = "Save failed"

    def bars(self, image, hsv: cfg.HSV | None) -> None:
        """绘制渐变条、有效区间、上下限和实测值。

        Args:
            image: 界面画布。
            hsv: 采样代表值，未定位时为空。
        """
        lo, hi = self.bounds()
        for i, (row, limit) in enumerate(zip(ROWS, LIMITS)):
            strip = np.full((1, WIDTH+1, 3), (0, 255, 255), np.uint8)
            if i:
                strip[:, :, 0] = hsv[0] if hsv else (lo[0]+(hi[0]-lo[0])%180//2)%180
            if i == 2:
                strip[:, :, 1] = hsv[1] if hsv else 0
            strip[:, :, i] = np.linspace(0, limit, WIDTH+1).round()
            image[row-9:row+10, LEFT:LEFT+WIDTH+1] = cv2.cvtColor(strip, cv2.COLOR_HSV2BGR)
            label(image, "HSV"[i] + "   " + (str(hsv[i]) if hsv else "--"), 22, row+5, GOLD)
            a, b = (LEFT+round(v*WIDTH/limit) for v in (lo[i], hi[i]))
            for start, end in ([(a, b)] if a <= b else [(LEFT, b), (a, LEFT+WIDTH)]):
                cv2.line(image, (start, row+13), (end, row+13), MINT, 2)
            for pos, sign in ((a, -1), (b, 1)):
                cv2.circle(image, (pos, row+sign*16), 6, MINT, -1)
            label(image, f"Min {lo[i]}", 920, row-4, MINT)
            label(image, f"Max {hi[i]}", 920, row+16, MINT)
            if hsv:
                pos = LEFT+round(hsv[i]*WIDTH/limit)
                for color, width in (((0, 0, 0), 5), (GOLD, 2)):
                    cv2.line(image, (pos, row-11), (pos, row+11), color, width)

    def render(self, frame):
        """用码垛粗定位参数查找圆并预览当前阈值的识别结果。

        Args:
            frame: 未绘制标记的 BGR 图像。

        Returns:
            含原图、掩膜及调节条的窗口图像。
        """
        image = np.full((660, 1040, 3), (36, 29, 24), np.uint8)
        view = frame.copy()
        self.size = (frame.shape[1], frame.shape[0])
        cx, cy, dx, up, down = cfg.STACK_WINDOW
        cv2.rectangle(view, (cx-dx, cy-up), (cx+dx, cy+down), MINT, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = list(circle_candidates(gray, cfg.JULY_STACK, cfg.RING_HOUGH, cfg.STACK_WINDOW))
        for x, y, r in found:
            cv2.circle(view, (x, y), r, WHITE, 1)
        colors = masks(frame, self.palette)
        hsv = None
        match = "No circle - click to sample"
        if self.point or found:
            if self.point:
                center, radius = self.point, 9
            else:
                x, y, r = min(found, key=lambda c: dist(c[:2], (cx, cy)))
                center, radius = (x, y), int(r*cfg.RING_SCALE)
            hsv = sample(frame, center, radius)
            code = disk_color(colors, center, radius)
            match = f"{center}   " + (f"{code} {NAMES[code]}" if code else "Unmatched")
            cv2.circle(view, center, radius, GOLD, 2)
        image[:480, :640] = cv2.resize(view, (640, 480))
        label(image, "MASK   /   " + NAMES[self.code], 660, 26, MINT)
        label(image, self.status, 905, 26, GOLD)
        mask = cv2.resize(colors[self.code], (360, 270), interpolation=cv2.INTER_NEAREST)
        image[40:310, 660:1020] = mask[:, :, None]
        mode = "Manual" if self.point else "Auto"
        label(image, mode + "   " + match, 660, 335, GOLD)
        for i, (code, name) in enumerate(NAMES.items()):
            label(image, f"{code}  {name}", 660+120*(i%3), 365+24*(i//3),
                  MINT if code == self.code else WHITE)
        label(image, "Space " + ("resume" if self.paused else "pause") + "    A auto    R reset", 660, 423)
        label(image, "S save all    Q quit    Click image: sample", 660, 447)
        label(image, "Drag above: Min   /   below: Max", 660, 471, MINT)
        self.bars(image, hsv)
        return image


def process(view: Preview, cap: FrameSource, args: argparse.Namespace) -> None:
    """运行连续取样窗口，暂停时仍可调节阈值。

    Args:
        view: 公共预览状态。
        cap: 物料摄像头或图片源。
        args: 调试命令行参数。

    Raises:
        OSError: 图像源失效。
        StopPreview: 用户关闭窗口。
    """
    tuner = Tuner()
    cv2.namedWindow(TITLE)
    cv2.setMouseCallback(TITLE, tuner.mouse)
    frame = None
    while True:
        if frame is None or not tuner.paused:
            ok, frame = cap.read()
            if not ok:
                raise OSError("无法读取码垛画面")
        cv2.imshow(TITLE, tuner.render(frame))
        tuner.key(cv2.waitKey(15) & 255)
        if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
            raise StopPreview


if __name__ == "__main__":
    run(TITLE, process)
