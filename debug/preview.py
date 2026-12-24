"""独立调试共用的图像输入和结果窗口。"""
import argparse
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import cv2
from cv2.typing import MatLike

from vision import config as cfg
from vision.detection import ROI, Target
from vision.hardware import FrameSource, OrientedSource, camera


class StopPreview(Exception):
    """用户关闭窗口或按下退出键。"""


class Preview:
    """显示当前识别状态并记录最近一次输出。

    Attributes:
        title: OpenCV 窗口标题。
        last: 最近一次识别输出，初始值为连字符。
        shown: 本轮识别是否至少显示过一帧。
    """

    def __init__(self, title: str) -> None:
        """初始化窗口状态。

        Args:
            title: OpenCV 窗口标题。
        """
        self.title = title
        self.last = "-"
        self.shown = False

    def send(self, data: str) -> None:
        """打印识别结果，并在下一帧的窗口中显示。

        Args:
            data: 识别载荷或调试状态文字。
        """
        self.last = data
        print("识别输出", data)

    def __call__(
        self,
        frame: MatLike,
        status: str,
        *,
        roi: ROI | None = None,
        target: Target | None = None,
        radius: tuple[int, int] | None = None,
        confirmed: Target | None = None,
        rings: tuple[Target, ...] = (),
        show_digits: bool = False,
        lines: MatLike | tuple[()] = (),
        regions: tuple[ROI, ...] = (),
    ) -> None:
        """在帧的副本上绘制识别标记并刷新窗口。

        Args:
            frame: 当前 BGR 图像。
            status: 当前帧的识别状态。
            roi: 主检测区域，按左上角横纵坐标及宽高填写。
            target: 当前帧检测到的目标，圆心使用全图坐标。
            radius: 当前霍夫圆检测半径的下限和上限，单位为像素。
            confirmed: 已确认的目标，圆心使用全图坐标。
            rings: 当前帧检测到的所有圆形目标。
            show_digits: 在色环外标注环心数字，避免遮挡笔画。
            lines: 霍夫线段，端点坐标相对于 roi 的左上角。
            regions: 需要额外标出的检测区域。

        Raises:
            StopPreview: 用户关闭窗口或按下 Q、Esc。
        """
        image = frame.copy()
        h, w = image.shape[:2]
        if roi:
            x, y, width, height = roi
            cv2.rectangle(image, (x, y), (x+width, y+height), (0, 255, 255), 2)
            for segment in lines:
                a, b, c, d = map(int, segment[0])
                cv2.line(image, (x+a, y+b), (x+c, y+d), (0, 255, 0), 3)
        for x, y, width, height in regions:
            cv2.rectangle(image, (x, y), (x+width, y+height), (0, 255, 255), 2)
        detail = ""
        if radius:
            detail = f"radius {radius[0]}-{radius[1]}   no target"
            colors = {"0": (255, 255, 0), "1": (0, 0, 255), "2": (0, 255, 0), "3": (255, 0, 0),
                      "4": (255, 210, 70), "5": (0, 255, 255), "6": (145, 145, 145)}
            for ring in rings:
                x, y = ring.center
                color = colors[ring.color]
                if show_digits:
                    label = f"ID {ring.digit or '?'}  ({x},{y})"
                    pos = (max(0, min(x-60, w-135)), max(18, y-radius[1]-8))
                    cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(image, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
                    continue
                cv2.drawMarker(image, ring.center, color, cv2.MARKER_CROSS, 16, 2)
                cv2.putText(image, f"({x},{y})", (max(0, min(x-40, w-90)), max(16, y-14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
            if target:
                detail = f"center {target.center}  color {target.color}"
                if show_digits:
                    cv2.circle(image, target.center, radius[1]+3, colors[target.color], 2)
                    detail += f"  digit {target.digit or '?'}"
                else:
                    cv2.drawMarker(image, target.center, colors[target.color], cv2.MARKER_CROSS, 24, 3)
                    detail += f"  radius range {radius}"
                if rings:
                    detail = f"rings {len(rings)}  {detail}"
            if confirmed:
                if not show_digits:
                    cv2.circle(image, confirmed.center, 8, (255, 255, 255), 2)
                detail += f"  lock {confirmed.payload()}"
        if w > 1100:
            image = cv2.resize(image, (1100, round(h*1100/w)), interpolation=cv2.INTER_AREA)
        rows = [f"{self.title}   {w}x{h}   last output: {self.last}", status]
        if detail:
            rows.append(detail)
        image = cv2.copyMakeBorder(image, 0, len(rows)*24+8, 0, max(0, 720-image.shape[1]),
                                   cv2.BORDER_CONSTANT, value=(28, 28, 28))
        for i, row in enumerate(rows):
            cv2.putText(image, row, (10, image.shape[0]-12-24*(len(rows)-1-i)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(self.title, image)
        self.shown = True
        if cv2.waitKey(1) & 255 in (27, ord("q")) or cv2.getWindowProperty(
                self.title, cv2.WND_PROP_VISIBLE) < 1:
            raise StopPreview


class Still:
    """反复读取同一张静态图片，保留原始分辨率。

    Attributes:
        frame: 加载的 BGR 图像。
    """

    def __init__(self, path: str) -> None:
        """加载指定路径的图片。

        Args:
            path: 本地图片路径。

        Raises:
            OSError: 图片无法读取。
        """
        frame = cv2.imread(path)
        if frame is None:
            raise OSError(f"无法读取图片 {path}")
        self.frame: MatLike = frame

    def read(self) -> tuple[bool, MatLike]:
        """返回读取成功标记和原始图片。"""
        return True, self.frame

    def set(self, prop: int, value: float) -> bool:
        """接受采集属性设置请求并保留原始图片。

        Args:
            prop: OpenCV 采集属性编号。
            value: 请求设置的属性值。

        Returns:
            False，表示静态图片不支持设置采集属性。
        """
        return False


@contextmanager
def source(image: str | None, qr: bool) -> Iterator[FrameSource]:
    """打开调试图像来源并在退出上下文时释放摄像头。

    Args:
        image: 本地图片路径，未指定时使用摄像头。
        qr: 是否使用扫码摄像头及其旋转配置。

    Yields:
        提供图像的摄像头或静态图片。

    Raises:
        OSError: 无法读取图片或打开摄像头。
    """
    if image:
        yield OrientedSource(Still(image), qr=qr)
    else:
        with camera(cfg.SD, qr=qr) as cap:
            yield cap


def run(
    title: str,
    process: Callable[[Preview, FrameSource, argparse.Namespace], None],
    *,
    qr: bool = False,
    options: Callable[[argparse.ArgumentParser], None] | None = None,
) -> None:
    """解析命令行参数，重复运行单项识别并管理预览窗口。

    Args:
        title: 窗口标题，同时用作命令行描述。
        process: 执行一轮识别的函数，接收窗口、图像来源和命令行参数。
        qr: 是否按扫码任务选择摄像头。
        options: 注册任务专用命令行参数的函数。

    Raises:
        SystemExit: 命令行参数解析结束，或图像来源不可用。
    """
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--image", help="循环使用本地图片，按对应摄像头配置旋转")
    if options:
        options(parser)
    args = parser.parse_args()
    view = Preview(title)
    try:
        with source(args.image, qr) as cap:
            # 每次完成或超时后重新开始本项检测，保留上次输出。
            while True:
                view.shown = False
                process(view, cap, args)
                if not view.shown:
                    raise OSError("没有可用画面")
    except (StopPreview, KeyboardInterrupt):
        pass
    except OSError as error:
        raise SystemExit(str(error)) from error
    finally:
        cv2.destroyAllWindows()
