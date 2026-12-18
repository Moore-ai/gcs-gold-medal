"""初赛版串口调度。跨指令复用上摄像头，分别保存两圈抓取状态。"""
from contextlib import ExitStack
import time

import cv2

from . import boundary, turntable
from . import config as cfg
from .hardware import READY, Link, camera, resolution
from .qr import scan
from .rings import july_align


class Controller:
    """调度下位机指令，按圈分别记录转盘抓取进度。

    Attributes:
        link: 与下位机通信的串口连接。
        task: 当前任务码，加号两侧依次为两圈的目标颜色顺序。
        first: 按圈索引保存的首个物块颜色，第一圈索引为 0。
        plans: 按圈索引保存的三次抓取位置编码。
        resources: 负责释放上摄像头的上下文栈。
        cap: 可跨指令复用的上摄像头句柄，未打开时为 None。
    """

    def __init__(self, link: Link):
        """载入默认任务码并初始化两圈抓取状态。

        Args:
            link: 已打开的下位机串口连接，由控制器在运行结束时关闭。
        """
        self.link = link
        self.task = cfg.DEFAULT_TASK
        self.first: dict[int, str] = {}
        self.plans: dict[int, str] = {}
        self.resources = ExitStack()
        self.cap: cv2.VideoCapture | None = None

    def upper(self) -> cv2.VideoCapture:
        """按需打开上摄像头并缓存句柄。

        Returns:
            当前控制器管理的上摄像头。

        Raises:
            OSError: 上摄像头无法打开。
        """
        if self.cap is None:
            self.cap = self.resources.enter_context(camera())
        return self.cap

    def release(self) -> None:
        """释放上摄像头并清除缓存，保留两圈的任务状态。"""
        self.resources.close()
        self.cap = None

    def dispatch(self, cmd: str) -> None:
        """执行一条视觉指令，并按任务阶段复用或释放摄像头。

        Args:
            cmd: 单字符指令。1 扫码，2/a 识别首块，3/4 规划抓取，5/6/b/c 复核，
                7/8 定位色环，9/0 定位码垛，d 纠偏，r 重启。

        Raises:
            OSError: 打开摄像头或执行设备操作失败。
        """
        if cmd == "1":
            self.task = scan(self.link) or self.task
            self.first.clear()
            self.plans.clear()
            self.upper()
        elif cmd in ("2", "a"):
            lap = int(cmd == "a")
            self.plans.pop(lap, None)
            self.first.pop(lap, None)
            cap = self.upper()
            resolution(cap, cfg.SD)
            color = turntable.observe(self.link, cap, first=True)
            if color:
                self.first[lap] = color
        elif cmd in ("3", "4"):
            lap = int(cmd == "4")
            order = self.task[4:] if lap else self.task[:3]
            try:
                if lap in self.first:
                    plan = turntable.plan(self.link, self.upper(), self.first[lap], order)
                    if plan:
                        self.plans[lap] = plan
                else:
                    print("请先识别首个物块")
            finally:
                self.release()
        elif cmd in ("5", "6", "b", "c"):
            lap = int(cmd in "bc")
            index = 1 if cmd in "5b" else 2
            if lap in self.plans:
                turntable.confirm(self.link, self.plans[lap][index], self.task[4*lap+index])
            else:
                print("请先计算抓取顺序")
        elif cmd in ("7", "8", "9", "0"):
            try:
                july_align(self.link, self.upper(), stack=cmd in "90", fine=cmd in "80")
            finally:
                if cmd != "7":
                    self.release()
        elif cmd == "d":
            if cfg.LINE_ENABLED:
                boundary.correct(self.link, self.upper())
            else:
                self.link.send("000000000")
        elif cmd == "r":
            self.release()
            self.link.restart()

    def run(self) -> None:
        """发送就绪帧并轮询指令，收到 end 或键盘中断时退出并释放设备。"""
        last = time.monotonic()
        try:
            self.link.send(READY)
            while True:
                data = self.link.read() if self.link.port.in_waiting else ""
                if data == "end":
                    return
                if data:
                    last = time.monotonic()
                    cmd = next((c for c in "12a3456bc7d890r" if c in data), None)
                    if cmd:
                        try:
                            self.dispatch(cmd)
                        except OSError as error:
                            self.release()
                            print(error)
                else:
                    time.sleep(cfg.POLL_INTERVAL)
                if time.monotonic()-last > cfg.IDLE_WARNING:
                    print("长时间未收到串口数据，请检查连接")
                    last = time.monotonic()
        except KeyboardInterrupt:
            print("程序被用户终止")
        finally:
            self.release()
            self.link.port.close()


def main() -> None:
    """打开下位机串口并启动视觉任务循环。"""
    Controller(Link()).run()
