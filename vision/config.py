"""视觉算法与设备参数。

尺寸、坐标和半径单位为像素，ROI 按左上角 x、y、宽、高填写。
HSV 范围按下限、上限填写，前三色固定为红、绿、蓝。修改后重启程序。
"""
from typing import NamedTuple

import serial

# 设备与时序
PORT = "/dev/ttyUSB0"  # STM32 串口设备
BAUD = 9600  # 串口波特率，需与下位机一致
DATA_BITS = serial.EIGHTBITS  # 串口数据位数
STOP_BITS = serial.STOPBITS_ONE  # 串口停止位数
PARITY = serial.PARITY_NONE  # 串口校验方式，默认无校验
SERIAL_TIMEOUT = 0.1  # 单次串口读取超时（秒）
POLL_INTERVAL = 0.01  # 空闲轮询间隔（秒）
IDLE_WARNING = 300  # 初赛版无指令报警间隔（秒）
RESTART_DELAY = 20  # 收到重启指令后等待时间（秒）
QR_CAMERA = "/dev/v4l/by-id/usb-HJ_USB_2.0_Camera_HJ_USB_2.0_Camera_SN0001-video-index0"  # 二维码摄像头
CAMERA = "/dev/v4l/by-id/usb-Generic_USB_Camera_0001-video-index0"  # 物块、色环及码垛摄像头
# 输入图像顺时针旋转角度，可选 0、90、180、270。ROI 和坐标以旋转后的画面为准。
QR_CAMERA_ROTATION = 180  # 扫码摄像头
CAMERA_ROTATION = 0  # 物块、色环及码垛摄像头
SD = (640, 480)  # 常规采集宽、高
HD = (1920, 1080)  # 高清采集宽、高
QR_MATCHES = 3  # 确认任务码所需的相同解码次数

# 颜色分割
HSV = tuple[int, int, int]
HSVRange = tuple[HSV, HSV]
RED = ((0, 50, 50), (10, 255, 255))  # 红色低色相段
RED_HIGH = ((160, 50, 50), (180, 255, 255))  # 红色高色相段
RING_BLUE = ((90, 50, 90), (140, 255, 255))  # 色环蓝色
JULY_GREEN = ((30, 40, 40), (89, 255, 255))  # 初赛版色环及抓取绿色
SCAN_GREEN = ((35, 40, 40), (89, 255, 255))  # 初赛版转盘扫描绿色

# 码垛单独标定，H 下限大于上限表示跨越 179/0。
STACK_RED = ((160, 50, 50), (10, 255, 255))  # 红
STACK_GREEN = ((36, 40, 50), (89, 255, 255))  # 绿
STACK_BLUE = ((106, 50, 90), (140, 255, 255))  # 蓝
STACK_LIGHT_BLUE = ((90, 40, 90), (105, 255, 255))  # 浅蓝
STACK_YELLOW = ((20, 60, 60), (35, 255, 255))  # 黄
STACK_BLACK = ((0, 0, 0), (179, 255, 49))  # 黑


class Palette(NamedTuple):
    """按颜色码组织 HSV 分割阈值，省略的颜色不参与识别。

    Attributes:
        red: 红色的多个上下限区间，用于覆盖色相两端。
        green: 绿色的 HSV 下限和上限。
        blue: 蓝色的 HSV 下限和上限。
        light_blue: 浅蓝色的 HSV 下限和上限。
        yellow: 黄色的 HSV 下限和上限。
        black: 黑色的 HSV 下限和上限。
    """

    red: tuple[HSVRange, ...]
    green: HSVRange
    blue: HSVRange
    light_blue: HSVRange | None = None
    yellow: HSVRange | None = None
    black: HSVRange | None = None


STACK = Palette((STACK_RED,), STACK_GREEN, STACK_BLUE, STACK_LIGHT_BLUE, STACK_YELLOW, STACK_BLACK)
JULY_RING = Palette((RED, RED_HIGH), JULY_GREEN, RING_BLUE)  # 初赛版色环
# 首个和下一个物块的颜色阈值
TURN = Palette(
    (((0, 100, 100), (10, 255, 255)), ((160, 100, 100), (180, 255, 255))),  # 转盘红色
    SCAN_GREEN,  # 转盘绿色
    ((90, 60, 60), (140, 255, 255)),  # 转盘蓝色
)
PICK = Palette((RED, RED_HIGH), JULY_GREEN, ((90, 50, 50), (140, 255, 255)))  # 抓取确认
# 转盘方向扫描的颜色阈值
SCAN = Palette(
    (RED, ((170, 50, 50), (180, 255, 255))),  # 左右区域红色
    SCAN_GREEN,  # 左右区域绿色
    ((90, 60, 60), (130, 255, 255)),  # 左右区域蓝色
)
KERNEL = 3  # 常规形态学方核边长
MORPH = ((1, 2), (2, 6), (1, 3))  # 红绿蓝各自的（腐蚀次数，膨胀次数）
STACK_MORPH = MORPH + ((1, 3), (1, 2), (1, 1))  # 追加浅蓝、黄、黑
SCAN_MORPH = ((1, 2), (2, 5), (1, 2))  # 左右区域腐蚀、膨胀次数


class Hough(NamedTuple):
    """配置霍夫圆检测及其高斯预处理。

    Attributes:
        blur: 高斯核边长，单位为像素，须为正奇数。
        sigma: 高斯标准差，零表示自动计算。
        dp: 输入图像与累加器的分辨率之比。
        distance: 相邻圆心的最小间距（像素）。
        edge: Canny 边缘检测高阈值。
        votes: 判定圆心的累加器阈值。
    """

    blur: int  # 高斯核边长，取正奇数
    sigma: float  # 高斯标准差，零表示自动
    dp: float  # 图像与累加器分辨率之比
    distance: float  # 圆心最小间距
    edge: float  # 边缘检测高阈值
    votes: float  # 圆心累加器阈值


BLOCK_HOUGH = Hough(9, 2, 1, 20, 25, 25)  # 转盘物块检测
RING_HOUGH = Hough(3, 0, 1, 30, 50, 30)  # 色环和码垛检测

# 七月初赛版转盘
DEFAULT_TASK = "132+312"  # 尚未扫码时使用的任务码
TURN_ROI = (120, 80, 400, 217)  # 首个物块定心区域
NEXT_ROI = (220, 80, 200, 200)  # 下一个物块检测区域
TURN_RADIUS = (35, 45)  # 初赛版物块半径上下限
TURN_FRAMES = (30, 15)  # 首个、下一个物块的位置稳定帧数
TURN_COLORS = 15  # 颜色投票最少样本数
TURN_CONFIDENCE = 0.7  # 主色最低占比
TURN_MOVE = 10  # 相对初始圆心最大位移
SCAN_ATTEMPTS = 2  # 左右区域同色时允许的总扫描次数
TURN_RETRY = 0.1  # 等待转盘换色的轮询间隔（秒）
LEFT_ROI = (150, 300, 160, 160)  # 左下角扫描区域
RIGHT_ROI = (330, 300, 160, 160)  # 右下角扫描区域
SCAN_DELAY = 0.1  # 左右扫描间隔（秒）
SCAN_RETRY = 0.2  # 两区域同色后重试延迟（秒）
GRIP_ROIS = (
    (210, 300, 220, 160),  # 0 爪子
    (220, 120, 200, 140),  # 1 正下方
    (320, 300, 200, 160),  # 2 右下方
    (80, 300, 200, 160),  # 3 左下方
)
GRIP_INDEX = (1, 0, 0)  # 三个抓取位置对应的复核区域编号，默认后两位检查爪子
GRIP_STABLE = (10, 20)  # 抓取确认（最大位移，稳定帧数）

# 色环和码垛。窗口按中心 x、中心 y、左右半宽、向上距离、向下距离填写。
RING_SCALE = 0.85  # 码垛只统计圆内像素，避免将外侧暗背景计为黑色
RING_DELAY = 0.05  # 常规定标帧间隔（秒）
JULY_WINDOW = (320, 240, 300, 100, 150)  # 初赛色环粗定标窗口
JULY_FINE_WINDOW = (960, 540, 250, 250, 250)  # 初赛色环精定标窗口
STACK_WINDOW = (320, 240, 300, 100, 150)  # 初赛码垛粗定标窗口
STACK_FINE_WINDOW = (320, 240, 75, 75, 75)  # 初赛码垛精定标窗口
JULY_COARSE = (40, 44)  # 640×480 下覆盖色环中段及外圈
RING_COLOR_COVERAGE = 0.6  # 环带内至少有两个同色像素的径向采样占比下限
RING_LINE_CONTRAST = 10  # 黑线比两侧至少暗的灰度级数
RING_LINE_COVERAGE = 0.3  # 至少有三道暗线的径向采样占比下限
JULY_FINE = (160, 165)  # 初赛色环精定标半径
JULY_STACK = (28, 32)  # 初赛码垛半径
JULY_TIMEOUT = 8.0  # 初赛定标总超时（秒）
COARSE_DELAY = 0.02  # 初赛粗定标帧间隔（秒）
COARSE_COLORS = 5  # 粗定标最少同色次数
COARSE_CONFIDENCE = 0.5  # 粗定标主色最低占比
AVERAGE_WINDOW = 15  # 同色圆心滑动平均窗口
POSITION_WINDOW = 5  # 位移检查窗口长度
MIN_SAMPLES = 3  # 坐标平均及位移检查最少样本数
RING_MOVE = 10  # 初赛定标最大位移
COARSE_STABLE = (3, 4)  # 色环、码垛粗定标位置稳定次数
FINE_STABLE = (3, 5)  # 色环、码垛精定标位置与颜色稳定次数
FINE_CONFIDENCE = 0.7  # 精定标主色最低占比

# 初赛直线纠偏
LINE_ENABLED = False  # 开启后指令 d 实测角度，关闭时返回零
LINE_ROI = (0.1, 0.9, 0.1, 0.9)  # 上、下、左、右边界占画面比例
LINE_BLUR = 5  # 直线高斯核边长
CANNY = (50, 150)  # 边缘检测低、高阈值
LINE_RHO = 1.0  # 霍夫直线距离步长（像素）
LINE_THETA = 1.0  # 霍夫直线角度步长（度）
LINE_VOTES = 20  # 霍夫直线投票阈值
LINE_LENGTH = 140  # 最短线段长度
LINE_GAP = 10  # 最大线段间隙
LINE_SAMPLES = 3  # 每组角度样本数
LINE_VARIANCE = 1.0  # 最大角度方差（平方度）
LINE_ATTEMPTS = 10  # 最大重试组数
LINE_OFFSET = 2.0  # 实测角度需减去的校准值（度）
