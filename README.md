开源文档内容包括：结构模型（SW2025源文件）、PCB（嘉立创EDA）、控制代码（stm32标准库）、视觉程序（Python3）、任务命题文档（两份）、决赛命题、材料清单、调试说明和方案说明（重要！加工或调试前先看）。所有内容均需下载至本地查看。
此外，后续补充更新内容均添加至“调试说明和方案说明文档”，请移步查看。
以上内容均仅供参考，实际情况以官方发布为准。
欢迎各位同学交流讨论。
联系方式：抖音（918575532）、b站（589391307）。
无其他账号授权，谨防受骗

## Python 视觉程序

视觉程序采用七月初赛版。在仓库根目录用 Python 3.10 创建并激活虚拟环境后运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

扫码优先使用 pyzbar，Ubuntu 上对应的系统库为 libzbar0。无法加载时自动使用 OpenCV 识别二维码。

### 调参和代码位置

视觉参数集中在 [vision/config.py](vision/config.py)。先检查串口和两路摄像头路径，再根据分辨率调整检测区域、颜色范围和稳定帧数。改动配置后重启程序。

| 文件 | 职责 |
| --- | --- |
| `july.py` | 串口指令调度及任务状态 |
| `hardware.py`、`qr.py` | 串口封包、摄像头和任务码读取 |
| `detection.py`、`turntable.py` | 颜色识别、位置稳定判断和转盘抓取 |
| `rings.py`、`boundary.py` | 色环与码垛定标、直线纠偏 |

指令 `9` 和 `0` 分别执行码垛粗定标和精定标，`r` 用于重启，`end` 用于结束。串口帧由 `FF`、9 字节载荷和 `FE` 组成，载荷不足时补零字节。下位机需要使用七月初赛版的指令协议。

### 单独调试视觉任务

在项目根目录激活虚拟环境后，按需运行下表中的一条命令。需要支持 OpenCV 窗口的桌面环境。调试程序不打开串口，不要求先扫码或运行其他任务。使用摄像头时请先退出占用同一设备的程序。

| 任务 | 启动命令 | 主要调参项 |
| --- | --- | --- |
| 二维码 | `python -m debug.qr` | `QR_CAMERA`、`QR_MATCHES` |
| 转盘首块 | `python -m debug.first` | `TURN_ROI`、`TURN_RADIUS`、`TURN_FRAMES` |
| 下一块 | `python -m debug.next_block` | `NEXT_ROI`、`TURN_COLORS`、`TURN_CONFIDENCE` |
| 左右取色 | `python -m debug.sides` | `LEFT_ROI`、`RIGHT_ROI`、`SCAN`、`SCAN_MORPH` |
| 换色及抓取规划 | `python -m debug.plan --first 1 --order 134` | `TURN_RETRY`、`SCAN_DELAY`、`SCAN_ATTEMPTS` |
| 抓取复核 | `python -m debug.grip --position 1 --color 4` | `GRIP_ROIS`、`GRIP_INDEX`、`PICK`、`GRIP_STABLE` |
| 色环粗定位 | `python -m debug.ring_coarse` | `JULY_WINDOW`、`JULY_COARSE` |
| 色环精定位 | `python -m debug.ring_fine` | `JULY_FINE_WINDOW`、`JULY_FINE` |
| 码垛粗定位 | `python -m debug.stack_coarse` | `STACK_WINDOW`、`JULY_STACK` |
| 码垛精定位 | `python -m debug.stack_fine` | `STACK_FINE_WINDOW`、`JULY_STACK` |
| 直线纠偏 | `python -m debug.boundary` | `LINE_ROI`、`CANNY`、`LINE_OFFSET` 等 |

所有入口共用 [vision/config.py](vision/config.py)。修改后重启对应命令即可。直线调试直接运行测角，主程序的 `LINE_ENABLED` 开关仍独立生效。按 **q** 或 **Esc** 退出。窗口显示当前检测状态，黄色框标出检测区域，彩色十字标出候选圆心，白圈表示已确认的位置。完成一轮后自动重新检测，`last output` 保留上轮结果，终端也会打印输出。

颜色码 1 至 6 依次代表红、黄、蓝、绿、黑、浅蓝。转盘和抓取使用红、绿、蓝，对应 1、4、3。`--first` 提供之前的首块颜色，规划会等到下一块颜色不同再依次扫描左右区域。`--order` 省略时取 `DEFAULT_TASK` 前三位。只调左右阈值时用 `sides` 同帧查看两侧红绿蓝像素数。`--position` 是抓取方案中的位置码，`--color` 是期望物块颜色。

每条命令都可追加 `--image 路径` 反复检测同一张照片，例如 `python -m debug.ring_fine --image ring.png`。图片按原始像素处理，建议色环精定位和直线使用 HD 图片，其他上摄像头任务使用 SD 图片。静态图可以验证位置和颜色，不能验证真实运动中的稳定性。

### 离线验证

```bash
python -m unittest discover -s tests -v
npx pyright
```
