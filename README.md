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

### 离线验证

```bash
python -m unittest discover -s tests -v
npx pyright
```
