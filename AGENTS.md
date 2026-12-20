# Repository Guidelines

## Project Structure

- `main.py` starts the robot’s vision loop in `vision/july.py`. Keep camera and serial access in `vision/hardware.py` and device settings and detection thresholds in `vision/config.py`.
- `debug/` contains tools for tuning individual tasks. See `debug/使用方法.md` for commands. Offline regression tests live in `tests/test_vision.py`.
- `yyb_stm32/` contains the STM32 firmware. Open `yyb_stm32/USER/Template.uvprojx` in Keil µVision to build it.
- `PCB/` holds board designs. `model/` contains SolidWorks parts and assemblies, and the repository root contains the STEP assembly.

## Setup and Development

From the repository root, create the Python 3.10 environment expected by Pyright and install the pinned dependencies.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

- Run `python main.py` on the robot after checking the camera paths, serial port, and baud rate in `vision/config.py` against the hardware.
- Run `python -m debug.ring_coarse` with the camera connected to inspect ring localization. Restart the tool after changing thresholds.
- Run `pyright` if installed to check types using the repository’s standard configuration.

## Coding Style and Naming

Use four spaces for Python indentation, `snake_case` for functions and modules, `PascalCase` for classes, and `UPPER_CASE` for constants. Follow existing type hints. Specify image regions as `(x, y, width, height)` in pixels from the top left. Keep HSV thresholds in red, green, blue order.

### Required Google-Style Comments

All new or modified code must include Google-style documentation in Chinese. For Python modules, classes, and functions, start docstrings with a one-line summary. After a blank line, use `Args:`, `Returns:`, and `Raises:` where applicable. For STM32 C functions, place a comment above the declaration describing purpose, parameters, return values, and hardware side effects. Use inline comments to explain non-obvious decisions.

## Testing

Run `python -m unittest discover -s tests -v` for the offline suite. Name files `test_*.py` and methods `test_*`. Use synthetic OpenCV images for detection cases and mock hardware calls. Add regression cases for changed behavior, especially target coordinates and serial packets. No numeric coverage threshold is configured.

## Commits and Pull Requests

Recent commits use short Chinese summaries with prefixes such as `refactor:` and `debug:`. Keep each commit focused. In pull requests, describe the behavior change, link related issues, and report offline and hardware checks separately. For tuning changes, include before-and-after frames captured under comparable lighting.
