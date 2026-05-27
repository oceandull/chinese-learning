# Chinese Character Learning App — CLAUDE.md

## Project Overview

A single-file PyQt6 desktop application that teaches children to write Chinese characters. The app displays a character with pinyin and meaning, lets the child write it on paper, then uses the webcam to capture the handwriting and sends it to **OpenAI GPT-4o** (vision) for evaluation and feedback in Chinese.

> **Note:** The module docstring says "Claude's vision API" — this is outdated. The actual implementation uses `openai.OpenAI()` with `gpt-4o`.

---

## Repository Structure

```
chinese-learning/
├── chinese_learning.py   # Entire application (~438 lines)
├── requirements.txt      # Python dependencies
└── .gitignore
```

This is intentionally a single-file project. Do not split it into multiple files unless the file grows substantially.

---

## Setup and Running

### Prerequisites

```bash
pip install -r requirements.txt
# openai, opencv-python, pillow, PyQt6
```

### Required Environment Variable

```bash
export OPENAI_API_KEY="sk-..."
```

The app will display a Chinese-language error message if the key is missing or invalid (`"API密钥错误，请检查 OPENAI_API_KEY。"`).

### Running

```bash
python3 chinese_learning.py
```

Fixed window size: **820 × 680 px**.

---

## Architecture

### Threading Model

The app uses two `QThread` subclasses to keep the GUI responsive:

| Class | Purpose | Signal |
|---|---|---|
| `CameraThread` | Continuously reads webcam frames via OpenCV | `frame_ready(object)` emits a numpy BGR frame |
| `EvalWorker` | Calls OpenAI API with the captured frame | `done(dict)` emits `{"correct": bool, "feedback": str}` |

Camera is always stopped (`.stop()` / `.wait()`) before starting a new one or navigating away.

### UI: Three-Page Stacked Widget

`App._build_ui()` creates a `QStackedWidget` (`self.stack`) with three pages at fixed indices:

| Index | Page | Method |
|---|---|---|
| 0 | Study — shows character, pinyin, meaning | `_build_study_page()` |
| 1 | Camera — live video feed + capture button | `_build_camera_page()` |
| 2 | Result — correct/incorrect feedback | `_build_result_page()` |

Navigation: `self.stack.setCurrentIndex(n)`.

### Word Bank

`WORDS` (lines 26–49) is a hardcoded list of 20 dicts:

```python
{"character": "水", "pinyin": "shuǐ", "meaning": "水（水）"}
```

`_next_word()` picks randomly with `random.choice(WORDS)`. Multi-character entries (e.g., `"你好"`) are fully supported — the AI prompt explicitly counts required characters.

### OpenAI Vision Prompt

`EvalWorker.run()` encodes the captured frame as JPEG (quality 85) → base64 and sends it to `gpt-4o` with a structured prompt that:
1. Specifies the exact target character(s) and count
2. Requires **all** characters to be present and recognisable
3. Asks for a JSON response: `{"correct": bool, "feedback": "<15 Chinese chars"}`

The response is extracted with `re.search(r"\{.*?\}", text, re.DOTALL)` to handle any surrounding prose.

---

## Color Constants

Defined as class attributes on `App`:

```python
BG         = "#FFF8E7"   # warm beige background
RED        = "#C0392B"   # primary action buttons
BLUE       = "#2980B9"   # secondary / next buttons
GREEN      = "#27AE60"   # success / hint text
ORANGE     = "#E67E22"   # retry button
GRAY       = "#95A5A6"   # skip / back buttons
CORRECT_BG = "#D5F5E3"   # result page background (correct)
WRONG_BG   = "#FDEBD0"   # result page background (wrong)
```

---

## Platform Note — Camera Backend

`CameraThread.run()` uses `cv2.CAP_AVFOUNDATION` (line 128), which is **macOS-only**. On Linux or Windows, change to `cv2.VideoCapture(0)` (no backend flag) or `cv2.CAP_V4L2` for Linux.

---

## Key Methods Reference

| Method | Description |
|---|---|
| `App._next_word()` | Picks a random word, updates study page labels, shows page 0 |
| `App._start_camera()` | Stops any running camera, starts `CameraThread`, shows page 1 |
| `App._on_frame(frame)` | Slot: converts BGR frame to `QPixmap` and updates `video_lbl` |
| `App._stop_camera()` | Stops `CameraThread` and clears `current_frame` |
| `App._capture()` | Copies current frame, stops camera, launches `EvalWorker` |
| `App._show_result(result)` | Renders correct/wrong result on page 2 |
| `App._btn(text, colour, slot)` | Factory for styled `QPushButton` |
| `App._label(text, size, colour)` | Factory for styled `QLabel` |
| `App._status(msg)` | Updates bottom status bar |

---

## Development Conventions

- **Single file:** Keep all code in `chinese_learning.py`.
- **Chinese UI strings:** All user-visible text is in Chinese. Keep it that way. Error messages are also in Chinese.
- **No persistence:** The app has no database or file I/O. Word history and results are ephemeral by design.
- **No tests:** There is no test suite. Manual testing via the GUI is the only verification method.
- **No CI/CD:** No GitHub Actions or other automation is configured.
- **Dependency versions:** `requirements.txt` is intentionally unpinned. Only add version pins if a breaking change is known.
- **Font:** `"PingFang SC"` is used for Chinese characters (macOS). On other platforms it falls back to system defaults gracefully — do not hard-code alternatives.

---

## Adding New Words

Append a dict to the `WORDS` list (lines 26–49):

```python
{"character": "地", "pinyin": "dì", "meaning": "大地"},
```

Multi-character entries work automatically — the AI prompt counts characters from `len(target)`.

---

## Common Pitfalls

- **Camera doesn't start on Linux:** Replace `cv2.CAP_AVFOUNDATION` with `cv2.VideoCapture(0)` at line 128.
- **Blank camera feed:** The 20-frame warmup (lines 131–133) is intentional; the first frames from some webcams are empty.
- **API returns non-JSON:** The regex fallback at line 105–108 catches this and returns a safe default.
- **`closeEvent`:** Always calls `_stop_camera()` to prevent the camera thread from outliving the window.
