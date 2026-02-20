#!/usr/bin/env python3
"""
Chinese Character Learning App
Shows a character, opens the camera, and uses Claude's vision API
to check if the child's handwriting matches the target.

Requirements: pip install anthropic opencv-python PyQt6
"""

import base64
import json
import re
import sys

import openai
import cv2
import time
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPalette, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QFrame, QLabel, QMainWindow, QPushButton,
    QSizePolicy, QStackedWidget, QVBoxLayout, QHBoxLayout, QWidget,
)

# ── Word bank ──────────────────────────────────────────────────────────────
WORDS = [
    # Basic single characters
    {"character": "水", "pinyin": "shuǐ",    "meaning": "水（水）"},
    {"character": "火", "pinyin": "huǒ",     "meaning": "火"},
    {"character": "山", "pinyin": "shān",    "meaning": "山"},
    {"character": "木", "pinyin": "mù",      "meaning": "木头"},
    {"character": "日", "pinyin": "rì",      "meaning": "太阳／日"},
    {"character": "月", "pinyin": "yuè",     "meaning": "月亮"},
    {"character": "人", "pinyin": "rén",     "meaning": "人"},
    {"character": "大", "pinyin": "dà",      "meaning": "大"},
    {"character": "小", "pinyin": "xiǎo",    "meaning": "小"},
    {"character": "中", "pinyin": "zhōng",   "meaning": "中间／中国"},
    {"character": "好", "pinyin": "hǎo",     "meaning": "好"},
    {"character": "爱", "pinyin": "ài",      "meaning": "爱"},
    {"character": "家", "pinyin": "jiā",     "meaning": "家"},
    {"character": "学", "pinyin": "xué",     "meaning": "学习"},
    {"character": "手", "pinyin": "shǒu",    "meaning": "手"},
    {"character": "口", "pinyin": "kǒu",     "meaning": "嘴巴"},
    # Common words / phrases
    {"character": "你好",  "pinyin": "nǐ hǎo",    "meaning": "你好"},
    {"character": "谢谢",  "pinyin": "xiè xiè",   "meaning": "谢谢"},
    {"character": "再见",  "pinyin": "zài jiàn",  "meaning": "再见"},
    {"character": "中文",  "pinyin": "zhōng wén", "meaning": "中文"},
]


# ── Worker thread for Claude API call ─────────────────────────────────────
class EvalWorker(QThread):
    done = pyqtSignal(dict)

    def __init__(self, frame, word):
        super().__init__()
        self.frame = frame
        self.word  = word

    def run(self):
        try:
            _, buf = cv2.imencode(".jpg", self.frame,
                                  [cv2.IMWRITE_JPEG_QUALITY, 85])
            b64 = base64.standard_b64encode(buf.tobytes()).decode()
            target  = self.word["character"]
            meaning = self.word["meaning"]

            client   = openai.OpenAI()
            response = client.chat.completions.create(
                model="gpt-4o",
                max_tokens=256,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}",
                            },
                        },
                        {
                            "type": "text",
                            "text": (
                                f'A child is learning Chinese. '
                                f'They were asked to write ALL of these character(s): "{target}" on paper.\n\n'
                                f'The target has {len(target)} character(s). '
                                "Every single character must be present and recognisable to count as correct. "
                                "If even one character is missing or wrong, mark it as incorrect.\n\n"
                                "Look at the handwriting in this photo and decide:\n"
                                "- Are ALL the required characters written and recognisable?\n"
                                "- Give one short, friendly feedback sentence IN CHINESE for a child "
                                "(under 15 Chinese characters). If incomplete, mention how many are missing.\n\n"
                                "Reply ONLY with valid JSON, no other text:\n"
                                '{"correct": true, "feedback": "写得很棒！"}\n'
                                "or\n"
                                '{"correct": false, "feedback": "加油！还差一个字哦。"}'
                            ),
                        },
                    ],
                }],
            )

            text  = response.choices[0].message.content or ""
            match = re.search(r"\{.*?\}", text, re.DOTALL)
            result = json.loads(match.group()) if match else {
                "correct": False,
                "feedback": "无法识别图片，请重试。",
            }
        except openai.AuthenticationError:
            result = {"correct": False,
                      "feedback": "API密钥错误，请检查 OPENAI_API_KEY。"}
        except Exception as exc:
            result = {"correct": False, "feedback": f"出错了：{exc}"}

        self.done.emit(result)


# ── Camera thread ─────────────────────────────────────────────────────────
class CameraThread(QThread):
    frame_ready = pyqtSignal(object)   # emits a numpy frame

    def __init__(self):
        super().__init__()
        self._running = False

    def run(self):
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
        self._running = True
        # warm-up: discard early empty frames
        for _ in range(20):
            cap.read()
            time.sleep(0.05)
        while self._running:
            ret, frame = cap.read()
            if ret:
                self.frame_ready.emit(frame)
            else:
                time.sleep(0.01)
        cap.release()

    def stop(self):
        self._running = False
        self.wait()


# ── Main window ────────────────────────────────────────────────────────────
class App(QMainWindow):
    # Colours
    BG         = "#FFF8E7"
    RED        = "#C0392B"
    BLUE       = "#2980B9"
    GREEN      = "#27AE60"
    ORANGE     = "#E67E22"
    GRAY       = "#95A5A6"
    CORRECT_BG = "#D5F5E3"
    WRONG_BG   = "#FDEBD0"

    def __init__(self):
        super().__init__()
        self.setWindowTitle("学写汉字")
        self.setFixedSize(820, 680)
        self._set_bg(self.BG)

        self.current_word   = None
        self.camera_thread  = None
        self.current_frame  = None
        self.worker         = None

        self._build_ui()
        self._next_word()

    def _set_bg(self, colour: str):
        pal = self.palette()
        pal.setColor(QPalette.ColorRole.Window, QColor(colour))
        self.setPalette(pal)
        self.setAutoFillBackground(True)

    # ── Helpers ────────────────────────────────────────────────────────────

    def _btn(self, text: str, colour: str, slot, size: int = 14) -> QPushButton:
        b = QPushButton(text)
        b.setFont(QFont("Helvetica", size, QFont.Weight.Bold))
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setStyleSheet(
            f"QPushButton {{ background-color: {colour}; color: white; "
            f"border-radius: 8px; padding: 10px 20px; }} "
            f"QPushButton:disabled {{ background-color: #aaa; }}"
        )
        b.clicked.connect(slot)
        return b

    def _label(self, text: str, size: int, colour: str,
               bold: bool = False, wrap: bool = False) -> QLabel:
        lbl = QLabel(text)
        lbl.setFont(QFont("PingFang SC", size,
                          QFont.Weight.Bold if bold else QFont.Weight.Normal))
        lbl.setStyleSheet(f"color: {colour}; background: transparent;")
        lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        if wrap:
            lbl.setWordWrap(True)
        return lbl

    # ── Build UI ───────────────────────────────────────────────────────────

    def _build_ui(self):
        root = QWidget()
        root.setStyleSheet(f"background-color: {self.BG};")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Title
        title = self._label("学写汉字", 22, self.RED, bold=True)
        title.setContentsMargins(0, 18, 0, 4)
        outer.addWidget(title)

        # Stacked pages
        self.stack = QStackedWidget()
        self.stack.setStyleSheet(f"background-color: {self.BG};")
        outer.addWidget(self.stack, stretch=1)

        # Status bar
        self.status_lbl = QLabel("  ")
        self.status_lbl.setFont(QFont("Helvetica", 11))
        self.status_lbl.setStyleSheet("background: #ECF0F1; color: #555; padding: 4px;")
        outer.addWidget(self.status_lbl)

        self._build_study_page()
        self._build_camera_page()
        self._build_result_page()

    def _build_study_page(self):
        page = QWidget()
        page.setStyleSheet(f"background-color: {self.BG};")
        lay  = QVBoxLayout(page)
        lay.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        lay.setSpacing(6)
        lay.setContentsMargins(30, 10, 30, 10)

        # Large character box
        self.char_lbl = QLabel("")
        self.char_lbl.setFont(QFont("PingFang SC", 108, QFont.Weight.Normal))
        self.char_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.char_lbl.setFixedSize(300, 220)
        self.char_lbl.setStyleSheet(
            "background: white; border: 2px solid #ccc; border-radius: 8px;"
        )
        lay.addWidget(self.char_lbl, alignment=Qt.AlignmentFlag.AlignHCenter)

        self.pinyin_lbl  = self._label("", 22, "#7F8C8D")
        self.meaning_lbl = self._label("", 18, self.BLUE, bold=True)
        lay.addWidget(self.pinyin_lbl)
        lay.addWidget(self.meaning_lbl)

        hint = self._label(
            "✍   在纸上写出这个字，然后点击扫描！", 13, self.GREEN)
        hint.setContentsMargins(0, 10, 0, 10)
        lay.addWidget(hint)

        row = QHBoxLayout()
        row.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        row.addWidget(self._btn("📷   扫描我的字", self.RED,  self._start_camera))
        row.addSpacing(16)
        row.addWidget(self._btn("⏭   跳过",       self.GRAY, self._next_word))
        lay.addLayout(row)

        self.stack.addWidget(page)   # index 0

    def _build_camera_page(self):
        page = QWidget()
        page.setStyleSheet(f"background-color: {self.BG};")
        lay  = QVBoxLayout(page)
        lay.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        lay.setSpacing(6)
        lay.setContentsMargins(30, 10, 30, 10)

        lay.addWidget(self._label(
            "把写好的字举到摄像头前", 15, "#2C3E50"))

        self.cam_reminder = self._label("", 28, self.RED, bold=True)
        lay.addWidget(self.cam_reminder)

        self.video_lbl = QLabel()
        self.video_lbl.setFixedSize(480, 360)
        self.video_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_lbl.setStyleSheet("background: black; border-radius: 6px;")
        lay.addWidget(self.video_lbl, alignment=Qt.AlignmentFlag.AlignHCenter)

        row = QHBoxLayout()
        row.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.capture_btn = self._btn(
            "✅   拍照检查", self.GREEN, self._capture)
        row.addWidget(self.capture_btn)
        row.addSpacing(16)
        row.addWidget(self._btn("← 返回", self.GRAY, self._back))
        lay.addLayout(row)

        self.stack.addWidget(page)   # index 1

    def _build_result_page(self):
        self.result_page = QWidget()
        self.result_page.setStyleSheet(f"background-color: {self.BG};")
        lay = QVBoxLayout(self.result_page)
        lay.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter)
        lay.setSpacing(6)
        lay.setContentsMargins(40, 20, 40, 20)

        self.res_icon   = self._label("", 72, "#333")
        self.res_title  = self._label("", 26, "#333", bold=True)
        self.res_detail = self._label("", 14, "#555", wrap=True)
        self.res_detail.setMaximumWidth(600)

        lay.addWidget(self.res_icon)
        lay.addWidget(self.res_title)
        lay.addSpacing(6)
        lay.addWidget(self.res_detail, alignment=Qt.AlignmentFlag.AlignHCenter)
        lay.addSpacing(16)

        row = QHBoxLayout()
        row.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        row.addWidget(self._btn("下一个字 →",    self.BLUE,   self._next_word))
        row.addSpacing(16)
        row.addWidget(self._btn("🔄  再试一次",  self.ORANGE, self._start_camera))
        lay.addLayout(row)

        self.stack.addWidget(self.result_page)  # index 2

    # ── Study screen ───────────────────────────────────────────────────────

    def _next_word(self):
        import random
        self._stop_camera()
        self.current_word = random.choice(WORDS)
        w = self.current_word
        self.char_lbl.setText(w["character"])
        self.pinyin_lbl.setText(w["pinyin"])
        self.meaning_lbl.setText(w["meaning"])
        self.stack.setCurrentIndex(0)
        self._status(f"汉字：{w['character']}  ·  {w['meaning']}")

    # ── Camera screen ──────────────────────────────────────────────────────

    def _start_camera(self):
        self._stop_camera()
        w = self.current_word
        self.cam_reminder.setText(f"目标：{w['character']}  （{w['meaning']}）")
        self.current_frame = None
        self.capture_btn.setEnabled(True)
        self.capture_btn.setText("✅   拍照检查")
        self.video_lbl.setText("摄像头启动中…")
        self.stack.setCurrentIndex(1)

        self.camera_thread = CameraThread()
        self.camera_thread.frame_ready.connect(self._on_frame)
        self.camera_thread.start()

    def _on_frame(self, frame):
        self.current_frame = frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(img).scaled(
            480, 360,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_lbl.setText("")
        self.video_lbl.setPixmap(pix)

    def _stop_camera(self):
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread = None
        self.current_frame = None

    def _back(self):
        self._stop_camera()
        self.stack.setCurrentIndex(0)

    # ── Capture + evaluate ─────────────────────────────────────────────────

    def _capture(self):
        if self.current_frame is None:
            return
        self.capture_btn.setEnabled(False)
        self.capture_btn.setText("检查中…")
        self._status("正在发送给AI评估…")
        frame = self.current_frame.copy()
        self._stop_camera()

        self.worker = EvalWorker(frame, self.current_word)
        self.worker.done.connect(self._show_result)
        self.worker.start()

    # ── Result screen ──────────────────────────────────────────────────────

    def _show_result(self, result: dict):
        correct  = result.get("correct", False)
        feedback = result.get("feedback", "")
        bg = self.CORRECT_BG if correct else self.WRONG_BG

        self.result_page.setStyleSheet(f"background-color: {bg};")
        self.res_icon.setText("🎉" if correct else "💪")
        self.res_title.setText(
            "正确！太棒了！" if correct else "继续加油！")
        self.res_title.setStyleSheet(
            f"color: {self.GREEN if correct else self.ORANGE}; "
            "background: transparent; font-weight: bold;")
        self.res_detail.setText(feedback)

        self.capture_btn.setEnabled(True)
        self.capture_btn.setText("✅   拍照检查")
        self.stack.setCurrentIndex(2)
        c = self.current_word["character"]
        self._status(
            "正确！继续下一个字吧。" if correct
            else f"目标是：{c}  （{self.current_word['meaning']}）"
        )

    # ── Helpers ────────────────────────────────────────────────────────────

    def _status(self, msg: str):
        self.status_lbl.setText(f"  {msg}")

    def closeEvent(self, event):
        self._stop_camera()
        super().closeEvent(event)


# ── Entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = App()
    window.show()
    sys.exit(app.exec())
