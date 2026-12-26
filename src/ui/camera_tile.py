from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QSizePolicy, QToolButton,
                               QVBoxLayout, QWidget)

from src import parallel
from src.camera import SOURCE_LABELS, CameraConfig
from src.features import FEATURES


class VideoView(QLabel):
    """Shows the latest frame scaled to fit, keeping the aspect ratio."""

    double_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(240, 135)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setStyleSheet("background:#000; color:#777;")
        self._img = None

    def set_image(self, img: QImage):
        self._img = img
        self._redraw()

    def resizeEvent(self, e):
        self._redraw()
        super().resizeEvent(e)

    def mouseDoubleClickEvent(self, e):
        self.double_clicked.emit()

    def _redraw(self):
        if self._img is not None:
            self.setPixmap(QPixmap.fromImage(self._img).scaled(self.size(), Qt.KeepAspectRatio,
                                                               Qt.SmoothTransformation))


class FullscreenView(QWidget):
    """One camera filling the screen. Esc or double-click to exit."""

    closed = Signal()

    def __init__(self, title: str):
        super().__init__()
        self.setWindowTitle(title)
        self.setStyleSheet("background:#000;")
        self.view = VideoView()
        self.view.double_clicked.connect(self.close)
        hint = QLabel(f"{title}   -   press Esc or double-click to exit full screen")
        hint.setStyleSheet("color:#aaa; padding:6px; background:#111;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(hint)
        lay.addWidget(self.view, 1)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.close()

    def closeEvent(self, e):
        self.closed.emit()
        super().closeEvent(e)


def _tool(text: str, tip: str) -> QToolButton:
    b = QToolButton()
    b.setText(text)
    b.setToolTip(tip)
    b.setAccessibleName(tip)
    b.setCursor(Qt.PointingHandCursor)
    return b


class CameraTile(QFrame):
    minimize_requested = Signal(str)
    remove_requested = Signal(str)
    features_requested = Signal(str)
    start_requested = Signal(str)
    stop_requested = Signal(str)
    cores_changed = Signal(str)
    watch_requested = Signal(str)
    fullscreen_changed = Signal(str, bool)  # so the worker can send full-resolution frames

    def __init__(self, cfg: CameraConfig):
        super().__init__()
        self.cfg = cfg
        self.active_alerts = 0
        self.fullscreen: FullscreenView = None
        self.setObjectName("tile")
        self._set_border(False)

        self.title = QLabel(f"<b>{cfg.name}</b>")
        self.title.setToolTip(f"{SOURCE_LABELS[cfg.kind]}: {cfg.source}")
        self.status = QLabel("Ready")
        self.status.setStyleSheet("color:#9aa4af;")
        self.fps = QLabel("")
        self.fps.setStyleSheet("color:#9aa4af;")
        self.badge = QLabel("")
        self.badge.setStyleSheet("background:#e5534b; color:white; border-radius:8px; padding:0 6px;")
        self.badge.hide()
        self.chips = QLabel("")
        self.chips.setStyleSheet("color:#c9a227;")

        b_feat = _tool("⚙", "Choose features for this camera")
        b_min = _tool("–", "Minimize")
        b_full = _tool("⛶", "Full screen")
        b_close = _tool("✕", "Remove camera" if cfg.is_live else "Close")
        b_feat.clicked.connect(lambda: self.features_requested.emit(cfg.id))
        b_min.clicked.connect(lambda: self.minimize_requested.emit(cfg.id))
        b_full.clicked.connect(self.open_fullscreen)
        b_close.clicked.connect(lambda: self.remove_requested.emit(cfg.id))

        head = QHBoxLayout()
        head.setContentsMargins(8, 4, 4, 4)
        head.setSpacing(10)
        head.addWidget(self.title)
        head.addWidget(self.status)
        head.addStretch(1)
        head.addWidget(self.chips)
        head.addWidget(self.badge)
        head.addWidget(self.fps)
        for b in (b_feat, b_min, b_full, b_close):
            head.addWidget(b)

        self.view = VideoView()
        self.view.setText("Choose the cores below, then press Start")
        self.view.double_clicked.connect(self.open_fullscreen)
        self.progress = QProgressBar()
        self.progress.setMaximumHeight(6)
        self.progress.setTextVisible(False)
        self.progress.setVisible(not cfg.is_live)

        self.cores = QComboBox()
        for n in range(1, parallel.CORES + 1):
            self.cores.addItem(parallel.mode_name(n), n)
        self.cores.addItem("Original (serial)", 0)
        self.cores.setCurrentIndex(self.cores.findData(cfg.workers))
        self.cores.setAccessibleName(f"Cores for {cfg.name}")
        self.cores.setToolTip("How many CPU cores check this video")
        self.cores.currentIndexChanged.connect(self._cores_picked)
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(lambda: self.start_requested.emit(cfg.id))
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(lambda: self.stop_requested.emit(cfg.id))
        self.stop_btn.hide()
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.watch_btn = QPushButton("Watch result")
        self.watch_btn.clicked.connect(lambda: self.watch_requested.emit(cfg.id))
        self.watch_btn.hide()
        controls = QHBoxLayout()
        controls.setContentsMargins(10, 6, 8, 6)
        controls.setSpacing(8)
        controls.addWidget(QLabel("Run on"))
        for b in (self.cores, self.start_btn, self.stop_btn):
            controls.addWidget(b)
        controls.addWidget(self.message, 1)
        controls.addWidget(self.watch_btn)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 1)
        lay.setSpacing(0)
        lay.addLayout(head)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.progress)
        lay.addLayout(controls)
        self.set_features(cfg.features)

    # ---- updates from the worker ----
    def on_frame(self, img: QImage):
        self.view.set_image(img)
        if self.fullscreen:
            self.fullscreen.view.set_image(img)

    def on_status(self, text: str):
        if text.startswith("Error"):  # long messages go in the bar below, where they can wrap
            self.message.setText(text)
            text = "Error"
        self.status.setText(text)
        self.status.setStyleSheet("color:#e5534b;" if text.startswith(("Error", "Reconnect")) else "color:#9aa4af;")

    def set_running(self, on: bool):
        self.start_btn.setVisible(not on)
        self.stop_btn.setVisible(on)
        self.cores.setEnabled(not on)
        if on:
            self.message.clear()
            self.watch_btn.hide()
            self.progress.setValue(0)
            self.fps.clear()

    def show_done(self, text: str, saved: bool):
        self.message.setText(text)
        self.watch_btn.setVisible(saved)

    def _cores_picked(self):
        self.cfg.workers = self.cores.currentData()
        self.cores_changed.emit(self.cfg.id)

    def on_fps(self, fps: float):
        self.fps.setText(f"{fps:.1f} FPS")

    def on_progress(self, cur: int, total: int):
        if total:
            self.progress.setMaximum(total)
            self.progress.setValue(cur)

    def set_features(self, keys):
        self.cfg.features = list(keys)
        self.chips.setText("  ".join(FEATURES[k].title for k in keys if k in FEATURES) or "no features")

    def set_alert_count(self, n: int):
        self.active_alerts = n
        self.badge.setText(f"{n} alert{'s' if n != 1 else ''}")
        self.badge.setVisible(n > 0)
        self._set_border(n > 0)

    def _set_border(self, alarm: bool):
        color = "#e5534b" if alarm else "#2d333b"
        self.setStyleSheet(f"#tile {{ border:2px solid {color}; border-radius:6px; background:#161b22; }}")

    def open_fullscreen(self):
        if self.fullscreen is None:
            self.fullscreen = FullscreenView(self.cfg.name)
            self.fullscreen.closed.connect(self._fullscreen_closed)
            if self.view._img is not None:
                self.fullscreen.view.set_image(self.view._img)
            self.fullscreen_changed.emit(self.cfg.id, True)
        self.fullscreen.showFullScreen()

    def _fullscreen_closed(self):
        self.fullscreen = None
        self.fullscreen_changed.emit(self.cfg.id, False)
