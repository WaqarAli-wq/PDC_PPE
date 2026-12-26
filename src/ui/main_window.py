import math
import os
from typing import Dict, List

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox,
                               QPushButton, QSplitter, QToolBar, QVBoxLayout, QWidget)

from src import parallel
from src.camera import FILE, CameraConfig
from src.features import Alert
from src.ui import store
from src.ui.alerts_panel import AlertsPanel
from src.ui.camera_tile import CameraTile
from src.ui.dialogs import VIDEO_FILTER, AddCameraDialog, FeaturesDialog
from src.ui.speed_test import SpeedTestDialog, open_path
from src.ui.worker import CameraWorker

STYLE = """
QMainWindow, QWidget { background:#0d1117; color:#e6edf3; font-size:13px; }
QLabel { background:transparent; }
QToolBar { background:#161b22; border-bottom:1px solid #2d333b; spacing:6px; padding:4px; }
QPushButton { background:#21262d; border:1px solid #363b42; border-radius:6px; padding:5px 12px; }
QPushButton:hover { background:#30363d; }
QPushButton:focus, QToolButton:focus, QComboBox:focus { border:1px solid #58a6ff; }
QPushButton:disabled, QComboBox:disabled { color:#6e7681; }
QPushButton#primary { background:#1f6feb; border-color:#1f6feb; color:white; font-weight:bold; }
QPushButton#primary:hover { background:#388bfd; }
QPushButton#primary:disabled { background:#21262d; border-color:#363b42; color:#6e7681; }
QToolButton { background:transparent; border:none; padding:2px 6px; font-size:15px; color:#c9d1d9; }
QToolButton:hover { background:#30363d; border-radius:4px; }
QLineEdit, QComboBox { background:#0d1117; border:1px solid #363b42; border-radius:4px; padding:4px; }
QGroupBox { border:1px solid #2d333b; border-radius:6px; margin-top:14px; padding-top:8px; }
QGroupBox::title { subcontrol-origin: margin; left:8px; padding:0 4px; }
QRadioButton::indicator { width:12px; height:12px; border:2px solid #8b949e; border-radius:8px; }
QRadioButton::indicator:checked { border-color:#1f6feb; background:#e6edf3; }
QRadioButton:disabled { color:#6e7681; }
QCheckBox:disabled { color:#6e7681; }
QProgressBar { background:#21262d; border:none; } QProgressBar::chunk { background:#1f6feb; }
QScrollArea { background:transparent; }
QTableWidget { border:1px solid #2d333b; gridline-color:#2d333b; }
QHeaderView::section { background:#161b22; border:none; padding:4px; }
QSplitter::handle { background:#2d333b; }
"""


class MainWindow(QMainWindow):
    def __init__(self, default_workers: int = 4):
        super().__init__()
        self.default_workers = default_workers
        self.setWindowTitle("SafeThread - Parallel PPE Detection")
        self.resize(1400, 850)
        self.setStyleSheet(STYLE)
        self.tiles: Dict[str, CameraTile] = {}
        self.workers: Dict[str, CameraWorker] = {}
        self.minimized: Dict[str, QPushButton] = {}

        tb = QToolBar()
        tb.setMovable(False)
        self.saved = {}           # camera id -> processed video
        self.results = {}         # camera id -> (cores, frames, seconds) of its last finished run

        def button(text, slot, primary=False):
            b = QPushButton(text)
            b.clicked.connect(slot)
            if primary:
                b.setObjectName("primary")
            return b

        tb.addWidget(button("Check a video", self.upload_video, primary=True))
        tb.addWidget(button("Add camera", self.add_camera))
        tb.addWidget(button("Compare cores", self.compare))
        tb.addSeparator()
        self.start_all_btn = button("Start all", self.start_all, primary=True)
        tb.addWidget(self.start_all_btn)
        tb.addSeparator()
        tb.addWidget(button("Speed test", self.speed_test))
        tb.addWidget(button("Saved results", self.open_outputs))
        self.summary = QLabel()
        self.summary.setStyleSheet("color:#9aa4af; padding-left:12px;")
        tb.addWidget(self.summary)
        self.addToolBar(tb)

        # camera grid + minimized bar
        self.grid = QGridLayout()
        self.grid.setSpacing(8)
        self.grid_holder = grid_holder = QWidget()
        grid_holder.setLayout(self.grid)
        self.empty = QWidget()
        title = QLabel("Check workers for helmet, vest and gloves")
        title.setStyleSheet("font-size:22px; font-weight:bold;")
        text = QLabel("Choose a site video to start. SafeThread marks each worker as safe or in violation,\n"
                      "lists the alerts on the right, and saves the checked video.\n"
                      "Compare cores runs one video twice, side by side, on different numbers of cores.")
        text.setStyleSheet("color:#9aa4af; font-size:14px;")
        text.setAlignment(Qt.AlignCenter)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(button("Check a video", self.upload_video, primary=True))
        row.addWidget(button("Compare cores", self.compare))
        row.addWidget(button("Add camera", self.add_camera))
        row.addStretch(1)
        el = QVBoxLayout(self.empty)
        el.setSpacing(14)
        el.addStretch(1)
        el.addWidget(title, 0, Qt.AlignCenter)
        el.addWidget(text, 0, Qt.AlignCenter)
        el.addLayout(row)
        el.addStretch(1)

        self.min_bar = QHBoxLayout()
        self.min_label = QLabel("Minimized:")
        self.min_label.setStyleSheet("color:#9aa4af;")
        self.min_bar.addWidget(self.min_label)
        self.min_bar.addStretch(1)
        min_holder = QWidget()
        min_holder.setLayout(self.min_bar)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 8, 8, 8)
        ll.addWidget(self.empty, 1)
        ll.addWidget(grid_holder, 1)
        ll.addWidget(min_holder)

        self.alerts = AlertsPanel()
        self.alerts.false_alarm.connect(self.on_false_alarm)
        self.alerts.confirmed.connect(lambda a: self._after_resolve(a, "confirmed"))

        split = QSplitter()
        split.addWidget(left)
        split.addWidget(self.alerts)
        split.setStretchFactor(0, 1)
        split.setSizes([1080, 320])
        self.setCentralWidget(split)

        for cfg in store.load_cameras():
            self._start(cfg, save=False)
        self._relayout()

    # ---- cameras ----
    def add_camera(self):
        dlg = AddCameraDialog(self, default_name=f"Camera {len(self.tiles) + 1}")
        if dlg.exec() and dlg.result_config:
            self._start(dlg.result_config)

    def upload_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video to check", "", VIDEO_FILTER)
        if path:
            self._start(CameraConfig(name=os.path.basename(path), kind=FILE, source=path, features=["ppe"],
                                     workers=self.default_workers))

    def compare(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video to run twice, side by side", "", VIDEO_FILTER)
        if path:
            for n in (1, min(4, parallel.CORES)):
                self._start(CameraConfig(name=os.path.basename(path), kind=FILE, source=path, features=["ppe"],
                                         workers=n))

    def _start(self, cfg: CameraConfig, save: bool = True):
        tile = CameraTile(cfg)
        tile.minimize_requested.connect(self.minimize)
        tile.remove_requested.connect(self.remove)
        tile.features_requested.connect(self.edit_features)
        tile.fullscreen_changed.connect(self._fullscreen_changed)
        tile.start_requested.connect(self.launch)
        tile.stop_requested.connect(self.stop)
        tile.cores_changed.connect(lambda _: self._save())
        tile.watch_requested.connect(lambda cam_id: open_path(self.saved[cam_id]))
        self.tiles[cfg.id] = tile
        if cfg.is_live:
            self.launch(cfg.id)  # cameras start by themselves; videos wait for Start
        self._relayout()
        if save:
            self._save()

    def launch(self, cam_id: str):
        """Start (or run again) one tile."""
        tile = self.tiles[cam_id]
        cfg = tile.cfg
        self.results.pop(cam_id, None)
        self.alerts.remove_camera(cam_id)
        self._update_badge(cam_id)
        tile.set_running(True)
        w = CameraWorker(cfg)
        w.frame_ready.connect(tile.on_frame)
        w.status.connect(tile.on_status)
        w.stats.connect(tile.on_fps)
        w.progress.connect(tile.on_progress)
        w.alert.connect(self.on_alert)
        w.finished_file.connect(lambda path, n, seconds: self._file_done(cfg, path, n, seconds))
        w.finished.connect(lambda: self._worker_ended(cam_id, w))
        self.workers[cam_id] = w
        w.start()
        self._update_start_all()

    def stop(self, cam_id: str):
        self.workers[cam_id].stop()

    def _worker_ended(self, cam_id: str, w: CameraWorker):
        if self.workers.get(cam_id) is w:
            self.tiles[cam_id].set_running(False)
        self._update_start_all()

    def _waiting(self) -> List[str]:
        return [cid for cid, t in self.tiles.items()
                if not t.cfg.is_live and not (cid in self.workers and self.workers[cid].isRunning())]

    def _update_start_all(self):
        self.start_all_btn.setEnabled(bool(self._waiting()))

    def start_all(self):
        for cid in self._waiting():
            self.launch(cid)

    def speed_test(self):
        if any(w.isRunning() for w in self.workers.values()):
            QMessageBox.information(self, "Speed test", "A camera or video is still running, which would make the "
                                    "timings wrong. Wait for it to finish or close it, then try again.")
            return
        SpeedTestDialog(self).exec()

    def open_outputs(self):
        os.makedirs("outputs", exist_ok=True)
        open_path("outputs")

    def remove(self, cam_id: str):
        cfg = self.tiles[cam_id].cfg
        if cfg.is_live and QMessageBox.question(self, "Remove camera", f"Remove “{cfg.name}”?") != QMessageBox.Yes:
            return
        if w := self.workers.pop(cam_id, None):
            w.stop()
        tile = self.tiles.pop(cam_id)
        self.results.pop(cam_id, None)
        if tile.fullscreen:
            tile.fullscreen.close()
        tile.deleteLater()
        if cam_id in self.minimized:
            self.minimized.pop(cam_id).deleteLater()
        self.alerts.remove_camera(cam_id)
        self._relayout()
        self._save()

    def minimize(self, cam_id: str):
        tile = self.tiles[cam_id]
        btn = QPushButton(f"▢  {tile.cfg.name}")
        btn.setToolTip("Restore")
        btn.clicked.connect(lambda: self.restore(cam_id))
        self.min_bar.insertWidget(self.min_bar.count() - 1, btn)
        self.minimized[cam_id] = btn
        self._relayout()

    def restore(self, cam_id: str):
        self.minimized.pop(cam_id).deleteLater()
        self._relayout()

    def edit_features(self, cam_id: str):
        tile = self.tiles[cam_id]
        dlg = FeaturesDialog(tile.cfg.name, tile.cfg.features, self)
        if dlg.exec():
            keys = dlg.selected()
            tile.set_features(keys)
            if cam_id in self.workers:
                self.workers[cam_id].set_features(keys)
            self._save()

    def _fullscreen_changed(self, cam_id: str, on: bool):
        if cam_id in self.workers:
            self.workers[cam_id].display_width = 1920 if on else 960

    def _file_done(self, cfg: CameraConfig, path: str, frames: int, seconds: float):
        if cfg.id not in self.tiles:
            return
        self.saved[cfg.id] = path
        if not path:
            return self.tiles[cfg.id].show_done(f"Played {frames} frames", False)
        self.results[cfg.id] = (self.workers[cfg.id].cfg.workers, frames, seconds)
        # every finished run of this video is compared with the slowest one
        same = {cid: r for cid, r in self.results.items()
                if self.tiles[cid].cfg.source == cfg.source and r[1] == frames}
        slow_cores, _, slow_time = max(same.values(), key=lambda r: r[2])
        for cid, (cores, n, secs) in same.items():
            text = f"<b>{secs:.1f} s</b> on {parallel.mode_name(cores)}, {n / secs:.1f} FPS"
            if secs < slow_time and cores != slow_cores:
                text += f"<br><b>{slow_time / secs:.2f}x faster</b> than {parallel.mode_name(slow_cores)}"
            self.tiles[cid].show_done(text, True)

    def _relayout(self):
        while self.grid.count():
            self.grid.takeAt(0)
        visible: List[CameraTile] = [t for cid, t in self.tiles.items() if cid not in self.minimized]
        for cid, t in self.tiles.items():
            t.setVisible(cid not in self.minimized)
        cols = max(1, math.ceil(math.sqrt(len(visible))))
        for i, t in enumerate(visible):
            self.grid.addWidget(t, i // cols, i % cols)
        self.empty.setVisible(not self.tiles)
        self.grid_holder.setVisible(bool(self.tiles))
        self.summary.setVisible(bool(self.tiles))
        self._update_start_all()
        self.min_label.setVisible(bool(self.minimized))
        live = sum(1 for t in self.tiles.values() if t.cfg.is_live)
        self.summary.setText(f"{live} camera{'s' if live != 1 else ''}  ·  "
                             f"{len(self.tiles) - live} video job{'s' if len(self.tiles) - live != 1 else ''}")

    def _save(self):
        store.save_cameras([t.cfg for t in self.tiles.values()])

    # ---- alerts ----
    def on_alert(self, alert: Alert):
        if alert.camera_id not in self.tiles:
            return
        self.alerts.add(alert)
        store.log_alert(alert, "raised")
        self._update_badge(alert.camera_id)

    def on_false_alarm(self, alert: Alert):
        if alert.camera_id in self.workers:
            self.workers[alert.camera_id].suppress(alert.feature, alert.object_id)
        self._after_resolve(alert, "false_alarm")

    def _after_resolve(self, alert: Alert, status: str):
        store.log_alert(alert, status)
        self._update_badge(alert.camera_id)

    def _update_badge(self, cam_id: str):
        if cam_id in self.tiles:
            self.tiles[cam_id].set_alert_count(self.alerts.count_for(cam_id))

    def closeEvent(self, e):
        for w in self.workers.values():
            w.stop()
        for t in self.tiles.values():
            if t.fullscreen:
                t.fullscreen.close()
        super().closeEvent(e)
