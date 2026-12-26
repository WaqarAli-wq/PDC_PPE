"""Speed test window: runs bench.py in the background and shows its table and graphs."""
import csv
import os
import sys

import psutil
from PySide6.QtCore import QProcess, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QProgressBar,
                               QPushButton, QRadioButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

SETUPS = 5  # bench.py measures the original app + 1, 2, 4 and 6 cores in every round
VIDEOS = "Videos (*.mp4 *.mov *.avi *.mkv);;All files (*)"


def summary(rows) -> str:
    """One plain sentence from benchmark.csv: the fastest parallel setup against 1 core and the original app."""
    data = [dict(zip(rows[0], r)) for r in rows[1:]]
    original = next(d for d in data if d["setup"].startswith("original"))
    best = max((d for d in data if d["setup"].startswith("p=") and d["setup"] != "p=1"),
               key=lambda d: float(d["speedup"]))
    ratio = float(best["FPS"]) / float(original["FPS"])
    return (f"{best['setup'][2:]} cores were fastest: {best['speedup']}x the speed of 1 core, "
            f"and {ratio:.2f}x the speed of the original app.")


class SpeedTestDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Speed test")
        self.resize(1120, 730)
        self.proc = None
        self.cancelled = False

        intro = QLabel("Runs the same video on 1, 2, 4 and 6 cores and compares the speed. "
                       "Close other apps first, so they don't slow it down.")
        intro.setWordWrap(True)
        self.video = QLineEdit()
        self.video.setPlaceholderText("Choose a video with at least 32 frames")
        self.video.setReadOnly(True)
        self.browse = QPushButton("Choose video...")
        self.browse.clicked.connect(self._browse)
        self.quick = QRadioButton("Quick: 1 round, about 3 minutes")
        self.full = QRadioButton("Full: 3 rounds, about 10 minutes (use this one for the report)")
        self.quick.setChecked(True)
        self.quick.toggled.connect(self._show_results)
        self.start_btn = QPushButton("Start speed test")
        self.start_btn.setObjectName("primary")
        self.start_btn.setEnabled(False)
        self.start_btn.clicked.connect(self.start)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel)
        self.cancel_btn.hide()
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setMaximumHeight(8)
        self.bar.hide()
        self.message = QLabel()
        self.message.setWordWrap(True)

        self.headline = QLabel()
        self.headline.setStyleSheet("font-size:16px; font-weight:bold; padding-top:14px;")
        self.headline.setWordWrap(True)
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setFixedHeight(230)
        self.chart = QLabel()
        self.chart.setAlignment(Qt.AlignCenter)
        self.folder_btn = QPushButton("Open results folder")
        self.folder_btn.clicked.connect(lambda: open_path(self._results_dir()))

        pick, run, foot = QHBoxLayout(), QHBoxLayout(), QHBoxLayout()
        pick.addWidget(self.video, 1)
        pick.addWidget(self.browse)
        run.addWidget(self.start_btn)
        run.addWidget(self.cancel_btn)
        run.addWidget(self.message, 1)
        foot.addWidget(self.folder_btn)
        foot.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(9)
        lay.addWidget(intro)
        lay.addLayout(pick)
        lay.addWidget(self.quick)
        lay.addWidget(self.full)
        lay.addLayout(run)
        lay.addWidget(self.bar)
        lay.addWidget(self.headline)
        lay.addWidget(self.table)
        lay.addWidget(self.chart)
        lay.addStretch(1)
        lay.addLayout(foot)
        if os.path.exists("results/benchmark.csv"):
            self.full.setChecked(True)  # show the results that already exist
        self._show_results()

    def _results_dir(self) -> str:
        return "results/quick" if self.quick.isChecked() else "results"

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a video for the speed test", "", VIDEOS)
        if path:
            self.set_video(path)

    def set_video(self, path: str):
        self.video.setText(path)
        self.start_btn.setEnabled(True)

    def _set_running(self, on: bool):
        for w in (self.browse, self.quick, self.full):
            w.setEnabled(not on)
        self.start_btn.setVisible(not on)
        self.cancel_btn.setVisible(on)
        self.bar.setVisible(on)

    def start(self):
        self.rounds = 1 if self.quick.isChecked() else 3
        self.done, self.output, self.cancelled = 0, "", False
        self.bar.setRange(0, self.rounds * SETUPS)
        self.bar.setValue(0)
        self.message.setText("Starting...")
        self._set_running(True)
        self.headline.setText("Test running. New results appear here when it finishes.")
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyRead.connect(self._read)
        self.proc.finished.connect(self._finished)
        self.proc.errorOccurred.connect(self._process_error)
        self.proc.start(sys.executable, ["-u", "bench.py", self.video.text(), "--rounds", str(self.rounds),
                                         "--out", self._results_dir()])

    def _read(self):
        self.output += bytes(self.proc.readAll()).decode("utf-8", "replace")
        self.done = sum(line.startswith("round ") for line in self.output.splitlines())
        self.bar.setValue(self.done)
        self.message.setText(f"Testing: {self.done} of {self.rounds * SETUPS} runs finished")

    def _process_error(self, error):
        if error == QProcess.FailedToStart:  # finished() is not sent in this case
            self._set_running(False)
            self.message.setText(f"Could not start the speed test: {self.proc.errorString()}")

    def _finished(self, code: int, _status):
        self._set_running(False)
        if self.cancelled:
            self._show_results()
            self.message.setText("Cancelled. The earlier results were kept.")
        elif code:
            lines = [x for x in self.output.splitlines() if x.strip()]
            reason = next((x for x in lines if x.startswith("Video needs")), lines[-1] if lines else "unknown error")
            self._show_results()
            self.message.setText(f"The speed test failed: {reason}")
        else:
            self.message.setText("Finished.")
            self._show_results()

    def cancel(self):
        """Stops the test and every process it started (on Windows, children outlive a killed parent)."""
        if self.proc and self.proc.state() != QProcess.NotRunning:
            self.cancelled = True
            try:
                root = psutil.Process(self.proc.processId())
                family = [root, *root.children(recursive=True)]
            except psutil.NoSuchProcess:
                family = []
            for p in family:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            self.proc.waitForFinished(5000)

    def _show_results(self):
        folder = self._results_dir()
        found = os.path.exists(f"{folder}/benchmark.csv")
        for w in (self.table, self.chart, self.folder_btn):
            w.setVisible(found)
        if not found:
            kind = "quick" if self.quick.isChecked() else "full"
            self.headline.setText(f"No {kind} results yet. Choose a video and start the test.")
            return
        with open(f"{folder}/benchmark.csv", newline="") as f:
            rows = list(csv.reader(f))
        self.headline.setText(summary(rows))
        names = {"original app (serial)": "Original app"}
        self.table.setColumnCount(len(rows[0]))
        self.table.setRowCount(len(rows) - 1)
        self.table.setHorizontalHeaderLabels([h.replace(" (", "\n(").replace("delay per", "delay per\n")
                                              for h in rows[0]])
        for r, row in enumerate(rows[1:]):
            for c, value in enumerate(row):
                if c == 0:
                    n = value[2:]
                    value = names.get(value, f"{n} core{'s' if n != '1' else ''}")
                self.table.setItem(r, c, QTableWidgetItem(value or "-"))
        self.chart.setPixmap(QPixmap(f"{folder}/speedup.png").scaledToWidth(1070, Qt.SmoothTransformation))

    def reject(self):  # Esc or the window's X
        self.cancel()
        super().reject()


def open_path(path: str) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(path)))
