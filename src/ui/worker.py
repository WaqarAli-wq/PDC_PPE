"""One background thread per camera: read -> run features -> send frame + alerts to the UI."""
import os
import threading
import time
from collections import deque
from typing import Dict, List, Optional

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from src import parallel
from src.camera import CameraConfig, FrameSource
from src.features import Alert, Feature, make_feature

OUTPUT_DIR = "outputs/annotated_videos"


def to_qimage(bgr) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


_loading = set()  # workers still loading their models; the others wait, so side-by-side runs start together


class CameraWorker(QThread):
    frame_ready = Signal(QImage)
    status = Signal(str)
    stats = Signal(float)              # processing FPS
    progress = Signal(int, int)        # current frame, total (video files only)
    alert = Signal(object)             # Alert
    finished_file = Signal(str, int, float)   # saved output path ("" if not saved), frames, seconds

    def __init__(self, cfg: CameraConfig):
        super().__init__()
        self.cfg = cfg
        self.display_width = 960
        self._stop = threading.Event()
        self._features_wanted: List[str] = list(cfg.features)
        self._features: Dict[str, Feature] = {}
        self._cores: List[int] = []
        self._lock = threading.Lock()

    # ---- called from the UI thread ----
    def set_features(self, keys: List[str]) -> None:
        with self._lock:
            self._features_wanted = list(keys)

    def suppress(self, feature_key: str, object_id: int) -> None:
        f = self._features.get(feature_key)
        if f:
            f.suppress(object_id)

    def stop(self) -> None:
        self._stop.set()
        self.wait(15000)

    # ---- worker thread ----
    def _sync_features(self) -> bool:
        """Apply feature changes from the UI. Returns True if a feature was loaded."""
        with self._lock:
            wanted = list(self._features_wanted)
        for key in [k for k in self._features if k not in wanted]:
            self._features.pop(key).close()
        loaded = False
        for key in wanted:
            if key not in self._features:
                f = make_feature(key, self.cfg.id, self.cfg.name)
                if f and self._take_cores():
                    self.status.emit(f"Loading {f.title}...")
                    _loading.add(self)
                    try:
                        f.load(self.cfg.workers, self._cores, self._stop)
                    finally:
                        _loading.discard(self)
                    self._features[key] = f
                    loaded = True
        while loaded and _loading and not self._stop.is_set():
            self.status.emit("Ready, waiting for the other video to load...")
            time.sleep(0.1)
        return loaded

    def _take_cores(self) -> bool:
        """Wait until enough cores are free. False if stopped while waiting."""
        need = parallel.cores_needed(self.cfg.workers)
        while not self._cores and not self._stop.is_set():
            self._cores = parallel.core_pool.take(need) or []
            if not self._cores:
                self.status.emit(f"Waiting for {need} free core{'s' if need > 1 else ''}...")
                time.sleep(0.2)
        return bool(self._cores)

    def run(self) -> None:
        self.status.emit("Connecting...")
        src = FrameSource(self.cfg)
        if not src.open():
            self.status.emit(f"Error: {src.error}")
            return
        writer: Optional[cv2.VideoWriter] = None
        failed = False
        out_path = ""
        seq, frames, frames_read, t_last, n_since = -1, 0, 0, time.perf_counter(), 0
        # Pipeline: keep several frames in progress so no worker waits for the next one.
        # Live cameras use fewer, because every waiting frame adds delay.
        workers = self.cfg.workers
        depth = 1 if not workers else 2 if self.cfg.is_live else workers + 2
        first_read = 0.0                   # so the measured time leaves out loading the models
        pending = deque()                  # (frame, time, {feature key: submitted work})
        try:
            self._sync_features()
            last_status = "Waiting for video..." if self.cfg.is_live else "Processing"
            self.status.emit(last_status)
            while not self._stop.is_set():
                if self._sync_features():
                    last_status = ""  # re-show "Live" after the loading message
                    if not self.cfg.is_live:
                        self.status.emit("Processing")
                started = time.perf_counter()
                first_read = first_read or started
                frame, new_seq = src.read(seq)
                if frame is None and not self.cfg.is_live:
                    if not pending:
                        break  # end of file and every frame is finished
                elif frame is None:
                    if src.error and src.error != last_status:
                        last_status = src.error
                        self.status.emit(src.error)
                    time.sleep(0.01)
                    continue
                if self.cfg.is_live and last_status != "Live":
                    last_status = "Live"
                    self.status.emit("Live")
                if frame is not None:
                    seq = new_seq
                    frame = frame.copy() if self.cfg.is_live else frame
                    # Time of this frame: real clock for live cameras; position in the video for
                    # files (processing is slower than real time, so the clock would be wrong there)
                    t = time.time() if self.cfg.is_live else frames_read / src.fps
                    frames_read += 1
                    pending.append((frame, t, {k: f.submit(frame) for k, f in self._features.items()}))
                    # PDC 5: Pipeline parallelism
                    if self._features and len(pending) < depth:
                        continue

                frame, t, submitted = pending.popleft()
                for key, f in list(self._features.items()):
                    if key in submitted:  # not there if the feature was switched on after this frame
                        for a in f.process(frame, t, submitted[key]):
                            self.alert.emit(a)

                if not self.cfg.is_live:
                    frames += 1
                    self.progress.emit(frames, src.total_frames)
                    if self._features:
                        if writer is None:
                            os.makedirs(OUTPUT_DIR, exist_ok=True)
                            base = os.path.splitext(os.path.basename(self.cfg.source))[0]
                            mode = f"{workers}core" if workers else "serial"
                            out_path = os.path.join(OUTPUT_DIR, f"{base}_{mode}_{self.cfg.id[:4]}.mp4")
                            h, w = frame.shape[:2]
                            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (w, h))
                        writer.write(frame)
                    else:  # nothing to process: play at normal speed
                        time.sleep(max(0.0, 1.0 / src.fps - (time.perf_counter() - started)))

                h, w = frame.shape[:2]
                dw = min(self.display_width, w)
                small = cv2.resize(frame, (dw, int(h * dw / w)), interpolation=cv2.INTER_AREA)
                self.frame_ready.emit(to_qimage(small))

                n_since += 1
                now = time.perf_counter()
                if now - t_last >= 1.0:
                    self.stats.emit(n_since / (now - t_last))
                    t_last, n_since = now, 0
        except Exception as e:  # show the problem on the tile instead of crashing the app
            failed = True
            if not self._stop.is_set():
                self.status.emit(f"Error: {e}")
        finally:
            src.close()
            if writer:
                writer.release()
            seconds = time.perf_counter() - first_read
            for f in self._features.values():
                f.close()
            parallel.core_pool.give_back(self._cores)
            if self._stop.is_set():
                self.status.emit("Stopped")
            if not self.cfg.is_live and not self._stop.is_set() and not failed:
                self.status.emit("Finished")
                self.finished_file.emit(out_path, frames, seconds)
