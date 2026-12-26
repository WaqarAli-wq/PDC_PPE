"""
SafeThread engine: the PPE pipeline of src/tracker.py spread over several CPU cores.

    frame --> [person task] --> ByteTrack (in frame order) --> [pose task per person] --+
          \\-> [PPE task: helmet + vest + gloves in one model run] ----------------------+--> fuse --> Future

Every worker process is pinned to one physical core, loads all models once and takes the
next task from one shared queue, so a free core always picks up whatever work is waiting.
Frames travel through shared memory; only small results go through the queues.
"""
import multiprocessing as mp
import queue
import threading
import traceback
from concurrent.futures import Future
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import psutil

PERSON_CONF = 0.30  # same as the serial app
CORES = psutil.cpu_count(logical=False) or 1


def pin_to_core(core: int) -> None:
    """Pin this process to one physical core (SMT siblings share a core, so step over them)."""
    # PDC 2: Core pinning (CPU affinity)
    psutil.Process().cpu_affinity([core * (psutil.cpu_count() // CORES)])


def _worker(core: int, tasks, results) -> None:
    pin_to_core(core)
    import cv2
    import torch
    torch.set_num_threads(1)  # one core per worker: no inner threads fighting each other
    cv2.setNumThreads(1)
    from ultralytics import YOLO
    from src.detector import PPEDetector
    from src.pose_analyzer import PoseSafetyAnalyzer

    try:
        person_model, ppe, pose = YOLO("models/yolov8n.pt"), PPEDetector(), PoseSafetyAnalyzer()
        blank = np.zeros((640, 640, 3), np.uint8)  # first run is slow: do it before reporting ready
        person_model.predict(blank, verbose=False)
        ppe.detect(blank)
        pose.pose_model(blank, verbose=False)
    except Exception:
        results.put(("failed", None, None, traceback.format_exc()))
        return
    results.put(("ready", None, None, None))

    # PDC 6: Shared task queue (load balancing)
    while (task := tasks.get()) is not None:
        kind, job_id, arg, shm_name, shape = task
        try:
            shm = SharedMemory(shm_name)
            try:
                view = np.ndarray(shape, np.uint8, shm.buf)
                if kind == "pose":
                    _, (x1, y1, x2, y2) = arg
                    img = view[y1:y2, x1:x2].copy()
                else:
                    img = view.copy()
                del view
            finally:
                shm.close()
            if kind == "person":
                r = person_model.predict(img, classes=[0], conf=PERSON_CONF, verbose=False)[0]
                out = r.boxes.data.cpu().numpy()
            elif kind == "ppe":
                out = ppe.detect(img, conf=0.25, imgsz=1280)
            else:
                out = pose.analyze_person(img)
            results.put((kind, job_id, arg, out))
        except Exception:
            results.put(("error", job_id, arg, traceback.format_exc()))


class _Job:
    """One frame on its way through the pipeline."""

    def __init__(self, stream, frame):
        self.stream, self.shape = stream, frame.shape
        self.future = Future()
        # PDC 7: Shared memory
        self.shm = SharedMemory(create=True, size=frame.nbytes)
        np.ndarray(frame.shape, np.uint8, self.shm.buf)[:] = frame
        self.boxes = self.items = self.persons = None
        self.poses, self.poses_left = [], 0


class Stream:
    """One camera or video: has its own ByteTrack state. Several streams can share one engine."""

    def __init__(self, engine):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml
        self._engine = engine
        self._tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))
        self.untracked = []  # jobs in frame order that ByteTrack has not seen yet

    def submit(self, frame: np.ndarray) -> Future:
        """Start one frame. The Future gives (persons, ppe_items), same as PPETracker.process_frame."""
        return self._engine._submit(self, frame)

    def track(self, boxes: np.ndarray, shape) -> list:
        from ultralytics.engine.results import Boxes
        from ultralytics.utils.ops import clip_boxes
        from src.tracker import make_person
        tracks = self._tracker.update(Boxes(boxes, shape[:2]))
        if len(tracks) == 0:
            return []
        xyxy = clip_boxes(np.asarray(tracks[:, :4], np.float32), shape[:2])
        return [make_person(t[4], box, t[5]) for t, box in zip(tracks, xyxy)]


class ParallelPPE:
    def __init__(self, workers: int, cores=None, cancel: threading.Event = None):
        """cores = which physical cores to use (default: the first ones); cancel stops the slow start-up."""
        if not 1 <= workers <= CORES:
            raise ValueError(f"workers must be 1 to {CORES} (this PC's physical cores)")
        self._cancel = cancel or threading.Event()
        ctx = mp.get_context("spawn")
        self._tasks, self._results = ctx.Queue(), ctx.Queue()
        self._jobs, self._next_id = {}, 0
        self._lock = threading.Lock()
        self._error = ""
        # PDC 1: Creating the worker processes
        self._procs = [ctx.Process(target=_worker, args=(core, self._tasks, self._results), daemon=True)
                       for core in (cores or range(workers))]
        for p in self._procs:
            p.start()
        try:
            for _ in self._procs:
                kind, *_, out = self._next_result()
                if kind == "failed":
                    raise RuntimeError(f"Worker could not start:\n{out}")
        except Exception:
            self.close()
            raise
        threading.Thread(target=self._collect, daemon=True).start()

    def _next_result(self):
        while True:
            if self._cancel.is_set():
                raise RuntimeError("Stopped")
            if dead := [p.exitcode for p in self._procs if not p.is_alive()]:
                raise RuntimeError(f"A detection worker stopped (exit code {dead[0]}). The PC may be low on memory: "
                                   "close other apps or use fewer cores, then run again")
            try:
                return self._results.get(timeout=1)
            except queue.Empty:
                pass

    def _submit(self, stream: Stream, frame: np.ndarray) -> Future:
        job = _Job(stream, frame)
        with self._lock:
            if self._error:
                job.shm.close()
                job.shm.unlink()
                raise RuntimeError(self._error)
            job_id, self._next_id = self._next_id, self._next_id + 1
            self._jobs[job_id] = job
            stream.untracked.append(job_id)
            # PDC 3: Task parallelism
            for kind in ("person", "ppe"):
                self._tasks.put((kind, job_id, None, job.shm.name, job.shape))
        return job.future

    def _collect(self) -> None:
        """The only thread that touches job state after submit, so the join needs no extra locks."""
        try:
            while True:
                kind, job_id, arg, out = self._next_result()
                # PDC 8: Mutual exclusion (lock)
                with self._lock:
                    job = self._jobs[job_id]
                    if kind == "error":
                        raise RuntimeError(out)
                    if kind == "person":
                        job.boxes = out
                        self._track_in_order(job.stream)
                    elif kind == "ppe":
                        job.items = out
                        self._finish_if_done(job_id)
                    else:
                        job.poses[arg[0]] = out
                        job.poses_left -= 1
                        self._finish_if_done(job_id)
        except Exception as e:
            with self._lock:
                self._error = str(e)
                for job_id in list(self._jobs):
                    self._release(job_id).future.set_exception(RuntimeError(self._error))

    def _track_in_order(self, stream: Stream) -> None:
        """Person results can arrive out of order; ByteTrack must see the frames in order."""
        from src.tracker import person_crop_box
        # PDC 10: Keeping the frames in order
        while stream.untracked and self._jobs[stream.untracked[0]].boxes is not None:
            job_id = stream.untracked.pop(0)
            job = self._jobs[job_id]
            job.persons = stream.track(job.boxes, job.shape)
            h, w = job.shape[:2]
            crops = [person_crop_box(p["bbox"], w, h) for p in job.persons]
            job.poses, job.poses_left = [None] * len(crops), sum(c is not None for c in crops)
            # PDC 4: Data parallelism
            for i, c in enumerate(crops):
                if c:
                    self._tasks.put(("pose", job_id, (i, c), job.shm.name, job.shape))
            self._finish_if_done(job_id)

    def _finish_if_done(self, job_id: int) -> None:
        from src.tracker import fuse
        job = self._jobs[job_id]
        # PDC 9: Synchronization (join)
        if job.items is not None and job.persons is not None and job.poses_left == 0:
            self._release(job_id)
            fuse(job.persons, job.items, job.poses)
            job.future.set_result((job.persons, job.items))

    def _release(self, job_id: int) -> _Job:
        job = self._jobs.pop(job_id)
        job.shm.close()
        job.shm.unlink()
        return job

    def close(self) -> None:
        for p in self._procs:
            p.terminate()
        for p in self._procs:
            p.join()


class CorePool:
    """Hands out physical cores, so two videos running side by side never share one."""

    def __init__(self):
        self._free = set(range(CORES))
        self._lock = threading.Lock()

    def take(self, n: int):
        """n free cores, or None if there are not enough right now."""
        with self._lock:
            # PDC 11: Resource allocation
            if n > len(self._free):
                return None
            cores = sorted(self._free)[:n]
            self._free -= set(cores)
            return cores

    def give_back(self, cores) -> None:
        with self._lock:
            self._free |= set(cores)


core_pool = CorePool()


def cores_needed(workers: int) -> int:
    """The original serial version (0) lets PyTorch use every core, so it needs the whole PC."""
    return workers or CORES


def mode_name(workers: int) -> str:
    return f"{workers} core{'s' if workers > 1 else ''}" if workers else "original (serial)"
