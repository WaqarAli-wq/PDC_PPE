# SafeThread: Parallel Multi-Core PPE Detection

PDC Lab semester project. It runs the FYP PPE pipeline (YOLOv8 + ByteTrack + pose) on several CPU cores at once.

## Where PDC is used

The original program ran three AI models one after another on every video frame. This project splits that work between
several CPU cores of one computer, using a main process and worker processes. The main file is
[`src/parallel.py`](src/parallel.py). The serial version, for comparison, is `process_frame` in
[`src/tracker.py`](src/tracker.py).

| No. | PDC idea | What it does here | Code |
|---|---|---|---|
| 1 | **Creating the worker processes** | Starts one separate process per core. Processes avoid the Python lock (GIL), which lets only one thread run Python code at a time. | [src/parallel.py, line 129](src/parallel.py#L129) |
| 2 | **Core pinning (CPU affinity)** | Fixes each worker to its own physical core, so workers do not compete for the same one. | [src/parallel.py, line 27](src/parallel.py#L27) |
| 3 | **Task parallelism** | Finding people and finding PPE are two different tasks on the same frame, so two workers can do them at the same time. | [src/parallel.py, line 166](src/parallel.py#L166) |
| 4 | **Data parallelism** | The pose check is the same job on different data: one task for each person in the frame. | [src/parallel.py, line 208](src/parallel.py#L208) |
| 5 | **Pipeline parallelism** | The next frames start before the current one is finished, so cores do not wait. | [src/ui/worker.py, line 143](src/ui/worker.py#L143) |
| 6 | **Shared task queue (load balancing)** | All tasks go into one shared queue, and the next free worker takes the next task (producer-consumer). | [src/parallel.py, line 52](src/parallel.py#L52) |
| 7 | **Shared memory** | Each frame is written once to shared memory, and the workers read it from there. | [src/parallel.py, line 85](src/parallel.py#L85) |
| 8 | **Mutual exclusion (lock)** | A lock lets only one thread change the list of unfinished frames at a time, which prevents a race condition. | [src/parallel.py, line 176](src/parallel.py#L176) |
| 9 | **Synchronization (join)** | SAFE or VIOLATION is decided only when all results of the frame have arrived. | [src/parallel.py, line 217](src/parallel.py#L217) |
| 10 | **Keeping the frames in order** | Workers can finish in any order, so early results wait until the tracker needs them. | [src/parallel.py, line 200](src/parallel.py#L200) |
| 11 | **Resource allocation** | Two videos running side by side get separate cores. If too few are free, the second one waits. | [src/parallel.py, line 246](src/parallel.py#L246) |
| 12 | **Speedup and efficiency** | The benchmark calculates speedup = T1 / Tp and efficiency = speedup / number of cores. | [bench.py, line 96](bench.py#L96) |

The correctness test, [`tests/test_parallel.py`](tests/test_parallel.py), checks that the parallel version gives exactly
the same results as the serial one. This is parallel computing on one computer; there is no network (distributed) part.

## Run

1. Install Python 3.12, then the libraries: `pip install -r requirements.txt`
2. Put the three model files in a `models` folder (they are not in the GitHub repository):
   - `yolov8n.pt` and `yolov8n-pose.pt`: the standard Ultralytics models
   - `ppe.pt`: our own fine-tuned PPE model, available from the authors
3. Double-click **Run SafeThread.bat**, or run `python app.py`

To find the PDC parts in the code, search for `# PDC`.

**Show the speedup side by side**

1. Press **Compare cores** and pick a site video. It is added twice: on 1 core and on 4 cores.
2. Change **Run on** under each video if you want other numbers, then press **Start all**.
3. Each video shows its own time, and the faster one shows how many times faster it was.

Each video gets its own physical cores. If there are not enough free (for example 4 + 6 on a 6-core PC), the second
one waits for the first. "Original (serial)" always runs alone, because PyTorch already spreads it over every core.

**Other buttons:** **Check a video** adds one video. **Speed test** measures 1, 2, 4 and 6 cores one after another and
draws the graphs: use its Full results in the report.

If the app does not open, read the message in the black window.

### From the terminal

In PowerShell, from this folder:

```powershell
python app.py --workers 4
```

`--workers` is the number of cores a new video starts with (0 = the old serial version).

Benchmark (close other apps first), then the correctness test:

```powershell
python bench.py "path\to\video.mp4"
```

```powershell
python tests\test_parallel.py "path\to\video.mp4"
```

## How it works

```
frame --> person detection --> ByteTrack (in frame order) --> pose check per person --+
      \-> PPE detection (helmet + vest + gloves, one model run) ----------------------+--> fuse --> alert + UI
```

**Difference from the proposal:** the proposal had separate workers for helmet, vest and gloves. One model finds
all three in a single run, so separate workers would repeat the same work three times. They are one task here.

## Files

- `src/parallel.py`: the parallel engine
- `src/tracker.py`: the serial version, and the steps both versions share
- `src/ui/`, `app.py`: desktop app
- `bench.py`: timings, written to `results/`
- `models/ppe.pt`: our fine-tuned YOLOv8n (not in the GitHub repository)
