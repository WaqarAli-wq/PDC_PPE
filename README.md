# SafeThread: Parallel Multi-Core PPE Detection

PDC Lab semester project. It runs the FYP PPE pipeline (YOLOv8 + ByteTrack + pose) on several CPU cores at once.

## Run

1. Install Python 3.12, then the libraries: `pip install -r requirements.txt`
2. Put the three model files in a `models` folder (they are not in the GitHub repository):
   - `yolov8n.pt` and `yolov8n-pose.pt`: the standard Ultralytics models
   - `ppe.pt`: our own fine-tuned PPE model, available from the authors
3. Double-click **Run SafeThread.bat**, or run `python app.py`

To see where PDC is used, search the code for `# PDC`. The parts are numbered from 1 to 12.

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

| PDC idea | Where |
|---|---|
| Task parallelism | person and PPE detection of a frame run at the same time |
| Data parallelism | one pose task per person; each camera or video has its own group of workers |
| Pipeline parallelism | the next frames start before the current one is finished |
| Load balancing | one shared task queue: a free core takes the next waiting task |
| Shared memory | frames are written once and read by all workers |
| Synchronization | fusion waits for the PPE, tracking and all pose results of the same frame |
| Core pinning | each worker has its own physical core and 1 PyTorch thread |

**Difference from the proposal:** the proposal had separate workers for helmet, vest and gloves. One model finds
all three in a single run, so separate workers would repeat the same work three times. They are one task here.

## Files

- `src/parallel.py`: the parallel engine
- `src/tracker.py`: the serial version, and the steps both versions share
- `src/ui/`, `app.py`: desktop app
- `bench.py`: timings, written to `results/`
- `models/ppe.pt`: our fine-tuned YOLOv8n (not in the GitHub repository)
