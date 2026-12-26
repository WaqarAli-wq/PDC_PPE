"""
Serial vs parallel benchmark.  Run:  python bench.py <video>      (about 5-10 minutes; close other apps first)
Writes benchmark.csv, raw.json and speedup.png to results/. For a fast look: --rounds 1 --out results/quick
"""
import argparse
import csv
import json
import os
import statistics as st
import subprocess
import sys
import time
from collections import deque

os.chdir(os.path.dirname(os.path.abspath(__file__)))
SIZES, CORE_COUNTS = [8, 16, 32], [1, 2, 4, 6]
ORIGINAL = 0  # the app as it was: serial, but PyTorch picks its own number of threads


def measure(p: int, video: str) -> dict:
    """Runs in its own process, so every setup starts clean."""
    import cv2
    import psutil
    from src import parallel

    cap = cv2.VideoCapture(video)
    frames = []
    while len(frames) < max(SIZES) and (ok_frame := cap.read())[0]:
        frames.append(ok_frame[1])
    if len(frames) < max(SIZES):
        sys.exit(f"Video needs at least {max(SIZES)} frames")

    engine = None
    if p <= 1:
        if p == 1:
            parallel.pin_to_core(0)
            import torch
            torch.set_num_threads(1)
            cv2.setNumThreads(1)
        from src.tracker import PPETracker
        tracker = PPETracker(conf=parallel.PERSON_CONF)
        tracker.process_frame(frames[0])  # warm up

        def run(fs, depth):
            for f in fs:
                tracker.process_frame(f)
    else:
        engine = parallel.ParallelPPE(p)
        stream = parallel.Stream(engine)
        stream.submit(frames[0]).result()

        def run(fs, depth):
            pending = deque()
            for f in fs:
                pending.append(stream.submit(f))
                if len(pending) == depth:
                    pending.popleft().result()
            for fut in pending:
                fut.result()

    out = {}
    psutil.cpu_percent()
    for n in SIZES:
        t = time.perf_counter()
        run(frames[:n], p + 2)
        out[str(n)] = time.perf_counter() - t
    out["cpu"] = psutil.cpu_percent()
    t = time.perf_counter()
    run(frames[:8], 1)  # one frame at a time = delay per frame
    out["latency"] = (time.perf_counter() - t) / 8
    if engine:
        engine.close()
    return out


def main(video: str, rounds: int, out: str) -> None:
    runs = {p: [] for p in [ORIGINAL] + CORE_COUNTS}
    for r in range(rounds):
        # reverse every other round, so the laptop heating up does not favour one setup
        for p in (list(runs) if r % 2 == 0 else list(runs)[::-1]):
            res = subprocess.run([sys.executable, __file__, "--one", str(p), video], stdout=subprocess.PIPE,
                                 text=True, check=True)
            runs[p].append(json.loads(res.stdout.strip().splitlines()[-1]))
            print(f"round {r + 1} p={p}: {runs[p][-1]}", flush=True)
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/raw.json", "w") as f:
        json.dump(runs, f, indent=1)

    mean = {p: {k: st.mean(x[k] for x in xs) for k in xs[0]} for p, xs in runs.items()}
    big = str(max(SIZES))
    t1 = mean[1][big]
    rows = [["setup", *[f"{n} frames (s)" for n in SIZES], "min-max largest (s)", "FPS", "delay per frame (ms)",
             "speedup", "efficiency %", "total CPU %"]]
    for p, m in mean.items():
        xs = [x[big] for x in runs[p]]
        # PDC 12: Speedup and efficiency
        rows.append(["original app (serial)" if p == ORIGINAL else f"p={p}", *[f"{m[str(n)]:.2f}" for n in SIZES],
                     f"{min(xs):.2f}-{max(xs):.2f}", f"{max(SIZES) / m[big]:.2f}", f"{m['latency'] * 1000:.0f}",
                     f"{t1 / m[big]:.2f}", "" if p == ORIGINAL else f"{t1 / m[big] / p * 100:.0f}", f"{m['cpu']:.0f}"])
    with open(f"{out}/benchmark.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print("\n".join(" | ".join(r) for r in rows))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps, blue = CORE_COUNTS, "#1f6feb"
    speed = [t1 / mean[p][big] for p in ps]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for n, shade in zip(SIZES, ("#9ec5fe", "#5a9bf6", blue)):
        ax[0].plot(ps, [mean[p][str(n)] for p in ps], "o-", color=shade, label=f"{n} frames")
    ax[0].set(title="Execution time", ylabel="seconds")
    ax[0].legend()
    ax[1].plot(ps, ps, "--", color="gray", label="ideal")
    ax[1].plot(ps, speed, "o-", color=blue, label="measured")
    ax[1].set(title="Speedup (T1 / Tp)")
    ax[1].legend()
    ax[2].plot(ps, [s / p * 100 for s, p in zip(speed, ps)], "o-", color=blue)
    ax[2].set(title="Efficiency (speedup / cores)", ylabel="%", ylim=(0, 105))
    ax[3].plot(ps, [mean[p]["cpu"] for p in ps], "o-", color=blue)
    ax[3].set(title="Total CPU use", ylabel="%", ylim=(0, 105))
    for a in ax:
        a.set(xlabel="cores (worker processes)", xticks=ps)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}/speedup.png", dpi=130)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        print(json.dumps(measure(int(sys.argv[2]), sys.argv[3])))
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("video")
        ap.add_argument("--rounds", type=int, default=3)
        ap.add_argument("--out", default="results")
        args = ap.parse_args()
        main(os.path.abspath(args.video), args.rounds, args.out)
