"""The parallel engine must give exactly the serial results.  Run:  python tests/test_parallel.py <video>"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)


def main(video, n=16):
    import cv2
    import torch
    from src.parallel import ParallelPPE, Stream
    from src.tracker import PPETracker

    cap = cv2.VideoCapture(video)
    frames = [cap.read()[1] for _ in range(n)]
    assert all(f is not None for f in frames), "video too short or unreadable"
    torch.set_num_threads(1)
    serial_tracker = PPETracker(conf=0.30)
    cold = [serial_tracker.process_frame(f) for f in frames[:4]]
    serial_tracker = PPETracker(conf=0.30)
    serial_tracker.warm_up()
    serial = [serial_tracker.process_frame(f) for f in frames]
    assert serial[:4] == cold, "warm-up changed the results"
    assert any(persons for persons, _ in serial), "no people in the test frames: the test proves nothing"

    engine = ParallelPPE(3)
    try:
        # two "cameras" at once: also proves streams do not mix up IDs
        streams = [Stream(engine), Stream(engine)]
        futures = [[s.submit(f) for s in streams] for f in frames]
        for i, pair in enumerate(futures):
            for cam, fut in enumerate(pair):
                assert fut.result(timeout=60) == serial[i], f"frame {i}, camera {cam} differs"
        # a dead worker must raise an error, not hang
        engine._procs[0].kill()
        try:
            for _ in range(50):
                streams[0].submit(frames[0]).result(timeout=30)
        except RuntimeError as e:
            assert "stopped" in str(e)
        else:
            raise AssertionError("killed worker was not noticed")
    finally:
        engine.close()
    print(f"OK: {n} frames x 2 cameras identical to serial; dead worker reported")


if __name__ == "__main__":
    main(sys.argv[1])
