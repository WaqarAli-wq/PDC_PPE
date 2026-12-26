"""SafeThread desktop app.  Run:  python app.py [--workers N]   (N = 0 runs the old serial version)"""
import argparse
import os
import sys

# Run from the project folder so model paths like models/... work from anywhere
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
if sys.stdout is None:  # started from the shortcut (pythonw): no console, so keep messages in a file
    sys.stdout = sys.stderr = open("app.log", "a", encoding="utf-8", buffering=1)


def main():
    # Imported here, not at the top: every worker process re-imports this file and does not need the UI
    from PySide6.QtWidgets import QApplication

    from src import parallel
    from src.ui.main_window import MainWindow

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(4, parallel.CORES), choices=range(parallel.CORES + 1),
                    help="cores a new video starts with (can be changed in the app); 0 = serial")
    args = ap.parse_args()

    app = QApplication(sys.argv)
    app.setApplicationName("SafeThread")
    win = MainWindow(args.workers)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
