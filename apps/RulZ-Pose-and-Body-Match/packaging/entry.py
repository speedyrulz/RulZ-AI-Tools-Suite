"""PyInstaller entry script for both exes. posematch.frozen decides what to run from the exe's
file name. Keep this file tiny: it is the only script in the build."""

import multiprocessing
import sys


def _run() -> int:
    from posematch.frozen import main

    return main()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(_run())
