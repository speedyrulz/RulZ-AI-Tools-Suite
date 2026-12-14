"""rcl: control a running RulZ ComfyUI Launcher from a terminal or a script (built as rcl.exe).

From source:  python rcl_main.py --status    (see --help for the commands and exit codes)
"""
import sys

from rulz_comfy_launcher.rcl import main

if __name__ == "__main__":
    sys.exit(main())
