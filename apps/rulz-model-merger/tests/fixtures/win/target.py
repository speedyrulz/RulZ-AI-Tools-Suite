"""A stand-in for ComfyUI in the process-host tests: says who it is, then waits. CPU only, nothing written.

  --ignore-ctrl-c   ignores Ctrl+C (so a stop has to close winhost's stdin)
  --child           also starts a second Python that waits (to check the whole tree ends)
  --alloc-mb N      allocates N MB at once (to check the memory limit)
  --say TEXT        prints TEXT after the hello line
Any other arguments (--base-directory, --port) are only there to be seen on the command line.
"""
import ctypes
import json
import os
import subprocess
import sys
import time

args = sys.argv[1:]
if "--ignore-ctrl-c" in args:
    ctypes.windll.kernel32.SetConsoleCtrlHandler(None, True)
child_pid = None
if "--child" in args:
    child = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time\nwhile True: time.sleep(0.2)"],
        stdin=subprocess.DEVNULL,
        creationflags=0x08000000,  # CREATE_NO_WINDOW
    )
    child_pid = child.pid
print(json.dumps({"event": "hello", "pid": os.getpid(), "child_pid": child_pid}), flush=True)
if "--say" in args:
    print(args[args.index("--say") + 1], flush=True)
if "--alloc-mb" in args:
    try:
        block = bytearray(int(args[args.index("--alloc-mb") + 1]) * 1024 * 1024)
        print("allocated", len(block), flush=True)
    except MemoryError:
        print("memory-error", flush=True)
        sys.exit(7)
try:
    while True:
        time.sleep(0.1)
except KeyboardInterrupt:
    print("got-ctrl-c", flush=True)
    sys.exit(0)
