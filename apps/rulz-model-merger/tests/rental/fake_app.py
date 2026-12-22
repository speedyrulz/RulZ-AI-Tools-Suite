"""Stands in for the app (Electron) in the rental tests: a parent process that starts one program the way Node does,
and that a test can kill.

    python -I fake_app.py --dir <folder> [--no-breakaway | --only-if-asked] [--no-read] -- <program> [args...]

* The program is born in a job object that ends it when this process ends, with the limits libuv uses (kill on close,
  breakaway allowed, and grandchildren leave it by themselves); ``--only-if-asked``: they leave it only when their
  parent asks for that; ``--no-breakaway``: a job nothing can leave.
* stdin, stdout and stderr of the program are pipes. Its output goes to <folder>/app.out and app.err as it comes
  (``--no-read``: nobody reads it).
* A line on this process's stdin: ``stop`` is passed on as it is, ``close`` closes the program's stdin.
* <folder>/app.json: this pid and the program's. When the program ends its stdin is closed (as Node does); when its
  output has ended too, <folder>/app.exit gets the exit code and this process ends.
"""
import ctypes
import json
import os
import subprocess
import sys
import threading
from ctypes import wintypes


class Limits(ctypes.Structure):   # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("times", ctypes.c_int64 * 2), ("flags", wintypes.DWORD), ("rest", ctypes.c_size_t * 15)]


def main() -> int:
    split = sys.argv.index("--")
    options, program = sys.argv[1:split], sys.argv[split + 1:]
    folder = options[options.index("--dir") + 1]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    job = k32.CreateJobObjectW(None, None)
    limits = Limits()
    assert ctypes.sizeof(limits) == 144
    limits.flags = 0x2000   # kill on close
    if "--no-breakaway" not in options:
        limits.flags |= 0x0800 if "--only-if-asked" in options else 0x0800 | 0x1000
    assert k32.SetInformationJobObject(job, 9, ctypes.byref(limits), 144), ctypes.get_last_error()
    child = subprocess.Popen(program, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             creationflags=0x08000000 | 0x4)   # CREATE_NO_WINDOW | CREATE_SUSPENDED
    assert k32.AssignProcessToJobObject(job, int(child._handle)), ctypes.get_last_error()
    ctypes.WinDLL("ntdll").NtResumeProcess(wintypes.HANDLE(int(child._handle)))
    with open(os.path.join(folder, "app.json.part"), "w", encoding="utf-8") as stream:
        json.dump({"pid": os.getpid(), "child_pid": child.pid}, stream)
    os.replace(os.path.join(folder, "app.json.part"), os.path.join(folder, "app.json"))

    def copy(source, name):
        with open(os.path.join(folder, name), "ab", buffering=0) as target:
            while True:
                data = source.read1(65536)
                if not data:
                    return
                target.write(data)

    def orders():
        for line in sys.stdin.buffer:
            try:
                if line.strip() == b"close":
                    child.stdin.close()
                else:
                    child.stdin.write(line)
                    child.stdin.flush()
            except (OSError, ValueError):
                pass

    threading.Thread(target=orders, daemon=True).start()
    readers = []
    if "--no-read" not in options:
        for source, name in ((child.stdout, "app.out"), (child.stderr, "app.err")):
            readers.append(threading.Thread(target=copy, args=(source, name), daemon=True))
            readers[-1].start()
    code = child.wait()
    try:
        child.stdin.close()
    except (OSError, ValueError):
        pass
    for reader in readers:
        reader.join()
    with open(os.path.join(folder, "app.exit"), "w", encoding="utf-8") as stream:
        stream.write(str(code))
    os._exit(0)


main()
