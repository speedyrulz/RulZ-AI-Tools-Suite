"""A stand-in for mqo.cli.main in the app tests: prints like a job, sleeps, or fails, without loading anything."""
import sys
import time


def main(argv):
    command = argv[1] if len(argv) > 1 else ""  # argv[0] is the mqo command name
    if command == "ok":
        print("[mqo] calibration run 1/2 seed=1", flush=True)
        print("[mqo] measured 3/10 layers", flush=True)
        print("[mqo] done: runs/x", flush=True)
        return 0
    if command == "fail":
        print("mqo: error: something broke", file=sys.stderr, flush=True)
        return 2
    if command == "sleep":
        print("Offer 42: RTX 5090, $0.500/hour; estimate 1.00 hours, $0.50 (limit $2.00)", flush=True)
        print("Vast instance 777 created (mqo-test-abcd1234)", flush=True)
        try:
            for _ in range(600):
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("cleanup ran", flush=True)
            raise
        return 0
    if command == "longsleep":  # one long sleep: only SIGINT wakes it on Windows
        print("sleeping", flush=True)
        try:
            time.sleep(120)
        except KeyboardInterrupt:
            print("cleanup ran", flush=True)
            raise
        return 0
    return 3
