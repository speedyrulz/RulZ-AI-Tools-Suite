import sys


def run() -> int:
    try:
        from .app import main
    except Exception as exc:  # for example an interrupted install: PySide6 is not there
        from .startup import report_failed_import

        if not report_failed_import(exc):
            raise
        return 1
    return main()  # reports its own failed start


if __name__ == "__main__":
    sys.exit(run())
