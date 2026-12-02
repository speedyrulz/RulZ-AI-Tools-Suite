import sys

from .cli import end_stdout, main

if __name__ == "__main__":
    code = main()
    end_stdout()
    sys.exit(code)
