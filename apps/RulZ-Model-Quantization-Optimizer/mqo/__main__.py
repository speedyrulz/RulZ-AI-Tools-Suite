import sys

from .cli import end_stdout, main, utf8_output

if __name__ == "__main__":
    utf8_output()
    code = main()
    end_stdout()
    sys.exit(code)
