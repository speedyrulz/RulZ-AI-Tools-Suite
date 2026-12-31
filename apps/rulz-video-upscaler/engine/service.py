"""Starts the engine for the app: python -I -u -X utf8 service.py --work <folder> [--wangp ... --config ... --models ... --loras ...]
What it reads and writes is described in docs/engine-protocol.md."""
import argparse
import faulthandler
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


class Arguments(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(3, f"{message}\n")


def read_arguments(args):
    parser = Arguments(description="The engine of RulZ Video Upscaler")
    parser.add_argument("--work", required=True, help="folder for kept parts, cut shots and small pictures")
    parser.add_argument("--wangp", help="WanGP's folder; without it the engine only looks at videos")
    parser.add_argument("--config", help="folder for our own wgp_config.json")
    parser.add_argument("--models", help="folder where models are looked for first and downloaded to")
    parser.add_argument("--loras", help="the same for LoRAs")
    parser.add_argument("--shared-models", action="append", default=[], help="another folder to find models in; only read")
    parser.add_argument("--shared-loras", help="another folder to find LoRAs in; only read")
    found = parser.parse_args(args)
    if found.wangp and not (found.config and found.models and found.loras):
        parser.error("--wangp needs --config, --models and --loras")
    return found


def own_the_line():
    """The app reads our answers from the output. WanGP and its libraries print there too, so the line gets a private copy
    and everything that is printed goes to the error output, which the app keeps as the log."""
    line = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    return line


def main():
    arguments = read_arguments(sys.argv[1:])
    line = own_the_line()
    faulthandler.enable()  # a crash inside a library leaves the place in the log
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")  # read when numpy or scipy is loaded, which can now happen before WanGP is
    from upscaler import media
    from upscaler.errors import UserError
    from upscaler.protocol import Service
    from upscaler.wangp import Wangp
    from upscaler.work import Work
    try:
        work = Work(arguments.work)
    except UserError as error:
        sys.exit(f"{error}")
    media.use_wangp(arguments.wangp)
    wangp = Wangp(arguments.wangp, arguments.config, arguments.models, arguments.loras, arguments.shared_models, work.path("wangp"),
                  shared_loras=arguments.shared_loras, work=work.folder)
    # Its own handle on the input: what WanGP starts must not read the app's commands.
    commands = os.fdopen(os.dup(sys.stdin.fileno()), "rb")
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, sys.stdin.fileno())
    os.close(nothing)
    Service(work, wangp, line, commands).serve()


if __name__ == "__main__":
    main()
