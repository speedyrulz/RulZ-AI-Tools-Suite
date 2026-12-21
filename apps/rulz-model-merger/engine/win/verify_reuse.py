"""verify_reuse: asks the bundled engine whether a quantized file was built from this recipe and this model.

    python verify_reuse.py <run folder> <file name in it> <model sha256> <recipe.json>

Before a verification renders anything, the app must know that ``mqo verify`` will use the linked file as it is and not
build the target again (minutes, gigabytes). That is the engine's own rule, ``mqo.pipeline._up_to_date(target, recipe,
model_sha)``, which reads only the file's header. This script runs exactly that and prints one line:

    RULZ_UPTODATE=1     the engine will reuse the file
    RULZ_UPTODATE=0     the engine would build it again (it does not match its recipe or model)
    RULZ_UPTODATE=?     the question could not be answered (with RULZ_UPTODATE_WHY=<reason>)

The app starts the verification only on ``1``: anything else, an error, a crash or no line at all, stops it (fail
closed). No GPU is used (CUDA_VISIBLE_DEVICES=-1 before anything is imported), nothing is written, no model is loaded.
Standard library plus the bundled engine (found from this file's own folder: <engine>/win/verify_reuse.py).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ENGINE_DIR = Path(__file__).resolve().parent.parent  # <app>/engine


def answer(value: str, why: str | None = None) -> int:
    if why:
        print(f"RULZ_UPTODATE_WHY={' '.join(why.split())}", flush=True)
    print(f"RULZ_UPTODATE={value}", flush=True)
    return 0


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        return answer("?", "usage: verify_reuse.py <run folder> <file name> <model sha256> <recipe.json>")
    run_dir, name, model_sha, recipe_path = argv
    if not name or Path(name).name != name or name in (".", "..") or "\\" in name or "/" in name:
        return answer("?", "the file name is not a plain name")
    if len(model_sha) != 64 or any(c not in "0123456789abcdef" for c in model_sha):
        return answer("?", "the model checksum is not a lowercase sha256")
    target = Path(run_dir) / name
    recipe_file = Path(recipe_path)
    if not recipe_file.is_absolute():
        recipe_file = Path(run_dir) / recipe_file
    engine = str(ENGINE_DIR)
    if engine not in sys.path:
        sys.path.insert(0, engine)
    try:
        from mqo import build, pipeline

        recipe = build.load_recipe(str(recipe_file))
        ok = pipeline._up_to_date(target, recipe, model_sha)
    except BaseException as exc:  # noqa: BLE001 - every failure is "cannot answer", never "up to date"
        return answer("?", f"{type(exc).__name__}: {exc}")
    if ok is True:
        return answer("1")
    if ok is False:
        return answer("0")
    return answer("?", f"unexpected answer {ok!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
