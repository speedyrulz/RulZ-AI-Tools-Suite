#!/usr/bin/env bash
# RulZ LLM Trainer: venv, CUDA PyTorch, requirements, Liger kernels and llama.cpp's GGUF converter.
# Usage: ./install.sh [torch index URL]   (default https://download.pytorch.org/whl/cu130)
set -eo pipefail
cd "$(dirname "$0")"
LLAMA_SHA=d141011c25781519123be51019441cd710260cb2
LLAMA_URL=https://github.com/ggml-org/llama.cpp
fail() { echo "[ERROR] $*" >&2; exit 1; }
make_venv() {  # $@: extra options for venv
    command -v python3 >/dev/null 2>&1 || fail 'Python 3.12 or newer was not found (python3). Install it, then run ./install.sh again.'
    python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' \
        || fail "Python 3.12 or newer is needed, but python3 is $(python3 -V 2>&1). Install a newer one, then run ./install.sh again."
    python3 -m venv "$@" venv || fail 'Could not make the Python environment (venv). On Debian and Ubuntu, install the python3-venv package, then run ./install.sh again.'
}
if [ ! -x venv/bin/python ]; then
    make_venv
elif ! venv/bin/python -m pip --version >/dev/null 2>&1; then
    # an install that was interrupted, or Debian without python3-venv: the folder is there, pip is not. Putting pip
    # back keeps what is installed; only when that fails is the venv made again from nothing.
    echo 'The Python environment (venv) has no working pip: repairing it.'
    venv/bin/python -m ensurepip --upgrade || make_venv --clear
fi
PY=venv/bin/python
"$PY" -m pip install --upgrade pip wheel setuptools
# PyTorch is a ~3 GB download: keep a CUDA build of 2.14+ that is already in the venv (an update or repair would
# otherwise download it again). Passing an index URL always replaces torch with the build from that index.
if [ -z "${1:-}" ] && "$PY" -c "import sys, torch; v = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]); sys.exit(0 if torch.version.cuda and v >= (2, 14) else 1)" >/dev/null 2>&1; then
    echo 'A CUDA build of PyTorch 2.14+ is already installed; skipping the PyTorch download.'
    echo '(Run ./install.sh with an index URL to switch it, e.g. ./install.sh https://download.pytorch.org/whl/cu130)'
else
    if [ -n "${1:-}" ]; then
        # uninstall first: pip would keep an installed torch that already satisfies the version, whatever its CUDA build
        "$PY" -m pip uninstall -y torch || true
    fi
    "$PY" -m pip install --upgrade 'torch>=2.14' --index-url "${1:-https://download.pytorch.org/whl/cu130}"
fi
# liger-kernel is installed on its own with --no-deps (it asks for triton; on Linux torch brings its own)
TMP_REQ="$(mktemp)"
grep -v -i '^liger-kernel' requirements.txt > "$TMP_REQ" || true
[ -s "$TMP_REQ" ] || fail "could not read requirements.txt"
"$PY" -m pip install -r "$TMP_REQ"
rm -f "$TMP_REQ"
"$PY" -m pip install --no-deps liger-kernel==0.8.5

# llama.cpp: only its converter scripts and gguf-py are needed (shallow fetch of the pinned commit, sparse checkout).
# The download goes to llama.cpp.new and replaces llama.cpp only once it is complete, so a failure leaves a llama.cpp
# that already works alone. Every git step is checked by hand (inside an `if`, `set -e` does not stop a function), so
# any failure without such a folder falls back to the PyPI gguf package.
download_llama() {
    rm -rf llama.cpp.new  # always start from an empty folder: a partial one from an earlier attempt is never reused
    git init -q llama.cpp.new || return 1
    git -C llama.cpp.new remote add origin "$LLAMA_URL" || return 1
    git -C llama.cpp.new config core.longpaths true || return 1
    git -C llama.cpp.new config core.sparseCheckout true || return 1
    # the sparse list is written by hand (the sparse-checkout command needs Git 2.37)
    mkdir -p llama.cpp.new/.git/info || return 1
    printf '%s\n' '/*.py' '/conversion/' '/gguf-py/' '/requirements/' '/requirements.txt' \
        > llama.cpp.new/.git/info/sparse-checkout || return 1
    git -C llama.cpp.new fetch --depth 1 origin "$LLAMA_SHA" || return 1
    git -C llama.cpp.new checkout -q FETCH_HEAD || return 1
    [ -f llama.cpp.new/convert_lora_to_gguf.py ] && [ -f llama.cpp.new/convert_hf_to_gguf.py ] || return 1
    # (a llama-perplexity in the old folder is of the old commit: it goes with it and is built again below)
    rm -rf llama.cpp.old || return 1
    if [ -d llama.cpp ]; then mv llama.cpp llama.cpp.old || return 1; fi
    if ! mv llama.cpp.new llama.cpp; then
        if [ -d llama.cpp.old ]; then mv llama.cpp.old llama.cpp; fi
        return 1
    fi
    rm -rf llama.cpp.old || true
    return 0
}
fetch_llama() {
    if [ -d llama.cpp ] && [ ! -d llama.cpp/.git ]; then
        echo 'A llama.cpp folder is already here and is not a git checkout: leaving it as it is.'
        return 0
    fi
    local have=0
    if [ -f llama.cpp/convert_lora_to_gguf.py ] && [ -f llama.cpp/convert_hf_to_gguf.py ]; then have=1; fi
    command -v git >/dev/null 2>&1 || {
        if [ "$have" = 1 ]; then
            echo 'git was not found, so llama.cpp was not checked for an update: keeping the one that is here.'
            return 0
        fi
        echo 'git was not found, so llama.cpp was not downloaded. GGUF export needs a llama.cpp folder:'
        echo 'install git and run ./install.sh again, or choose a llama.cpp folder on the Settings page.'
        return 1
    }
    if [ "$have" = 1 ] && [ "$(git -C llama.cpp rev-parse HEAD 2>/dev/null || true)" = "$LLAMA_SHA" ]; then
        return 0
    fi
    if download_llama; then return 0; fi
    rm -rf llama.cpp.new
    if [ "$have" = 1 ]; then
        echo 'llama.cpp could not be updated: keeping the version that is here. Run ./install.sh again to update it.'
        return 0
    fi
    return 1
}
llama_ok=0
if fetch_llama; then
    llama_ok=1
else
    echo 'Could not set up llama.cpp: GGUF export needs a llama.cpp folder (run ./install.sh again, or choose one on the'
    echo 'Settings page).'
    if [ -d llama.cpp/.git ]; then rm -rf llama.cpp; fi  # the partial clone is not picked up
fi
if [ "$llama_ok" = 1 ] && "$PY" -m pip install -e llama.cpp/gguf-py; then
    :
else
    "$PY" -m pip install gguf
    # pip also calls a gguf installed whose llama.cpp folder is gone: only an import shows that it works
    "$PY" -c 'import gguf' >/dev/null 2>&1 || "$PY" -m pip install --force-reinstall --no-deps gguf
fi

# llama-perplexity: the GGUF logits check runs it. The converter checkout above has no binaries, so it is built (CPU
# only, a few minutes) from the full source of the same pinned commit, in a temporary folder, and copied to
# llama.cpp/build/bin, where the exporter looks. Best effort: needs git, cmake and a C++ compiler; any failure only
# means the logits check cannot run (the message says what to do), never a failed install. Every step is checked by
# hand, as in fetch_llama.
PERPLEXITY_DEST=llama.cpp/build/bin
build_perplexity() {
    case "$(uname -s 2>/dev/null)" in
        MINGW*|MSYS*|CYGWIN*)
            echo 'llama-perplexity is not built under a Windows shell: run install.bat on Windows (LLM Suite has it).'
            return 0 ;;
    esac
    local dest="$PERPLEXITY_DEST/llama-perplexity"
    if [ -e "$dest" ] || [ -L "$dest" ]; then  # whatever is there stays: never overwritten, never written through
        if [ -f "$dest" ] && [ -x "$dest" ] && [ ! -L "$dest" ]; then
            echo "llama-perplexity is already built ($dest)."
            return 0
        fi
        if [ -L "$dest" ] && [ -x "$dest" ]; then
            echo "$dest is a link to a program: left as it is (the logits check uses it)."
            return 0
        fi
        echo "$dest is there but is not an executable file: left as it is, so llama-perplexity was not built."
        return 1
    fi
    if [ ! -d llama.cpp/.git ]; then
        echo 'No llama.cpp checkout from this installer here, so llama-perplexity was not built.'
        return 1
    fi
    local tool
    for tool in git cmake; do
        if ! command -v "$tool" >/dev/null 2>&1; then
            echo "$tool was not found, so llama-perplexity was not built."
            return 1
        fi
    done
    if [ -z "${CXX:-}" ] && ! command -v c++ >/dev/null 2>&1 && ! command -v g++ >/dev/null 2>&1 \
        && ! command -v clang++ >/dev/null 2>&1; then
        echo 'No C++ compiler (c++, g++ or clang++) was found, so llama-perplexity was not built.'
        return 1
    fi
    local src jobs
    src="$(mktemp -d)" || return 1
    PERPLEXITY_SRC="$src"  # (removed by perplexity_cleanup, also when the install is interrupted)
    jobs="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)"
    echo "Building llama.cpp's llama-perplexity (CPU, $jobs jobs) for the GGUF logits check; this takes a few minutes."
    git init -q "$src/llama.cpp" || return 1
    git -C "$src/llama.cpp" remote add origin "$LLAMA_URL" || return 1
    git -C "$src/llama.cpp" fetch --depth 1 origin "$LLAMA_SHA" || return 1
    git -C "$src/llama.cpp" checkout -q FETCH_HEAD || return 1
    cmake -S "$src/llama.cpp" -B "$src/llama.cpp/build" -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release || return 1
    cmake --build "$src/llama.cpp/build" --target llama-perplexity -j "$jobs" || return 1
    [ -f "$src/llama.cpp/build/bin/llama-perplexity" ] || return 1
    mkdir -p "$PERPLEXITY_DEST" || return 1
    if [ -e "$dest" ] || [ -L "$dest" ]; then
        echo "$dest appeared during the build: left as it is, the new llama-perplexity was not copied."
        return 1
    fi
    cp "$src/llama.cpp/build/bin/llama-perplexity" "$dest" || return 1
    chmod +x "$dest" || return 1
    echo "Built $dest."
    return 0
}
# The temporary source and build tree (some hundred MB) goes in every case: after the step, and on an exit or an
# interruption during it (a trap, set only for this step; the traps that were set before are put back afterwards).
# A removal that fails only prints a note.
PERPLEXITY_SRC=
perplexity_cleanup() {
    if [ -n "$PERPLEXITY_SRC" ] && [ -e "$PERPLEXITY_SRC" ]; then
        rm -rf "$PERPLEXITY_SRC" 2>/dev/null \
            || echo "Note: could not remove the temporary folder $PERPLEXITY_SRC; delete it by hand."
    fi
    PERPLEXITY_SRC=
    return 0
}
PERPLEXITY_OLD_TRAPS="$(trap -p EXIT INT TERM)"
trap 'perplexity_cleanup' EXIT
trap 'perplexity_cleanup; exit 130' INT
trap 'perplexity_cleanup; exit 143' TERM
if ! build_perplexity; then
    echo 'The GGUF logits check needs llama.cpp'"'"'s llama-perplexity, which is not here: GGUF export still works,'
    echo 'the check reports "llama-perplexity not found". To run it, build llama.cpp (cmake -B build, then'
    echo 'cmake --build build --target llama-perplexity) and choose that llama.cpp folder on the Settings page'
    echo '(export.llama_cpp_dir), or run ./install.sh again once git, cmake and a C++ compiler are installed.'
fi
perplexity_cleanup
trap - EXIT INT TERM
eval "$PERPLEXITY_OLD_TRAPS"
"$PY" -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count())" \
    || fail "torch cannot be imported"
echo 'Install complete. Run ./run_webui.sh to start.'
