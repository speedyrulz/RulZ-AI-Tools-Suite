#!/bin/bash
# Packs a NInfer build for a vast.ai rental (apps/rulz-llm-suite/docs/ninfer-rental-plan.md, section 3.2):
# the three programs, NInfer's own libraries and every shared library they need that is not part of glibc or the
# NVIDIA driver. Usage: pack_ninfer.sh BUILD_DIR COMMIT TARGET OUT_DIR
set -euo pipefail
BUILD=$1; COMMIT=$2; TARGET=$3; OUT=$4
NAME="ninfer-${COMMIT:0:12}-linux-x64-${TARGET}"
STAGE="$OUT/$NAME"
rm -rf "$STAGE"; mkdir -p "$STAGE/bin" "$STAGE/lib"
for p in ninfer ninfer-serve ninfer-perplexity; do cp "$BUILD/apps/$p" "$STAGE/bin/"; done
if [ -d "$BUILD/lib" ]; then find "$BUILD/lib" -maxdepth 1 -name '*.so*' -exec cp -P {} "$STAGE/lib/" \; ; fi
# Provided by the instance: glibc's own libraries and the driver (libcuda, libnvidia-*). Everything else goes in.
SKIP='^(linux-vdso|ld-linux|libc\.so|libm\.so|libdl\.so|libpthread\.so|librt\.so|libutil\.so|libresolv\.so|libanl\.so|libcuda\.so|libnvidia-)'
missing=0
for f in "$STAGE"/bin/* "$STAGE"/lib/*.so*; do
  [ -f "$f" ] && [ ! -L "$f" ] || continue
  while read -r lib arrow path _; do
    [ "$arrow" = "=>" ] || continue
    if [ "$path" = "not" ]; then echo "missing for $(basename "$f"): $lib"; missing=1; continue; fi
    [[ $lib =~ $SKIP ]] && continue
    [ -e "$STAGE/lib/$lib" ] || cp -L "$path" "$STAGE/lib/$lib"
  done < <(LD_LIBRARY_PATH="$STAGE/lib:${LD_LIBRARY_PATH:-}" ldd "$f")
done
[ $missing -eq 0 ] || { echo "Some libraries were not found."; exit 1; }
# The newest glibc symbol version anything in the package needs: the instance must have at least this.
GLIBC=$(for f in "$STAGE"/bin/* "$STAGE"/lib/*.so*; do [ -L "$f" ] || objdump -T "$f" 2>/dev/null; done | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -V | tail -1)
python3 - "$STAGE" "$COMMIT" "$TARGET" "$GLIBC" <<'PY'
import hashlib, json, os, sys
stage, commit, target, glibc = sys.argv[1:5]
files = {}
for root, _, names in os.walk(stage):
    for n in sorted(names):
        p = os.path.join(root, n)
        if os.path.islink(p): continue
        files[os.path.relpath(p, stage)] = hashlib.sha256(open(p, 'rb').read()).hexdigest()
json.dump({'commit': commit, 'target': target, 'glibc_min': glibc, 'programs': ['bin/ninfer', 'bin/ninfer-serve', 'bin/ninfer-perplexity'], 'files': files}, open(os.path.join(stage, 'manifest.json'), 'w'), indent=1)
PY
tar -C "$OUT" -czf "$OUT/$NAME.tar.gz" "$NAME"
(cd "$OUT" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256")
echo "name=$NAME" >> "${GITHUB_OUTPUT:-/dev/null}"
echo "Packed $NAME: $(du -h "$OUT/$NAME.tar.gz" | cut -f1), glibc $GLIBC or newer, $(ls "$STAGE/lib" | wc -l) libraries"
ls -la "$STAGE/lib"
