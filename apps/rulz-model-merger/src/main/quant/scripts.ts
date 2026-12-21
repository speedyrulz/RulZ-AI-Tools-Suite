// Pure builders for the bash scripts the Quantize feature ran inside WSL (install the engine, probe, list, stat, run
// mqo, stop a run, clean up). Every path is quoted with shellQuote/bashPath; scripts are LF only. Measuring and
// verifying still use them until they are ported; the Windows helpers of quick quantize and mix builds are at the end.
import { createHash } from 'node:crypto'
import { win32 } from 'node:path'
import type { OwnServerSettings } from '@shared/types'
import { bashPath } from '../server/scripts'
import { shellQuote } from '../server/wsl'

/** The folder in WSL that holds the engine copies and the run folders. `$HOME` is expanded by bash. */
export const QUANT_ROOT = '$HOME/.rulz-model-merger'

export interface EngineManifest {
  commit: string
  version: string
  files: Record<string, string>
}

/** Checks the shape of MQO_VERSION.json (hashes are hex, names are plain relative paths under mqo/). */
export function parseManifest(text: string): EngineManifest {
  let raw: unknown
  try {
    raw = JSON.parse(text.replace(new RegExp('^' + String.fromCharCode(0xfeff)), ''))
  } catch {
    throw new Error('The bundled engine manifest (MQO_VERSION.json) is not valid JSON.')
  }
  const m = raw as { commit?: unknown; version?: unknown; files?: unknown } | null
  if (!m || typeof m !== 'object') throw new Error('The bundled engine manifest is not an object.')
  if (typeof m.commit !== 'string' || !/^[0-9a-f]{12,64}$/.test(m.commit)) throw new Error('The bundled engine manifest has no valid commit.')
  if (typeof m.version !== 'string') throw new Error('The bundled engine manifest has no version.')
  if (!m.files || typeof m.files !== 'object' || Array.isArray(m.files)) throw new Error('The bundled engine manifest lists no files.')
  const files: Record<string, string> = {}
  for (const [name, hash] of Object.entries(m.files as Record<string, unknown>)) {
    if (!/^mqo\/[A-Za-z0-9_.-]+(\/[A-Za-z0-9_.-]+)*$/.test(name) || name.split('/').includes('..') || name.split('/').includes('.')) {
      throw new Error(`The bundled engine manifest has an unsafe file name: ${name}`)
    }
    if (typeof hash !== 'string' || !/^[0-9a-f]{64}$/.test(hash)) throw new Error(`The bundled engine manifest has a bad hash for ${name}.`)
    files[name] = hash
  }
  if (Object.keys(files).length === 0) throw new Error('The bundled engine manifest lists no files.')
  return { commit: m.commit, version: m.version, files }
}

/** sha256 of the manifest's `files` (keys sorted); the `.complete` file of an install holds it. */
export function manifestDigest(m: EngineManifest): string {
  const sorted: Record<string, string> = {}
  for (const k of Object.keys(m.files).sort()) sorted[k] = m.files[k]
  return createHash('sha256').update(JSON.stringify(sorted)).digest('hex')
}

export function installDirName(m: EngineManifest): string {
  return m.commit.slice(0, 12)
}

/**
 * Copies `<engineSrc>` (the folder that holds the mqo package, as a WSL path) to ~/.rulz-model-merger/mqo/<commit12>/mqo
 * through a temp sibling, checks every file against the manifest, moves it into place and writes `.complete`. Skips
 * when `.complete` already matches. Prints RULZ_INSTALL=<absolute install dir> and RULZ_INSTALLED=skip|new, or RULZ_ERR.
 */
export function buildInstallScript(m: EngineManifest, mqoSrcWsl: string): string {
  const digest = manifestDigest(m)
  const name = installDirName(m)
  const sums = Object.keys(m.files)
    .sort()
    .map((f) => `${m.files[f]}  ${f}`)
  return [
    'ROOT="$HOME/.rulz-model-merger/mqo"',
    `DEST="$ROOT/${name}"`,
    `WANT=${shellQuote(digest)}`,
    'if [ -f "$DEST/.complete" ] && [ "$(cat "$DEST/.complete" 2>/dev/null)" = "$WANT" ] && [ -d "$DEST/mqo" ]; then',
    '  echo "RULZ_INSTALL=$DEST"',
    '  echo "RULZ_INSTALLED=skip"',
    '  exit 0',
    'fi',
    `SRC=${shellQuote(mqoSrcWsl.replace(/\/+$/, ''))}`,
    '[ -d "$SRC" ] || { echo "RULZ_ERR=The bundled engine folder was not found."; exit 3; }',
    'mkdir -p -- "$ROOT" || { echo "RULZ_ERR=Could not create the engine folder."; exit 3; }',
    `TMP="$ROOT/.tmp-${name}-$$"`,
    'rm -rf -- "$TMP"',
    'mkdir -- "$TMP" || { echo "RULZ_ERR=Could not create a temporary engine folder."; exit 3; }',
    'cp -r -- "$SRC" "$TMP/mqo" || { rm -rf -- "$TMP"; echo "RULZ_ERR=Could not copy the engine."; exit 3; }',
    'find "$TMP" -name __pycache__ -type d -prune -exec rm -rf -- {} + 2>/dev/null',
    'cd -- "$TMP" || exit 3',
    "sha256sum -c --quiet <<'RULZ_SUMS' >/dev/null 2>&1 || { cd /; rm -rf -- \"$TMP\"; echo \"RULZ_ERR=The engine files did not match their checksums after the copy.\"; exit 3; }",
    ...sums,
    'RULZ_SUMS',
    'printf "%s" "$WANT" > "$TMP/.complete" || { cd /; rm -rf -- "$TMP"; echo "RULZ_ERR=Could not finish the engine copy."; exit 3; }',
    'cd /',
    'rm -rf -- "$DEST"',
    'mv -- "$TMP" "$DEST" || { rm -rf -- "$TMP"; echo "RULZ_ERR=Could not move the engine into place."; exit 3; }',
    'echo "RULZ_INSTALL=$DEST"',
    'echo "RULZ_INSTALLED=new"',
    'true',
    ''
  ].join('\n')
}

/** Absolute path of the install, from the script's stdout. */
export function parseInstall(stdout: string): { dir: string; fresh: boolean } | { error: string } {
  const err = /RULZ_ERR=([^\r\n]*)/.exec(stdout)
  if (err) return { error: err[1] }
  const dir = /RULZ_INSTALL=(\/[^\r\n]*)/.exec(stdout)
  if (!dir) return { error: 'The engine install did not report a folder.' }
  return { dir: dir[1], fresh: /RULZ_INSTALLED=new/.test(stdout) }
}

/** `python` as a bash expression: absolute / `~` paths as given, a relative path with a slash from the ComfyUI folder, a bare name as a command. */
export function pythonExpr(s: OwnServerSettings): string {
  const py = s.python.trim()
  if (py.startsWith('/') || py.startsWith('~')) return bashPath(py)
  if (py.includes('/')) return `"$RULZ_COMFY"/${shellQuote(py.replace(/^\.\//, ''))}`
  return shellQuote(py)
}

export const START_TIME_OF =(pidExpr: string): string => `$(sed 's/.*) //' /proc/${pidExpr}/stat 2>/dev/null | cut -d' ' -f20)`

export interface MqoScriptOptions {
  /** Absolute WSL folder to `cd` into (the run folder). */
  cwd: string
  /** Absolute install folder (the one that holds `mqo/`). */
  installDir: string
  /** mqo arguments after `python -m mqo`. */
  args: string[]
  /** Print RULZ_PID / RULZ_START before exec (long runs that can be cancelled). */
  identity: boolean
}

/** One mqo call on the CPU. `exec` replaces bash, so RULZ_PID is the Python process. */
export function buildMqoScript(s: OwnServerSettings, o: MqoScriptOptions): string {
  const lines = [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || { echo "RULZ_ERR=The ComfyUI folder was not found."; exit 3; }`,
    `cd -- ${shellQuote(o.cwd)} || { echo "RULZ_ERR=The run folder was not found."; exit 3; }`
  ]
  if (o.identity) {
    lines.push(`RULZ_START="${START_TIME_OF('$$')}"`, 'echo "RULZ_PID=$$"', 'echo "RULZ_START=$RULZ_START"')
  }
  lines.push(
    'export CUDA_VISIBLE_DEVICES=',
    'export CUDA_DEVICE_ORDER=PCI_BUS_ID',
    'export PYTHONUNBUFFERED=1',
    `export PYTHONPATH=${shellQuote(o.installDir)}`,
    'export MQO_COMFY_ROOT="$RULZ_COMFY"',
    `exec ${pythonExpr(s)} -m mqo ${o.args.map(shellQuote).join(' ')}`,
    ''
  )
  return lines.join('\n')
}

/** sha256 of one file as a cancellable process (identity lines first, then `sha256sum`'s own line). */
export function buildHashScript(file: string): string {
  return [
    `RULZ_START="${START_TIME_OF('$$')}"`,
    'echo "RULZ_PID=$$"',
    'echo "RULZ_START=$RULZ_START"',
    `exec sha256sum -- ${shellQuote(file)}`,
    ''
  ].join('\n')
}

/** First 64-hex word of sha256sum's output. */
export function parseHash(stdout: string): string | null {
  const m = /^([0-9a-f]{64})\s/m.exec(stdout)
  return m ? m[1] : null
}

/** Makes `~/.rulz-model-merger/quant/<id>` and prints RULZ_RUNDIR=<absolute path>. */
export function buildRunDirScript(jobId: string): string {
  if (!/^[A-Za-z0-9-]+$/.test(jobId)) throw new Error('Invalid job id.')
  return [
    `DIR="${QUANT_ROOT}/quant/${jobId}"`,
    'mkdir -p -- "$DIR" || { echo "RULZ_ERR=Could not create the run folder."; exit 3; }',
    'cd -- "$DIR" && echo "RULZ_RUNDIR=$(pwd -P)"',
    'true',
    ''
  ].join('\n')
}

export function parseRunDir(stdout: string): string | null {
  const err = /RULZ_ERR=/.test(stdout)
  const m = /RULZ_RUNDIR=(\/[^\r\n]*)/.exec(stdout)
  return err || !m ? null : m[1]
}

/** Only a path of the form `<anything>/.rulz-model-merger/quant/<id>` may be cleaned. */
export function isRunDir(p: string): boolean {
  return /^\/(?:[^/\0]+\/)*\.rulz-model-merger\/quant\/[A-Za-z0-9-]+$/.test(p)
}

/**
 * Deletes this run's own unfinished and built files (`<stem>.safetensors.partial`, `<stem>.safetensors`) inside its run
 * folder. Nothing else: no globs, no recursion, no other folder. The recipe, sidecar and log stay.
 */
export function buildCleanupScript(runDir: string, stem: string, includeBuilt: boolean): string {
  if (!isRunDir(runDir)) throw new Error('Not a run folder of this app.')
  if (!stem || stem.includes('/') || stem.includes('\0')) throw new Error('Invalid output name.')
  const partial = `${stem}.safetensors.partial`
  const built = `${stem}.safetensors`
  return [
    `cd -- ${shellQuote(runDir)} 2>/dev/null || exit 0`,
    `rm -f -- ${shellQuote(partial)}${includeBuilt ? ` ${shellQuote(built)}` : ''}`,
    'true',
    ''
  ].join('\n')
}

/**
 * Signals one process of a run, but only while its pid still has the recorded start time (field 22 of
 * /proc/<pid>/stat), so a reused pid is never hit. Prints RULZ_SENT only after the kill succeeds, and RULZ_GONE when
 * that process is already gone. A failed kill prints neither, so a caller can tell the signal was not delivered.
 */
export function buildQuantStopScript(pid: number, signal: 'INT' | 'KILL', startTime: string): string {
  const n = Math.trunc(pid)
  if (!Number.isInteger(n) || n <= 1) throw new Error(`Invalid pid ${pid}`)
  if (!/^\d+$/.test(startTime)) throw new Error('A process without a recorded start time is not signalled.')
  return [
    `ST=$(sed 's/.*) //' /proc/${n}/stat 2>/dev/null | cut -d' ' -f20)`,
    `if [ -n "$ST" ] && [ "$ST" = ${shellQuote(startTime)} ]; then`,
    `  if kill -s ${signal} ${n}; then echo RULZ_SENT; fi`,
    'else',
    '  echo RULZ_GONE',
    'fi',
    ''
  ].join('\n')
}

/** Prints RULZ_ALIVE while the pid still has that start time. */
export function buildQuantAliveScript(pid: number, startTime: string): string {
  const n = Math.trunc(pid)
  if (!Number.isInteger(n) || n <= 1 || !/^\d+$/.test(startTime)) throw new Error('Invalid process identity.')
  return [
    `ST=$(sed 's/.*) //' /proc/${n}/stat 2>/dev/null | cut -d' ' -f20)`,
    `[ -n "$ST" ] && [ "$ST" = ${shellQuote(startTime)} ] && echo RULZ_ALIVE`,
    'true',
    ''
  ].join('\n')
}

/** Lists `<models>/diffusion_models/**.safetensors` (symlinks followed): `RULZ_MODEL|<relative path>`. */
export function buildListModelsScript(modelsAbs: string): string {
  const dir = `${modelsAbs.replace(/\/+$/, '')}/diffusion_models`
  return [
    `cd ${shellQuote(dir)} 2>/dev/null || exit 0`,
    'find -L . -type f -name "*.safetensors" -print0 2>/dev/null | while IFS= read -r -d "" f; do',
    '  case "$f" in *[[:cntrl:]]*) continue;; esac',
    '  echo "RULZ_MODEL|${f#./}"',
    'done',
    'true',
    ''
  ].join('\n')
}

export function parseListModels(stdout: string): string[] {
  const out = new Set<string>()
  for (const raw of stdout.split('\n')) {
    const line = raw.replace(/\r$/, '')
    if (!line.startsWith('RULZ_MODEL|')) continue
    const name = line.slice('RULZ_MODEL|'.length)
    if (!name || name.includes('\r') || !name.endsWith('.safetensors')) continue
    if (name.split('/').some((p) => p === '' || p === '.' || p === '..')) continue
    out.add(name)
  }
  return [...out].sort((a, b) => a.localeCompare(b, 'en', { sensitivity: 'base', numeric: true }) || (a < b ? -1 : a > b ? 1 : 0))
}

/** File size and the free bytes of the models folder: RULZ_SIZE=<bytes>, RULZ_AVAIL=<bytes> (each only when readable). */
export function buildStatScript(file: string, modelsAbs: string): string {
  return [
    `S=$(stat -L -c %s -- ${shellQuote(file)} 2>/dev/null) && echo "RULZ_SIZE=$S"`,
    `A=$(df -B1 --output=avail -- ${shellQuote(modelsAbs)} 2>/dev/null | tail -n 1 | tr -d ' ') && case "$A" in ''|*[!0-9]*) ;; *) echo "RULZ_AVAIL=$A";; esac`,
    'true',
    ''
  ].join('\n')
}

export function parseStat(stdout: string): { sizeBytes: number | null; freeBytes: number | null } {
  const num = (key: string): number | null => {
    const m = new RegExp(`RULZ_${key}=(\\d+)`).exec(stdout)
    return m ? Number(m[1]) : null
  }
  return { sizeBytes: num('SIZE'), freeBytes: num('AVAIL') }
}

/** One read-only environment check. Prints RULZ_<KEY>=<value> lines. Never uses a GPU (CUDA_VISIBLE_DEVICES is empty). */
export function buildProbeScript(s: OwnServerSettings): string {
  const py = [
    'import sys',
    'def ver(*names):',
    '    from importlib import metadata',
    '    for n in names:',
    '        try:',
    '            return metadata.version(n)',
    '        except Exception:',
    '            pass',
    '    return ""',
    'def first(e):',
    '    t = str(e).strip().splitlines()',
    '    return t[0] if t else type(e).__name__',
    'print("RULZ_PYTHON=" + sys.version.split()[0])',
    'try:',
    '    import torch',
    '    print("RULZ_TORCH=" + str(torch.__version__))',
    'except Exception as e:',
    '    print("RULZ_TORCH_ERR=" + first(e))',
    'try:',
    '    import safetensors',
    '    print("RULZ_SAFETENSORS=" + (ver("safetensors") or str(getattr(safetensors, "__version__", "ok"))))',
    'except Exception as e:',
    '    print("RULZ_SAFETENSORS_ERR=" + first(e))',
    'print("RULZ_KITCHEN=" + ver("comfy-kitchen", "comfy_kitchen"))',
    'print("RULZ_LPIPS=" + ver("lpips"))'
  ].join('\n')
  return [
    `RULZ_COMFY="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || RULZ_COMFY=""`,
    'if [ -n "$RULZ_COMFY" ]; then',
    '  cd -- "$RULZ_COMFY"',
    '  if [ -d comfy ]; then echo "RULZ_COMFYDIR=1"; else echo "RULZ_COMFYDIR=0"; fi',
    'else',
    '  echo "RULZ_COMFYDIR=0"',
    '  cd /',
    'fi',
    'export CUDA_VISIBLE_DEVICES=',
    'export CUDA_DEVICE_ORDER=PCI_BUS_ID',
    'export PYTHONUNBUFFERED=1',
    `PY=${pythonExpr(s)}`,
    "timeout 100 \"$PY\" - <<'RULZ_PY' 2>&1 | grep '^RULZ_' || true",
    py,
    'RULZ_PY',
    'if command -v nvidia-smi >/dev/null 2>&1 && [ -n "$(nvidia-smi -L 2>/dev/null)" ]; then echo "RULZ_NVIDIA=1"; else echo "RULZ_NVIDIA=0"; fi',
    'if systemd-run --user --scope -q -p MemoryMax=1G -p MemorySwapMax=0 true >/dev/null 2>&1; then echo "RULZ_SYSTEMD=1"; else echo "RULZ_SYSTEMD=0"; fi',
    'true',
    ''
  ].join('\n')
}

/** Prints RULZ_COMFYROOT=<absolute ComfyUI folder> (a `~` in the setting is expanded), or RULZ_ERR. */
export function buildResolveComfyScript(s: OwnServerSettings): string {
  return [
    `R="$(cd ${bashPath(s.comfyDir)} 2>/dev/null && pwd -P)" || { echo "RULZ_ERR=The ComfyUI folder was not found."; exit 3; }`,
    'echo "RULZ_COMFYROOT=$R"',
    'true',
    ''
  ].join('\n')
}

export function parseComfyRoot(stdout: string): string | null {
  const m = /RULZ_COMFYROOT=(\/[^\r\n]*)/.exec(stdout)
  return /RULZ_ERR=/.test(stdout) || !m ? null : m[1]
}

// ---- Windows (quick quantize and mix builds run here; measuring and verifying still use the WSL builders above) ----

/**
 * What ComfyUI's Python runs for the probe on Windows (`python -c <this>`, no GPU): one RULZ_<KEY>=<value> line per
 * fact. psutil is asked for too: the engine's memory guard (engine/win/mqo_run.py) cannot start without it.
 */
export const WIN_PROBE_PY = [
  'import sys',
  'def ver(*names):',
  '    from importlib import metadata',
  '    for n in names:',
  '        try:',
  '            return metadata.version(n)',
  '        except Exception:',
  '            pass',
  '    return ""',
  'def first(e):',
  '    t = str(e).strip().splitlines()',
  '    return t[0] if t else type(e).__name__',
  'print("RULZ_PYTHON=" + sys.version.split()[0])',
  'try:',
  '    import torch',
  '    print("RULZ_TORCH=" + str(torch.__version__))',
  'except Exception as e:',
  '    print("RULZ_TORCH_ERR=" + first(e))',
  'try:',
  '    import safetensors',
  '    print("RULZ_SAFETENSORS=" + (ver("safetensors") or str(getattr(safetensors, "__version__", "ok"))))',
  'except Exception as e:',
  '    print("RULZ_SAFETENSORS_ERR=" + first(e))',
  'try:',
  '    import psutil',
  '    print("RULZ_PSUTIL=" + (ver("psutil") or str(getattr(psutil, "__version__", "ok"))))',
  'except Exception as e:',
  '    print("RULZ_PSUTIL_ERR=" + first(e))',
  'print("RULZ_KITCHEN=" + ver("comfy-kitchen", "comfy_kitchen"))',
  'print("RULZ_LPIPS=" + ver("lpips"))',
  ''
].join('\n')

/** Folder under the base folder that holds the run folders (`<base folder>\quant`). */
export const WIN_QUANT_FOLDER = 'quant'

/** A plain job id: letters, digits and dashes (the same rule as the WSL run folders). */
export function isJobId(id: string): boolean {
  return /^[A-Za-z0-9-]{1,64}$/.test(id)
}

/** `<root>\<id>` for a plain job id; throws for anything else. */
export function winRunDir(root: string, id: string): string {
  if (!isJobId(id)) throw new Error('Invalid job id.')
  return win32.join(root, id)
}

/** True only for a folder directly inside `root` whose name is a plain job id (the only folders a run may clean). */
export function isWinRunDir(p: string, root: string): boolean {
  if (!p || !root) return false
  const r = win32.resolve(root)
  const d = win32.resolve(p)
  if (win32.dirname(d).toLowerCase() !== r.toLowerCase()) return false
  // Windows paths compare without case (as the folder test above): `C:\Base\quant\q-1` is the folder `c:\base\quant\q-1`.
  return isJobId(win32.basename(d)) && d.toLowerCase() === win32.join(r, win32.basename(d)).toLowerCase()
}
