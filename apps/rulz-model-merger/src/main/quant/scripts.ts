// Small pure helpers of the Quantize feature: the bundled engine's manifest, the probe's Python, and the run folders
// (`<base folder>\quant\<job id>`).
import { createHash } from 'node:crypto'
import { win32 } from 'node:path'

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

/** sha256 of the manifest's `files` (keys sorted): tells one engine from another. */
export function manifestDigest(m: EngineManifest): string {
  const sorted: Record<string, string> = {}
  for (const k of Object.keys(m.files).sort()) sorted[k] = m.files[k]
  return createHash('sha256').update(JSON.stringify(sorted)).digest('hex')
}

/**
 * What ComfyUI's Python runs for the probe on Windows (`python -c <this>`, no GPU): one RULZ_<KEY>=<value> line per
 * fact. psutil is asked for too: ComfyUI, which the engine loads, cannot start without it.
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

/** A plain job id: letters, digits and dashes. */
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
