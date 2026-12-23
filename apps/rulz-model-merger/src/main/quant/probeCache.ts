// When the answer of the probe's Python (WIN_PROBE_PY) may be used again: importing torch only for its version takes
// seconds, and the Quantize page asks each time it opens.
import { readFile, stat } from 'node:fs/promises'
import { win32 } from 'node:path'

/** Size and times of a file or folder as text; null when it is not there. */
async function stamp(path: string): Promise<string | null> {
  const st = await stat(path, { bigint: true }).catch(() => null)
  return st ? `${st.size}/${st.mtimeNs}/${st.ctimeNs}` : null
}

/**
 * What the answer depends on: python.exe, pyvenv.cfg, the site-packages folder (pip changes its time) and the ComfyUI
 * folder (Python starts in it, so a module there would be found first). Null when that cannot be told: no site-packages
 * folder found, or a venv that also uses the packages of another Python.
 */
export async function probeKey(python: string, comfyDir: string | null): Promise<string | null> {
  const exe = await stamp(python)
  if (!exe) return null
  // venv\Scripts\python.exe, or python.exe in the root of its own folder (portable, conda).
  const roots = [win32.dirname(win32.dirname(python)), win32.dirname(python)]
  const configs: Array<string | null> = []
  const sites: Array<string | null> = []
  for (const root of roots) {
    const config = win32.join(root, 'pyvenv.cfg')
    configs.push(await stamp(config))
    if (configs[configs.length - 1]) {
      const text = await readFile(config, 'utf8').catch(() => null)
      if (text === null || /^\s*include-system-site-packages\s*=\s*true\s*$/im.test(text)) return null
    }
    sites.push(await stamp(win32.join(root, 'Lib', 'site-packages')))
  }
  if (!sites.some(Boolean)) return null
  // A Python that is no venv also loads packages from the user's own folder, which has no single place to look at.
  if (!configs.some(Boolean) && process.env.APPDATA && (await stamp(win32.join(process.env.APPDATA, 'Python')))) return null
  return JSON.stringify([python, exe, configs, sites, comfyDir ?? 'none'])
}

/** Only a fully good answer is kept: a problem may be fixed outside the app, so it is looked at again each time. */
export function probeAnswerIsGood(r: { code: number | null; stdout: string }): boolean {
  return r.code === 0 && ['TORCH', 'SAFETENSORS', 'PSUTIL'].every((k) => new RegExp(`^RULZ_${k}=\\S`, 'm').test(r.stdout)) && !/^RULZ_\w+_ERR=/m.test(r.stdout)
}
