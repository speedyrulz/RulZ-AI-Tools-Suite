// Path helpers for the bash scripts that the services not yet ported to Windows still run inside WSL (Quantize, LoRA
// tools, Extract, Compare, scores). The own server no longer uses WSL: see launch.ts.
import type { OwnServerSettings } from '@shared/types'
import { shellQuote } from './wsl'

/** Quotes a path for bash but leaves a leading `~/` (or `~`) unquoted so bash expands it. */
export function bashPath(p: string): string {
  const t = p.trim()
  if (t === '~') return '~'
  if (t.startsWith('~/')) return `~/${shellQuote(t.slice(2))}`
  return shellQuote(t)
}

function joinPath(dir: string, rel: string): string {
  const d = dir.trim().replace(/\/+$/, '')
  return d === '' ? `/${rel}` : `${d}/${rel}`
}

export function modelsPath(s: OwnServerSettings): string {
  return s.modelsDir.trim() ? s.modelsDir.trim() : joinPath(s.comfyDir, 'models')
}
