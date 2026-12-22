// The GPUs and system memory, on every page: each GPU's VRAM and load, then the PC's memory. On a desktop window they
// are meters in the left rail (Rail.tsx, from gpuBarModel); on a phone they are this bar, wrapped under the top bar. It
// follows the live `gpus` topic; nothing is drawn until the first reading arrives (and none when there is no GPU data).
import { useState } from 'react'
import { oneDecimal } from './format'
import * as I from './icons'
import { gpuLines } from './statusModel'
import type { GpusData } from './runTypes'

/** What the bar shows, from a gpus reading: one chip per GPU, then the memory chip (null when the reading has none). */
export function gpuBarModel(g: GpusData | null) {
  const lines = gpuLines(g)
  const ram = g?.ram
  const ramText = ram && ram.total ? `${oneDecimal(ram.used ?? 0)} / ${Math.round(ram.total)} GB` : null
  const memory = ramText ? `Memory ${ramText}` : null
  const ramFrac = ram && ram.total ? Math.min(1, Math.max(0, (ram.used ?? 0) / ram.total)) : null
  return { lines, memory, ramText, ramFrac, empty: lines.length === 0 && memory == null, short: gpuBarShort(g) }
}

const gb = (mb: number) => mb / 1024

/**
 * The folded bar's one line: each GPU's VRAM in short ("VRAM 0.0/16 · 1.2/16 GB"), the sum for more than two GPUs
 * ("4 GPUs · VRAM 12.3/64 GB"), then the memory ("Mem 20/96 GB"). "" when there is no reading.
 */
export function gpuBarShort(g: GpusData | null): string {
  const read = (g?.gpus ?? []).filter((x) => x.vram_used != null && x.vram_total != null) as { vram_used: number; vram_total: number }[]
  const count = g?.gpus?.length ?? 0
  const parts: string[] = []
  if (count > 2) {
    const sum = read.length ? ` · VRAM ${gb(read.reduce((a, x) => a + x.vram_used, 0)).toFixed(1)}/${gb(read.reduce((a, x) => a + x.vram_total, 0)).toFixed(0)} GB` : ''
    parts.push(`${count} GPUs${sum}`)
  } else if (read.length) {
    parts.push(`VRAM ${read.map((x) => `${gb(x.vram_used).toFixed(1)}/${gb(x.vram_total).toFixed(0)}`).join(' · ')} GB`)
  } else if (count) {
    parts.push(count === 1 ? '1 GPU' : `${count} GPUs`)
  }
  const ram = g?.ram
  if (ram && ram.total) parts.push(`Mem ${Math.round(ram.used ?? 0)}/${Math.round(ram.total)} GB`)
  return parts.join(' · ')
}

export const GPUBAR_KEY = 'rulz.gpubar'

function readOpen(): boolean {
  try {
    return typeof localStorage !== 'undefined' && localStorage.getItem(GPUBAR_KEY) === 'open'
  } catch {
    return false
  }
}

/** A GPU's label without the maker's words ("GPU 0 NVIDIA GeForce RTX 4090" becomes "GPU 0 RTX 4090"), for a phone. */
export function shortGpuLabel(label: string): string {
  return label.replace(/\b(NVIDIA|GeForce|AMD|Radeon)\s+/gi, '').replace(/\s{2,}/g, ' ').trim()
}

export function GpuBarView({ gpus }: { gpus: GpusData | null }) {
  const m = gpuBarModel(gpus)
  // one line until it is opened: every GPU's own chip under a phone's top bar took a quarter of its screen
  const [open, setOpen] = useState(readOpen)
  if (m.empty) return null
  const toggle = () => {
    const next = !open
    setOpen(next)
    try {
      if (next) localStorage.setItem(GPUBAR_KEY, 'open')
      else localStorage.removeItem(GPUBAR_KEY)
    } catch {
      /* blocked storage: it still opens for this page */
    }
  }
  return (
    <section className="rp-gpus rz-gpubar" aria-label="GPUs and memory" data-open={open ? '' : undefined}>
      <button type="button" className="rz-gpubar__fold" aria-expanded={open} aria-label={`${open ? 'Fold' : 'Show'} the GPUs and memory: ${m.short}`} onClick={toggle}>
        <span className="rz-gpubar__line">{m.short}</span>
        {open ? <I.ChevronUp className="rz-icon" aria-hidden /> : <I.ChevronDown className="rz-icon" aria-hidden />}
      </button>
      {open && m.lines.map((g) => (
        <span key={g.key} className="rp-gpu">
          <I.Cpu className="rz-icon" aria-hidden />
          <b className="rz-gpubar__long">{g.label}</b>
          <b className="rz-gpubar__short">{shortGpuLabel(g.label)}</b>
          <span className="rz-muted">VRAM {g.vram}</span>
          <span className="rp-mini" aria-hidden><i style={{ width: `${Math.round((g.vramFrac ?? 0) * 100)}%` }} /></span>
          <span className="rz-muted">Load {g.load}</span>
        </span>
      ))}
      {open && m.memory && <span className="rp-gpu"><span className="rz-muted">{m.memory}</span></span>}
    </section>
  )
}
