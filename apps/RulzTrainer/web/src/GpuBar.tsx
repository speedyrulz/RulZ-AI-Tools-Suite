// The GPUs and system memory under the top bar, on every page: each GPU's VRAM and load, then the PC's memory. It
// follows the live `gpus` topic; nothing is drawn until the first reading arrives (and none when there is no GPU data).
import { oneDecimal } from './format'
import * as I from './icons'
import { gpuLines } from './statusModel'
import { useGpus } from './useRuns'
import type { GpusData } from './runTypes'

/** What the bar shows, from a gpus reading: one chip per GPU, then the memory chip (null when the reading has none). */
export function gpuBarModel(g: GpusData | null) {
  const lines = gpuLines(g)
  const ram = g?.ram
  const memory = ram && ram.total ? `Memory ${oneDecimal(ram.used ?? 0)} / ${Math.round(ram.total)} GB` : null
  return { lines, memory, empty: lines.length === 0 && memory == null }
}

/** A GPU's label without the maker's words ("GPU 0 NVIDIA GeForce RTX 4090" becomes "GPU 0 RTX 4090"), for a phone. */
export function shortGpuLabel(label: string): string {
  return label.replace(/\b(NVIDIA|GeForce|AMD|Radeon)\s+/gi, '').replace(/\s{2,}/g, ' ').trim()
}

export function GpuBarView({ gpus }: { gpus: GpusData | null }) {
  const m = gpuBarModel(gpus)
  if (m.empty) return null
  return (
    <section className="rp-gpus rz-gpubar" aria-label="GPUs and memory">
      {m.lines.map((g) => (
        <span key={g.key} className="rp-gpu">
          <I.Cpu className="rz-icon" aria-hidden />
          <b className="rz-gpubar__long">{g.label}</b>
          <b className="rz-gpubar__short">{shortGpuLabel(g.label)}</b>
          <span className="rz-muted">VRAM {g.vram}</span>
          <span className="rp-mini" aria-hidden><i style={{ width: `${Math.round((g.vramFrac ?? 0) * 100)}%` }} /></span>
          <span className="rz-muted">Load {g.load}</span>
        </span>
      ))}
      {m.memory && <span className="rp-gpu"><span className="rz-muted">{m.memory}</span></span>}
    </section>
  )
}

export function GpuBar() {
  return <GpuBarView gpus={useGpus(true)} />
}
