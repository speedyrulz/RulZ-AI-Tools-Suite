// LoRA files that are saved steps of one training run: same name apart from a trailing step number. Pure.
import type { CheckpointGroup } from '@shared/types'

const STEP_NAME = /^(.*?)[_-](?:step|s)?(\d{3,9})\.safetensors$/i

/** The stem and step number of a server-relative file name that ends in a step number; undefined otherwise. */
export function checkpointStep(file: string): { stem: string; step: number } | undefined {
  const m = STEP_NAME.exec(file)
  if (!m) return undefined
  return { stem: m[1], step: Number(m[2]) }
}

/** 'step 1730' for a file whose name ends in a step number, else undefined. */
export function stepLabel(file: string): string | undefined {
  const s = checkpointStep(file)
  return s ? `step ${s.step}` : undefined
}

/** Groups of 2 or more files with the same stem, files ascending by step, groups sorted by stem. */
export function groupCheckpoints(files: string[]): CheckpointGroup[] {
  const by = new Map<string, { file: string; step: number }[]>()
  for (const file of files) {
    const s = checkpointStep(file)
    if (!s) continue
    const list = by.get(s.stem) ?? []
    list.push({ file, step: s.step })
    by.set(s.stem, list)
  }
  const out: CheckpointGroup[] = []
  for (const [stem, list] of by) {
    if (list.length < 2) continue
    list.sort((a, b) => a.step - b.step || (a.file < b.file ? -1 : a.file > b.file ? 1 : 0))
    out.push({ stem, files: list })
  }
  out.sort((a, b) => (a.stem < b.stem ? -1 : a.stem > b.stem ? 1 : 0))
  return out
}
