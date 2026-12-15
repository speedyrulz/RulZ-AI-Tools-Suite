// Checks the header of a LoRA that extract_lora.py just saved, before the file is moved into the models folder. (The
// values were read back and compared by the script itself.)
import type { SafetensorsHeader } from '../models/safetensors'
import type { ExtractSummary } from './scripts'

const PREFIX = 'diffusion_model.'
const numel = (shape: number[]): number => shape.reduce((n, d) => n * d, 1)

/** What is wrong with the file, or null when it is complete. `record` is the exact metadata text it must hold. */
export function extractFileProblem(h: SafetensorsHeader, want: { rank: number; summary: ExtractSummary; record: string }): string | null {
  const { rank, summary, record } = want
  if (h.fileBytes !== summary.bytes) return 'its size is not what was written'
  if (h.metadata.rulz_model_merger !== record) return 'its record is missing'
  let pairs = 0
  let alphas = 0
  let downs = 0
  let diffs = 0
  let end = 0
  for (const [key, t] of Object.entries(h.tensors)) {
    end = Math.max(end, t.offsets[1])
    if (!key.startsWith(PREFIX)) return `it holds an unexpected weight (${key})`
    if (key.endsWith('.lora_up.weight')) {
      const layer = key.slice(0, -'.lora_up.weight'.length)
      const down = h.tensors[`${layer}.lora_down.weight`]
      const alpha = h.tensors[`${layer}.alpha`]
      if (!down || !alpha) return `the layer ${layer} is incomplete`
      const r = t.shape[1]
      if (t.shape.length < 2 || down.shape.length < 2 || down.shape[0] !== r || !(r >= 1 && r <= rank) || numel(t.shape) !== t.shape[0] * r) {
        return `the layer ${layer} has a wrong shape`
      }
      pairs++
    } else if (key.endsWith('.lora_down.weight')) downs++
    else if (key.endsWith('.alpha')) {
      if (numel(t.shape) !== 1) return `the layer ${key.slice(0, -'.alpha'.length)} has a wrong alpha`
      alphas++
    } else if (key.endsWith('.diff') || key.endsWith('.diff_b')) diffs++
    else return `it holds an unexpected weight (${key})`
  }
  if (downs !== pairs || alphas !== pairs) return 'some layers are incomplete'
  if (pairs !== summary.layers || diffs !== summary.diffs || pairs + diffs === 0) return 'the number of layers is not what was written'
  if (8 + h.headerBytes + end !== h.fileBytes) return 'it is cut short'
  return null
}
