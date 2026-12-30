// The NVIDIA cards of the PC, as nvidia-smi lists them.
import { win32 } from 'node:path'
import type { Gpu } from '@shared/types'
import { system32 } from '../engine/kill'
import type { Run } from './run'

/** Generation of RTX cards; it decides which compiled parts fit. */
export type Generation = '20' | '30' | '40' | '50'

export interface Card extends Gpu {
  /** nvidia-smi's number, which is also CUDA's with CUDA_DEVICE_ORDER=PCI_BUS_ID. */
  index: number
  generation: Generation | null
}

const FIELDS = 'index,uuid,name,memory.total,driver_version'

/** By the compute capability, or by the name when the driver is too old to tell it. null: too old or not known. */
export function generationOf(name: string, capability: string | undefined): Generation | null {
  const [, major, minor] = /^(\d+)\.(\d+)$/.exec(capability ?? '') ?? []
  if (major) {
    if (Number(major) >= 12) return '50'
    if (major === '8') return Number(minor) >= 9 ? '40' : '30'
    return major === '7' && minor === '5' ? '20' : null
  }
  return (/\bRTX\s+(20|30|40|50)\d\d\b/i.exec(name)?.[1] as Generation | undefined) ?? null
}

export function parseCards(csv: string): Card[] {
  return csv
    .split(/\r?\n/)
    .flatMap((line): Card[] => {
      const [index, uuid, name, memory, driver, capability] = line.split(',').map((p) => p.trim())
      // The NPU of some laptops is listed too, without a "GPU-" id.
      if (!/^\d+$/.test(index ?? '') || !uuid?.startsWith('GPU-') || !name) return []
      return [{ index: Number(index), uuid, name, memoryMb: Math.round(Number(memory)) || 0, driver: driver ?? '', generation: generationOf(name, capability) }]
    })
    .sort((a, b) => a.index - b.index)
}

/** null when nvidia-smi is not there or does not work, which means there is no NVIDIA driver. */
export async function listCards(run: Run, env: Record<string, string>): Promise<Card[] | null> {
  // An old driver does not know compute_cap and then gives nothing at all.
  for (const program of [win32.join(system32(env), 'nvidia-smi.exe'), 'nvidia-smi']) {
    for (const fields of [`${FIELDS},compute_cap`, FIELDS]) {
      const r = await run(program, [`--query-gpu=${fields}`, '--format=csv,noheader,nounits'], { cwd: process.cwd(), env, timeoutMs: 20_000 })
      if (r.error) break
      if (r.code === 0) return parseCards(r.stdout)
    }
  }
  return null
}

/** The card the person picked, else the one with the most memory. */
export function pickCard(cards: readonly Card[], uuid: string | null): Card | null {
  return cards.find((c) => c.uuid === uuid) ?? cards.reduce<Card | null>((best, c) => (best && best.memoryMb >= c.memoryMb ? best : c), null)
}
