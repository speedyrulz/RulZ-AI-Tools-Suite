// What the window says about Basalt models (.basalt packs, shared/basalt.ts): the cards one can run on, the choices of the
// load form in words, and the memory estimate in words. Nothing here reads a store or talks to the main process, so all of
// it is tested (tests/renderer-basalt-models.test.ts).
import { BASALT_DRAFTERS, isBlackwellName, kvFormatsOf, type BasaltStatus } from '@shared/basalt'
import type { BasaltLoad, BasaltPack, LoadConfig, MemoryEstimate, ModelEntry } from '@shared/types'
import { formatBytes } from './format'

// ---------- Cards ----------

export interface BasaltCard {
  /** The app's number of the card. */
  index: number
  name: string
  /** It can be the main card. */
  main: boolean
  /** It can help the main card. */
  helper: boolean
  /** What to know before choosing it: why it cannot be the main card, or what it needs to help. */
  note?: string
}

const NEEDS_50 = 'Basalt needs an RTX 50-series card'

/** What an older card needs to help: a Basalt built for it. The released one has neither option. */
const helperBuild = (arch: string | null): string | undefined => (arch === '8.9' ? 'PEER_ADA=ON' : arch === '8.6' || arch === '8.0' ? 'PEER_AMPERE=ON' : undefined)

/**
 * The PC's cards as the load form offers them. What Basalt itself found out (`status.gpus`) wins; a card it has not looked at
 * goes by its name. An older card is offered as a helper only with a Basalt folder of the user's own, which may be built for it.
 */
export function basaltCards(gpus: { index: number; name: string }[], status: Pick<BasaltStatus, 'gpus' | 'source'> | null): BasaltCard[] {
  const known = status?.gpus ?? []
  const list = gpus.length ? gpus : known
  return list.map(({ index, name }) => {
    const seen = known.find((g) => g.index === index)
    const main = seen ? seen.main : isBlackwellName(name)
    if (main) return { index, name, main, helper: true }
    const build = status?.source === 'own' ? helperBuild(seen?.arch ?? null) : undefined
    return { index, name, main, helper: !!build, note: build ? `Only with a Basalt built with ${build}` : NEEDS_50 }
  })
}

/** The card a load uses: the chosen one, else the first that can be the main card (as the launcher picks it). */
export const mainCard = (cards: BasaltCard[], gpu: number | null): BasaltCard | undefined => cards.find((c) => (gpu === null ? c.main : c.index === gpu))

/** The settings with another main card, which then no longer helps itself. */
export function withMainCard(b: BasaltLoad, cards: BasaltCard[], gpu: number | null): BasaltLoad {
  const main = mainCard(cards, gpu)?.index ?? gpu
  return { ...b, gpu, moreGpus: b.moreGpus.filter((g) => g !== main) }
}

/** Ticks or unticks a helper; the numbers stay in order. */
export function withHelper(b: BasaltLoad, index: number, on: boolean): BasaltLoad {
  const rest = b.moreGpus.filter((g) => g !== index)
  return { ...b, moreGpus: on ? [...rest, index].sort((x, y) => x - y) : rest }
}

/**
 * The GPUs of a Basalt model's settings in the words of llama.cpp's, for what compares the models of one run
 * (gpuHint and sameGpuWarning in lib/remote.ts). Null when the card is not known yet.
 */
export function gpusOf(b: BasaltLoad, cards: BasaltCard[]): Pick<LoadConfig, 'splitMode' | 'mainGpu'> | null {
  const main = b.gpu ?? mainCard(cards, null)?.index
  if (main === undefined) return null
  return { splitMode: b.moreGpus.length ? 'auto' : 'single', mainGpu: main }
}

export const GPU_MODES: Record<BasaltLoad['gpuMode'], { label: string; hint: string }> = {
  peer: { label: 'The main card runs the model, the others help', hint: 'The others hold experts and read parts of long prompts.' },
  split: { label: 'Divide the layers between the cards', hint: 'Each card runs its own part of the layers.' },
  tensor: { label: 'Every layer on two cards at once', hint: 'Only Qwen4-35B-A3B and Mistral 5 Nano, on two 50-series cards.' }
}

// ---------- KV cache ----------

const KV_WORDS: Record<string, string> = {
  fp16: 'full precision',
  f32: 'twice the memory of fp16',
  fp8: '8-bit, less memory than fp16',
  nvfp4: '4-bit, about half of int8',
  k8v4: '8-bit keys, 4-bit values',
  k8v5: '8-bit keys, 5-bit values, one card, experimental'
}

/** A KV format as the load form lists it: "int8: 8-bit, about half of fp16". */
export function kvLabel(format: string, architecture: string | undefined): string {
  // Mistral 5 has int8 but no fp16 to compare it with.
  const words = format === 'int8' ? (kvFormatsOf(architecture).includes('fp16') ? '8-bit, about half of fp16' : '8-bit') : KV_WORDS[format]
  return words ? `${format}: ${words}` : format
}

// ---------- What a model can do ----------

/** The Qwen models can read images with a program beside the engine; the others only inside it. */
const VISION_BESIDE = new Set(['qwen4exp', 'qwen35', 'qwen35moe'])

export const VISION_LABELS: Record<BasaltLoad['vision'], string> = {
  dynamic: 'On the GPU while it reads one',
  gpu: 'Always on the GPU',
  cpu: 'On the CPU (slow)',
  off: 'Off'
}

/** The places the image encoder of a model can run in; 'off' last. */
export const visionModesOf = (architecture: string | undefined): BasaltLoad['vision'][] =>
  VISION_BESIDE.has(architecture ?? '') ? ['dynamic', 'gpu', 'cpu', 'off'] : ['dynamic', 'off']

/** Models that answer one request at a time: Basalt refuses --max-running for them. */
const ONE_REQUEST = new Set(['ernie55', 'glm5next', 'glm5-next'])
export const oneRequestOnly = (architecture: string | undefined): boolean => ONE_REQUEST.has(architecture ?? '')

/** The pack has a drafter, also one that --drafter cannot name (DSpark, DFly2): then it can only be on or off. */
export const hasDrafter = (pack: Pick<BasaltPack, 'drafters' | 'drafterBytes'> | undefined): boolean => !!pack && (pack.drafters.length > 0 || pack.drafterBytes > 0)

// ---------- The memory estimate ----------

export const BASALT_VERDICT = {
  fits: { tone: 'ok', text: 'Fits in VRAM' },
  partial: { tone: 'warn', text: 'Partly in RAM' },
  tight: { tone: 'danger', text: 'Likely out of memory' },
  unknown: { tone: 'neutral', text: 'Memory unknown' }
} as const

/** The estimate was made by Basalt; without one only the pack's size is known. */
export const isPlanned = (e: MemoryEstimate): boolean => e.basalt?.source === 'plan'

/** Shown until Basalt has answered: a plan can take seconds. */
export const WORKING_OUT = 'Working out the memory...'

/** Why there are no numbers. `ready`: Basalt can load models now. */
export function noPlanText(e: MemoryEstimate, ready: boolean): string {
  return e.basalt?.why ?? (ready ? 'Basalt gave no memory plan for these settings.' : 'Basalt works out the memory a model needs. The numbers show here once it is installed.')
}

/** The sentences under a planned estimate: why it does not fit, what lies in RAM, and the longest context. */
export function planNotes(e: MemoryEstimate): string[] {
  const b = e.basalt
  if (!b) return []
  const out: string[] = b.why ? [b.why] : []
  if (e.verdict === 'partial') {
    const start = formatBytes(e.cpuExpertBytes)
    const full = formatBytes(b.expertRamFullBytes ?? e.cpuExpertBytes)
    if (e.cpuExpertBytes <= 0) out.push(`All experts are on the GPU at first. Once the whole context is in use, ${full} of them are in RAM, because the KV cache takes their room. That is slower.`)
    else if (start === full) out.push(`${start} of experts stay in RAM, which is slower.`)
    else out.push(`${start} of experts stay in RAM, and ${full} once the whole context is in use, because the KV cache takes their room. That is slower.`)
  }
  // Basalt's reason can name the longest context itself.
  if (b.maxContext && !b.why?.includes(b.maxContext.toLocaleString('en-US'))) out.push(`The longest context that fits is ${b.maxContext.toLocaleString()} tokens.`)
  return out
}

// ---------- The details panel ----------

const sized = (word: string, bytes: number): string => (bytes > 0 ? `${word} (${formatBytes(bytes)})` : word)

/** The rows of a pack in the details panel, in the place of what only a .gguf file has. */
export function packRows(m: Pick<ModelEntry, 'basalt' | 'sizeBytes'>): [string, string | undefined][] {
  const pack = m.basalt
  const drafters = pack?.drafters.map((d) => BASALT_DRAFTERS[d]).join(', ')
  return [
    ['Chat template', pack ? "The pack's, else Basalt's own" : undefined],
    ['Pack size', formatBytes(m.sizeBytes)],
    ['Expert weights', pack?.expertBytes ? formatBytes(pack.expertBytes) : undefined],
    ['Drafters', pack && hasDrafter(pack) ? sized(drafters || 'Included', pack.drafterBytes) : undefined],
    ['Images', pack ? (pack.vision ? sized('Vision encoder included', pack.visionBytes) : 'Not in this pack') : undefined],
    ['Files', pack && pack.parts > 1 ? `${pack.parts} parts` : undefined]
  ]
}
