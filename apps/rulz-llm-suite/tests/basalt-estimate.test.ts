// The app's estimate for a .basalt pack against what Basalt itself says (src/main/basalt/estimate.ts). The plans are answers
// of the planner of v0.11.0 for Qwen4-35B-A3B packs on an RTX 5060 Ti (and an RTX 4060 Ti as helper): the app asks for an
// empty card, and its estimate for less free memory must say what the planner says for that memory.
import { describe, expect, it } from 'vitest'
import type { MemoryEstimate, ModelEntry } from '@shared/types'
import { estimateFromPlan, readPlan, type PlannedLoad } from '../src/main/basalt/estimate'
import { fitsPerGpu, type FreeMemory } from '../src/main/models/estimate'

const GB = 1024 ** 3
const MB = 1024 ** 2
/** The memory CUDA gives of the two cards. */
const TOTAL = [16302 * MB, 16379 * MB]
/** The experts of the pack with 4-bit weights (NVFP4) and of the one with 2-bit weights (STQ). */
const NVFP4 = { total: 10240, bytes: 18119557120 }
const STQ = { total: 10240, bytes: 8210350080 }

interface Experts { count: number; full: number; bytes: number }
const card = (experts: Experts, kvFull: number, runtime: number, over: object = {}) => ({
  device: 0,
  visible: 0,
  role: 'main',
  free: TOTAL[0],
  total: TOTAL[0],
  reserve: 570425344,
  weights: 2222981632,
  kv: { bytes: 122517760, per_token: 12100, full: kvFull },
  workspace: 175702753,
  runtime,
  vision: 0,
  experts,
  ...over
})
const helper = (experts: Experts) => ({
  ...card(experts, 0, 79691776),
  device: 1,
  visible: 1,
  role: 'peer',
  free: TOTAL[1],
  total: TOTAL[1],
  reserve: 629145600,
  weights: 0,
  kv: { bytes: 0, per_token: 0, full: 0 },
  workspace: 0
})
const plan = (experts: typeof NVFP4, verdict: string, context: number, starts: number, cards: object[], over: object = {}) => ({
  memory: {
    kv: 'int8',
    context,
    verdict,
    why: '',
    experts,
    cards,
    host: { expert_bytes: experts.bytes, total: experts.bytes + 1258336620 },
    largest_context: { int8: { starts, fits: 0 } },
    ...over
  }
})

const MODEL = { info: { architecture: 'qwen4exp', contextLength: 1048576, expertCount: 256, expertUsedCount: 8 } } as ModelEntry
const read = (answer: object, model = MODEL): PlannedLoad => {
  const p = readPlan(answer as Record<string, unknown>, [0, 1], model)
  if ('lasting' in p) throw new Error(p.why)
  return p
}
/** So much free memory on each card, in MiB as CUDA counts it. nvidia-smi counts 9 MiB more of the whole card. */
const free = (...mib: number[]): FreeMemory => ({
  vramBytes: 0,
  ramBytes: 40 * GB,
  gpus: mib.map((m, index) => ({ index, name: `card ${index}`, freeBytes: (m + 9) * MB, totalBytes: TOTAL[index] + 9 * MB }))
})
const estimate = (answer: object, contextLength: number | null, mib: number[], model = MODEL): MemoryEstimate => estimateFromPlan({ model, plan: read(answer, model), contextLength, free: free(...mib) })
/** Within 1% of all experts: Basalt counts whole experts and rounds the memory of each card. */
const expectShare = (bytes: number | undefined, experts: number, of: typeof NVFP4): void => expect(Math.abs((bytes ?? NaN) / of.bytes - experts / of.total)).toBeLessThan(0.01)

/** One card, 262,144 tokens: 7,668 of the 10,240 experts start on it, 5,903 stay. */
const ONE = plan(NVFP4, 'ram', 262144, 1048576, [card({ count: 7668, full: 5903, bytes: 13570274304 }, 3244898560, 431881732)])
/** The small pack with a long context: all experts start on the card, and 3,123 leave it as the KV cache grows. */
const LONG = plan(STQ, 'ram', 600064, 1048576, [card({ count: 10240, full: 7117, bytes: 9216983040 }, 7333730560, 384487150)])
const SHORT = plan(STQ, 'fits', 262144, 1048576, [card({ count: 10240, full: 10240, bytes: 9216983040 }, 3244898560, 381783790)])
const peers = (context: number, count: number, full: number, kvFull: number) =>
  plan(NVFP4, 'fits', context, 1048576, [card({ count, full, bytes: count * 1769728 }, kvFull, 436956626), helper({ count: 9304, full: 9304, bytes: 16465549312 })])

describe('experts that leave the card while the chat grows', () => {
  it('is not called fitting when they all start on the card but do not stay there', () => {
    const e = estimate(LONG, 600064, [16302])
    expect(e.verdict).toBe('partial')
    expect(e.cpuExpertBytes).toBe(0)
    expect(e.basalt!.expertGpuBytes).toBe(STQ.bytes)
    expectShare(e.basalt!.expertRamFullBytes, 3123, STQ)
    // It loads, and with the whole context in use the card is full.
    expect(fitsPerGpu(e)).toBe(true)
  })

  it('says how many leave with less free memory than in the plan', () => {
    const e = estimate(LONG, 600064, [15300])
    expect(e.verdict).toBe('partial')
    expect(e.cpuExpertBytes).toBe(0)
    expectShare(e.basalt!.expertRamFullBytes, 4291, STQ)
  })

  it('fits when all of them stay, up to the context that Basalt names', () => {
    expect(estimate(SHORT, 262144, [15300])).toMatchObject({ verdict: 'fits', cpuExpertBytes: 0, basalt: { expertRamFullBytes: 0 } })
    // With 15,300 MiB free Basalt says "fits" up to 280,576 tokens.
    expect(estimate(SHORT, 280576 - 2048, [15300]).verdict).toBe('fits')
    expect(estimate(SHORT, 280576 + 2048, [15300]).verdict).toBe('partial')
  })

  it('counts both the experts in RAM at the start and those with the whole context in use', () => {
    const e = estimate(ONE, 262144, [15300])
    expect(e.verdict).toBe('partial')
    expectShare(e.basalt!.expertGpuBytes, 7074, NVFP4)
    expectShare(e.cpuExpertBytes, 10240 - 7074, NVFP4)
    expectShare(e.basalt!.expertRamFullBytes, 4931, NVFP4)
  })

  it('takes Basalt\'s own number where it was asked for just this, or for less', () => {
    // Some models let more experts go than the KV cache takes room for.
    const more = plan(NVFP4, 'ram', 262144, 1048576, [card({ count: 7668, full: 5000, bytes: 13570274304 }, 3244898560, 431881732)])
    expectShare(estimate(more, 262144, [16302]).basalt!.expertRamFullBytes, 5240, NVFP4)
    // With less free memory it cannot be fewer in RAM.
    expect(estimate(more, 262144, [16200]).basalt!.expertRamFullBytes).toBeGreaterThanOrEqual(estimate(more, 262144, [16302]).basalt!.expertRamFullBytes!)
  })

  it('counts experts, not the room they take: every one gets the room of the largest', () => {
    // Half of the small pack's experts: 9.2 GB of room for 8.2 GB of weights.
    const e = estimate(SHORT, 262144, [7710])
    const room = 7710 * MB - 570425344 - 2222981632 - 122517760 - 175702753 - 381783790
    expectShare(e.basalt!.expertGpuBytes, room / (9216983040 / 10240), STQ)
  })

  it('a KV cache that takes no room from the experts moves none of them', () => {
    // As Inkling 2 plans several chats at once: the card is full, and more KV cache goes only where memory is left.
    const several = plan({ total: 3072, bytes: 20 * GB }, 'ram', 32768, 0, [card({ count: 1700, full: 1700, bytes: 11 * GB }, 122517760 + GB / 4, 431881732)])
    const e = estimate(several, 32768, [15300])
    expect(e.cpuExpertBytes).toBeGreaterThan(8 * GB)
    expect(e.basalt!.expertRamFullBytes).toBe(e.cpuExpertBytes)
  })

  it('leaves the number out when nothing fits or no card could be read', () => {
    expect(estimate(ONE, 262144, [3000]).basalt).not.toHaveProperty('expertRamFullBytes')
    expect(estimate(ONE, 262144, []).basalt).not.toHaveProperty('expertRamFullBytes')
  })

  it('has nothing in RAM for a model without experts', () => {
    const e = estimate(plan({ total: 0, bytes: 0 }, 'fits', 262144, 1048576, [card({ count: 0, full: 0, bytes: 0 }, 3244898560, 431881732)]), 262144, [15300])
    expect(e).toMatchObject({ verdict: 'fits', cpuExpertBytes: 0, basalt: { expertRamFullBytes: 0 } })
  })
})

describe('a helper card', () => {
  /** The memory each card takes at the start with 15,300 and 15,900 MiB free, in the planner's words. */
  const USED = [15472067379, 16042638336]

  it('is filled with copies of the main card\'s experts too, and the estimate says so', () => {
    const e = estimate(peers(32768, 7669, 7472, 469448960), 32768, [15300, 15900])
    expect(e).toMatchObject({ verdict: 'fits', cpuExpertBytes: 0, basalt: { expertRamFullBytes: 0, expertGpuBytes: NVFP4.bytes } })
    // No card is said to take more than 95% of its free memory, so that the load counts as one that fits.
    e.perGpu.forEach((g, i) => expect(Math.abs(g.bytes - Math.min(USED[i], g.freeBytes * 0.95))).toBeLessThan(16 * MB))
    expect(fitsPerGpu(e)).toBe(true)
  })

  it('takes over what leaves the main card, as far as it holds it', () => {
    const long = peers(900096, 7665, 1538, 10964117760)
    expect(estimate(long, 900096, [16302, 16379])).toMatchObject({ verdict: 'fits', basalt: { expertRamFullBytes: 0 } })
    const e = estimate(long, 900096, [15300, 15900])
    expect(e.verdict).toBe('partial')
    expect(e.cpuExpertBytes).toBe(0)
    expectShare(e.basalt!.expertRamFullBytes, 276, NVFP4)
  })

  it('gets no copies in a mode that deals each expert once', () => {
    const once = plan(NVFP4, 'ram', 262144, 1048576, [card({ count: 7668, full: 5903, bytes: 13570274304 }, 3244898560, 431881732), helper({ count: 2572, full: 2572, bytes: 2572 * 1769728 })])
    const e = estimate(once, 262144, [16302, 16379])
    expect(Math.abs(e.perGpu[1].bytes - (79691776 + 2572 * 1769728))).toBeLessThan(16 * MB)
    expectShare(e.basalt!.expertRamFullBytes, 10240 - 5903 - 2572, NVFP4)
  })

  it('that has no room for copies takes only what the main card lacks', () => {
    const e = estimate(peers(32768, 7669, 7472, 469448960), 32768, [15300, 2000])
    const room = 2000 * MB - 629145600 - 79691776
    expect(e.perGpu[1].bytes).toBe(79691776 + room)
    expectShare(e.basalt!.expertGpuBytes, 7074 + room / 1769728, NVFP4)
  })
})

describe('layers divided between two cards', () => {
  it('takes no more KV cache for a token than the whole cache has', () => {
    // v0.11.0 says 25,992 and 31,768 bytes per token, and the caches of 262,144 tokens are about 416 MB each.
    const split = (device: number, kv: object, weights: number, runtime: number, experts: Experts) => ({ ...card(experts, 0, runtime), device, visible: device, role: 'split', total: TOTAL[0], weights, kv, workspace: 0 })
    const answer = plan(NVFP4, 'fits', 262144, 1048576, [
      split(0, { bytes: 43711488, per_token: 25992, full: 416332800 }, 1003307520, 1048576000, { count: 4608, full: 4608, bytes: 8154906624 }),
      split(1, { bytes: 48102400, per_token: 31768, full: 420723712 }, 1042519040, 729808896, { count: 5632, full: 5632, bytes: 9967108096 })
    ])
    const e = estimate(answer, 262144, [15300, 15900])
    expect(e).toMatchObject({ verdict: 'fits', basalt: { expertRamFullBytes: 0, maxContext: 1048576 } })
    // With little memory free on one card Basalt gives the other one more layers, which this plan does not know.
    const uneven = estimate(answer, 262144, [2500, 15900])
    expect(uneven).toMatchObject({ verdict: 'tight', basalt: { maxContext: null } })
    expect(uneven.basalt!.why).toContain('Basalt divides them anew when it loads the model')
  })
})

describe('several requests at once with a short context', () => {
  // Basalt gives every request a KV cache of its own up to 4096 tokens, and one that they share for longer contexts: the
  // bytes per token are those of all four, the longest context is that of the shared one.
  const FOUR = plan(NVFP4, 'ram', 4096, 1031168, [card({ count: 6800, full: 6800, bytes: 12034506752 }, 4096 * 48400, 431881732, { kv: { bytes: 4096 * 48400, per_token: 48400, full: 4096 * 48400 } })])

  it('does not fit where the parts of the load do not', () => {
    const e = estimate(FOUR, 4096, [2500])
    expect(e.verdict).toBe('tight')
    expect(fitsPerGpu(e)).toBe(false)
    expect(estimate(FOUR, 4096, [6000]).verdict).toBe('partial')
  })
})

describe('the longest context and the reason', () => {
  /** Basalt's words for a context whose KV cache leaves no room for the fewest experts. */
  const SLOTS = "--max-context 1048576: its KV leaves the main card's expert cache 0 slots, a token needs 320"
  const TOO_LONG = plan(NVFP4, 'no', 1048576, 591872, [card({ count: 7641, full: 0, bytes: 13522491648 }, 23162599168, 438075244, { kv: { bytes: 163149568, per_token: 22020, full: 23162599168 } })], { why: SLOTS })

  it('says in the app\'s own words how long the context can be, not in slots and arguments', () => {
    const e = estimate(TOO_LONG, 1048576, [16302])
    expect(e.verdict).toBe('tight')
    expect(fitsPerGpu(e)).toBe(false)
    expect(e.basalt).toMatchObject({ maxContext: 591872, why: 'The longest context that starts with the free GPU memory is about 591,872 tokens.' })
  })

  it('says the same of two cards that Basalt refuses for the context', () => {
    const two = peers(700416, 7665, 3000, 8547764224).memory
    const e = estimate({ memory: { ...two, verdict: 'no', why: SLOTS, largest_context: { int8: { starts: 500736, fits: 0 } } } }, 700416, [16302, 16379])
    expect(e).toMatchObject({ verdict: 'tight', basalt: { maxContext: 500736, why: 'The longest context that starts with the free GPU memory is about 500,736 tokens.' } })
    expect(fitsPerGpu(e)).toBe(false)
  })

  it('keeps Basalt\'s reason when no context starts', () => {
    const e = estimate(plan(NVFP4, 'no', 8192, 0, [card({ count: 0, full: 0, bytes: 0 }, 172079360, 431881732, { weights: 17 * GB })], { why: 'out of device memory for the weights' }), 8192, [16302])
    expect(e).toMatchObject({ verdict: 'tight', basalt: { why: 'out of device memory for the weights' } })
    expect(fitsPerGpu(e)).toBe(false)
  })

  it('names no longest context when the setting is empty, which takes it already', () => {
    const open = estimate(ONE, null, [15300])
    expect(open.contextLength).toBeLessThan(991232)
    expect(open.contextLength).toBeGreaterThan(991232 * 0.95)
    expect(open.basalt!.maxContext).toBeNull()
    // Basalt says 991,232 tokens for this memory.
    expect(Math.abs(estimate(ONE, 262144, [15300]).basalt!.maxContext! - 991232)).toBeLessThanOrEqual(1024)
  })

  it('never names a longer one than Basalt tried out for as much memory', () => {
    const two = peers(32768, 7669, 7472, 469448960).memory
    const tried = { memory: { ...two, largest_context: { int8: { starts: 500736, fits: 0 } } } }
    expect(estimate(tried, 32768, [16302, 16379]).basalt!.maxContext).toBe(500736)
    expect(estimate(tried, 32768, [15300, 15900]).basalt!.maxContext).toBeLessThanOrEqual(500736)
  })
})

describe('a refusal for want of RAM', () => {
  const WHY = 'inkling2: spilled experts need 9216 MiB of page-locked RAM but only 6144 MiB of physical memory are available'
  const INKLING = { info: { architecture: 'inkling2', contextLength: 262144, expertCount: 128, expertUsedCount: 8 } } as ModelEntry
  const NO_RAM = plan({ total: 3072, bytes: 20 * GB }, 'no', 8192, 0, [card({ count: 1700, full: 1700, bytes: 11 * GB }, 122517760, 431881732)], { why: WHY })

  it.each([['the context of the plan', 8192], ['an open context', null]])('gives only Basalt\'s reason and the memory the load needs, with %s', (_what, context) => {
    const e = estimate(NO_RAM, context, [15300], INKLING)
    expect(e.verdict).toBe('tight')
    expect(e.basalt).toMatchObject({ why: WHY, maxContext: null })
    // The weights, the KV cache, the work space, the reserve and the fewest experts: about 5 GB, not a full card.
    expect(e.gpuBytes).toBeGreaterThan(4 * GB)
    expect(e.gpuBytes).toBeLessThan(13 * GB)
    // The card is not what is short, so unloading other models from it would not help.
    expect(fitsPerGpu(e)).toBe(true)
  })

  it('names the GPU memory again when that is short as well', () => {
    const e = estimate(NO_RAM, 8192, [3000], INKLING)
    expect(fitsPerGpu(e)).toBe(false)
  })
})
