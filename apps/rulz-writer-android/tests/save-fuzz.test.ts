import { afterAll, describe, expect, it, vi } from 'vitest'
import type { NovelChange, NovelSaveRequest, NovelTextFile } from '../src/shared/novel'

// Random sequences against a pretend computer, to close the class of interleaving bugs in the editor's save code.
// A seeded generator drives typing, undo, redo, Accept, Restore, leaving, dropping, opening, reconnecting, another
// writer changing the file, and the answers to requests (ok, refused, thrown with or without having written, or left
// hanging) in random order. After everything settles, the owner's latest text must be on the computer, in a conflict
// on screen, in a draft on the phone, or kept by the computer (its history snapshot, or replaced by another writer
// after it got there). Replay one seed with FUZZ_SEED=<n>.

const prefs: Record<string, unknown> = {}
/** The drafts map the editor holds in memory (the object loadPref handed it). */
let liveDrafts: Record<string, { text: string }> | null = null
vi.mock('../src/lib/native', () => ({
  loadPref: async (key: string, fallback: unknown) => {
    const v = key in prefs ? structuredClone(prefs[key]) : structuredClone(fallback)
    if (key === 'drafts') liveDrafts = v as typeof liveDrafts
    return v
  },
  savePref: async (key: string, value: unknown) => void (prefs[key] = structuredClone(value))
}))
vi.mock('../src/stores/link', () => ({ currentComputer: () => ({ id: 'pc1' }) }))
vi.mock('sonner', () => ({ toast: { error: vi.fn(), success: vi.fn() } }))

type Call = { channel: string; args: unknown[]; resolve: (v: unknown) => void; reject: (e: Error) => void }
const calls: Call[] = []
const hooks: { onInvoke?: (channel: string, args: unknown[]) => void } = {}
vi.mock('../src/lib/remote', () => ({
  link: {
    invoke: (channel: string, ...args: unknown[]) =>
      new Promise((resolve, reject) => {
        hooks.onInvoke?.(channel, args)
        calls.push({ channel, args, resolve, reject })
      }),
    on: () => () => undefined
  }
}))

const { createEditor, resetDraftCache } = await import('../src/stores/editor')
const { draftKey } = await import('../src/lib/autosave')

const FOLDER = 'C:\\Novels\\Ferry'
const PATH = 'manuscript/a.md'
const KEY = draftKey(FOLDER, PATH, 'pc1')
/** The computer's hash is a hash of the content: the same text always has the same hash. */
const hashOf = (text: string): string => `h:${text}`
const file = (text: string): NovelTextFile => ({ path: PATH, text, hash: hashOf(text), meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })

/** mulberry32: a tiny seeded generator. */
function generator(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const micro = async (): Promise<void> => {
  for (let i = 0; i < 40; i++) await Promise.resolve()
}

const ACTIONS: [string, number][] = [
  ['type', 14],
  ['undo', 6],
  ['redo', 3],
  ['accept', 4],
  ['restore', 3],
  ['leave', 3],
  ['drop', 3],
  ['open', 5],
  ['resync', 3],
  ['change', 4],
  ['answer', 22],
  ['event', 8],
  ['wait', 10],
  ['restoreDraft', 2],
  ['discardDraft', 1],
  ['keepMine', 2],
  ['useDisk', 1]
]
const TOTAL = ACTIONS.reduce((s, [, w]) => s + w, 0)

interface Outcome {
  problems: string[]
  log: string[]
}

async function runSeed(seed: number, steps: number): Promise<Outcome> {
  vi.useFakeTimers()
  vi.clearAllTimers()
  calls.length = 0
  resetDraftCache()
  liveDrafts = null
  for (const k of Object.keys(prefs)) delete prefs[k]
  const rand = generator(seed)
  const pick = (n: number): number => Math.floor(rand() * n)
  const log: string[] = []
  const problems: string[] = []
  let step = 0
  const problem = (msg: string): void => void problems.push(`step ${step}: ${msg}`)

  // The pretend computer: one file, the base-hash rule, change events (also for its own writes) delivered in order.
  let disk = 'A'
  const events: NovelChange[] = []
  /** Texts the computer keeps in its history: what a save with a snapshot replaced. */
  const snapshotted = new Set<string>()
  /** Texts the computer held that another writer replaced: not the phone's loss, even when the owner goes back to one. */
  const released = new Set<string>()
  let others = 0
  const write = (req: NovelSaveRequest): boolean => {
    if (req.baseHash !== hashOf(disk)) return false
    if (req.snapshot) snapshotted.add(disk)
    disk = req.text
    events.push({ kind: 'text', folder: FOLDER, path: PATH, hash: hashOf(disk) })
    return true
  }

  // The owner's model: the text they last produced, independent of what the buffer shows.
  let ownerText = 'A'
  /** Counts the times the editor let go of the file (its buffer went away): a replacement belongs to one session. */
  let session = 0
  const store = createEditor(() => Date.now())
  store.subscribe((now, before) => {
    if (before.buffer && !now.buffer) session++
  })
  const safe = (t: string, drafts: Record<string, { text: string }> | null | undefined): boolean => {
    if (disk === t || snapshotted.has(t) || released.has(t)) return true
    if (drafts?.[KEY]?.text === t) return true
    const b = store.getState().buffer
    return !!b && !!b.conflict && b.text === t
  }
  /** The owner goes on from `from` with `to`. Going on from another text than their latest drops it: it must be kept somewhere. */
  const setOwner = (to: string, from: string | undefined, why: string): void => {
    if (from !== ownerText && !safe(ownerText, liveDrafts)) {
      problem(`${why}: the owner's text ${JSON.stringify(ownerText)} is lost (not on the computer, not in a draft, no conflict)`)
    }
    ownerText = to
  }
  const ownerAct = (why: string, fn: () => void): void => {
    const before = store.getState().buffer?.text
    fn()
    const after = store.getState().buffer?.text
    if (after !== undefined && after !== before) setOwner(after, before, why)
  }

  // Replacements (Accept, Restore): one session each; sent at most once while they are being saved.
  const reps = new Map<string, { session: number; sends: number; settled: boolean }>()
  hooks.onInvoke = (channel, args) => {
    if (channel !== 'novel:saveFile') return
    const rep = reps.get((args[0] as NovelSaveRequest).text)
    if (!rep || rep.settled) return
    rep.sends++
    if (rep.session !== session) problem(`the replacement ${(args[0] as NovelSaveRequest).text} of an earlier session was sent`)
    if (rep.sends > 1) problem(`the replacement ${(args[0] as NovelSaveRequest).text} was sent twice while it was being saved`)
  }
  const tracked: { what: string; settled: boolean }[] = []
  const track = <T,>(what: string, p: Promise<T>, then?: (v: T) => void): void => {
    const t = { what, settled: false }
    tracked.push(t)
    p.then(
      (v) => {
        t.settled = true
        then?.(v)
      },
      (e) => {
        t.settled = true
        problem(`${what} threw ${String(e)}`)
      }
    )
  }
  let lastNav: { kind: 'open' | 'leave' | 'drop'; result: boolean | null } | null = null
  let reps_n = 0

  const answer = (c: Call, honest: boolean): string => {
    if (c.channel === 'novel:readFile') {
      if (!honest && rand() < 0.15) {
        c.reject(new Error('No connection.'))
        return 'read: thrown'
      }
      c.resolve(file(disk))
      return `read: ${JSON.stringify(disk)}`
    }
    const req = c.args[0] as NovelSaveRequest
    const r = honest ? 0 : rand()
    const what = `save ${JSON.stringify(req.text)} on ${req.baseHash}${req.snapshot ? ' +snapshot' : ''}`
    if (r < 0.5) {
      if (write(req)) {
        c.resolve({ ok: true, hash: hashOf(disk) })
        return `${what}: ok`
      }
      c.resolve({ ok: false, reason: 'conflict', diskHash: hashOf(disk), diskText: disk })
      return `${what}: conflict with ${JSON.stringify(disk)}`
    }
    if (r < 0.62) {
      c.resolve({ ok: false, reason: 'error', error: 'Disk full.' })
      return `${what}: refused`
    }
    if (r < 0.75) {
      c.reject(new Error('Lost the connection.'))
      return `${what}: thrown, not written`
    }
    const wrote = write(req)
    c.reject(new Error('Lost the connection.'))
    return `${what}: thrown, ${wrote ? 'written' : 'not written (base moved)'}`
  }

  // Open the file.
  track('open', store.getState().open(FOLDER, PATH))
  await micro()
  answer(calls.splice(0, 1)[0], true)
  await micro()

  for (step = 1; step <= steps; step++) {
    let roll = pick(TOTAL)
    let action = ACTIONS[0][0]
    for (const [name, w] of ACTIONS) {
      if (roll < w) {
        action = name
        break
      }
      roll -= w
    }
    const s = store.getState()
    const b = s.buffer
    let line: string = action
    switch (action) {
      case 'type': {
        if (!b) break
        const t = b.text.length > 3 && rand() < 0.4 ? b.text.slice(0, -1) : b.text + (rand() < 0.5 ? 'a' : 'b')
        line = `type ${JSON.stringify(t)}`
        ownerAct('type', () => s.edit(t))
        break
      }
      case 'undo':
        ownerAct('undo', () => s.undo())
        break
      case 'redo':
        ownerAct('redo', () => s.redo())
        break
      case 'accept': {
        const text = `R${++reps_n}`
        const rep = { session, sends: 0, settled: false }
        reps.set(text, rep)
        const before = b?.text
        line = `accept ${text}`
        track(`accept ${text}`, s.applyText(text), (ok) => {
          rep.settled = true
          // (A stale accept cannot succeed without its text being sent in a later session: onInvoke checks that.)
          if (ok) setOwner(text, before, `accept ${text}`)
        })
        break
      }
      case 'restore': {
        const text = `V${++reps_n}`
        const rep = { session, sends: 0, settled: false }
        reps.set(text, rep)
        const before = b?.text
        line = `restore ${text}`
        track(`restore ${text}`, s.restoreVersion(PATH, text), (why) => {
          rep.settled = true
          if (why === null) setOwner(text, before, `restore ${text}`)
        })
        break
      }
      case 'leave': {
        const nav = { kind: 'leave' as const, result: null as boolean | null }
        lastNav = nav
        track('leave', s.leave(), (ok) => (nav.result = ok))
        break
      }
      case 'drop':
        lastNav = { kind: 'drop', result: true }
        s.drop()
        break
      case 'open': {
        const nav = { kind: 'open' as const, result: null as boolean | null }
        lastNav = nav
        track('open', s.open(FOLDER, PATH), (ok) => (nav.result = ok))
        break
      }
      case 'resync':
        track('resync', s.resync())
        break
      case 'change': {
        released.add(disk)
        disk = `X${++others}`
        events.push({ kind: 'text', folder: FOLDER, path: PATH, hash: hashOf(disk) })
        line = `another writer saves ${disk}`
        break
      }
      case 'answer': {
        if (calls.length === 0) {
          line = 'answer (nothing pending)'
          break
        }
        const c = calls.splice(pick(calls.length), 1)[0]
        line = `answer ${answer(c, false)}`
        break
      }
      case 'event': {
        const e = events.shift()
        line = e ? `event ${e.kind === 'text' ? e.hash : e.kind}` : 'event (none)'
        if (e) s.onChange(e)
        break
      }
      case 'wait': {
        const ms = [200, 1000, 1500, 5000][pick(4)]
        line = `wait ${ms} ms`
        await vi.advanceTimersByTimeAsync(ms)
        break
      }
      case 'restoreDraft':
        if (!s.offer) break
        ownerAct('restoreDraft', () => s.restoreDraft())
        break
      case 'discardDraft':
        if (!s.offer) break
        s.discardDraft()
        // The owner chose to drop the draft: the text on screen (the computer's, as read) is what they go on from,
        // and it is the computer's text, not one the phone must keep.
        ownerText = store.getState().buffer?.text ?? ownerText
        released.add(ownerText)
        break
      case 'keepMine':
        if (!b?.conflict) break
        track('keepMine', s.keepMine())
        break
      case 'useDisk':
        if (!b?.conflict) break
        s.useDisk()
        // The owner chose the computer's text: nothing of the phone's to keep.
        ownerText = store.getState().buffer?.text ?? ownerText
        released.add(ownerText)
        break
    }
    log.push(`${step}. ${line}`)
    await micro()
  }

  // Half the runs end with the app killed: the editor lets go, in-flight writes may still land, answers are lost.
  step = steps + 1
  const killed = rand() < 0.5
  if (killed) {
    log.push(`${step}. the app is killed`)
    lastNav = { kind: 'drop', result: true }
    store.getState().drop()
  }
  // The computer answers everything honestly and the timers run until nothing is left.
  let quiet = false
  for (let round = 0; round < 60 && !quiet; round++) {
    while (events.length) {
      const e = events.shift()!
      if (!killed) store.getState().onChange(e)
    }
    while (calls.length) answer(calls.shift()!, true)
    await micro()
    quiet = calls.length === 0 && events.length === 0 && vi.getTimerCount() === 0
    if (!quiet) {
      await vi.advanceTimersByTimeAsync(6000)
      await micro()
    }
  }
  if (!quiet) problem('did not settle: requests or timers keep coming')
  const end = store.getState()
  if (end.applying || end.leaving || end.loading) problem(`a flag is stuck: applying ${end.applying}, leaving ${end.leaving}, loading ${end.loading}`)
  for (const t of tracked) if (!t.settled) problem(`${t.what} never finished`)
  // (An open of the file already being opened answers true at once; when that read fails, the error shows instead.)
  if (lastNav?.kind === 'open' && lastNav.result === true && !end.buffer && !end.loadError) problem('the file the owner opened last is not open, and no error says why')
  const persisted = prefs.drafts as Record<string, { text: string }> | undefined
  if (!safe(ownerText, persisted)) {
    problem(`the owner's text ${JSON.stringify(ownerText)} is lost: the computer holds ${JSON.stringify(disk)}, draft ${JSON.stringify(persisted?.[KEY]?.text ?? null)}, conflict ${!!end.buffer?.conflict}`)
  }
  store.getState().drop()
  hooks.onInvoke = undefined
  return { problems, log }
}

/** Seeds that found bugs on the code before round 3 and lie outside the default range: always run. */
const PINNED = [3581, 14212]
const COUNT = Number(process.env.FUZZ_COUNT ?? 2000)
const SEEDS = process.env.FUZZ_SEED
  ? [Number(process.env.FUZZ_SEED)]
  : [...Array.from({ length: COUNT }, (_, i) => i + 1), ...PINNED.filter((s) => s > COUNT)]
const STEPS = Number(process.env.FUZZ_STEPS ?? 40)

afterAll(() => {
  vi.useRealTimers()
})

describe('random save sequences against a pretend computer', () => {
  it(`keeps the owner's text and leaves no flag stuck (${SEEDS.length} seeds x ${STEPS} steps)`, async () => {
    const failed: { seed: number; outcome: Outcome }[] = []
    for (const seed of SEEDS) {
      const outcome = await runSeed(seed, STEPS)
      if (outcome.problems.length) failed.push({ seed, outcome })
    }
    vi.useRealTimers()
    const report = failed
      .slice(0, Number(process.env.FUZZ_SHOW ?? 3))
      .map(({ seed, outcome }) => [`seed ${seed}:`, ...outcome.problems.map((p) => `  ${p}`), ...(failed[0].seed === seed ? outcome.log.map((l) => `    ${l}`) : [])].join('\n'))
      .join('\n')
    if (failed.length) console.log(`failing seeds: ${failed.map((f) => f.seed).join(', ')}`)
    expect(report, `${failed.length} of ${SEEDS.length} seeds failed`).toBe('')
  }, 60_000)
})
