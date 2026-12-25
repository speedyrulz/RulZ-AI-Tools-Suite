import { expect, it } from 'vitest'
import { openNote } from '@shared/flow/rentals'
import type { RunState } from '@shared/flow/run'
import { rented, World } from './world'

// As everyPoint.ts, for a workflow that rents: the runner is ended before every single thing it does. Whatever comes after
// that, one machine is rented and not a second one beside it, and none is left that runs with nobody knowing of it.
// (Its run folders are kept in memory, see memoryFs.ts. rentals.test.ts has the same engine with files on the disk.)

/** What the user does with the workflow, and when. */
interface Way {
  name: string
  then: 'hold' | 'delete'
  /** The user stops it after so long, and what they click from then on. */
  stopAfter?: number
  want: 'done' | 'stopped' | 'closed' | 'failed'
}

const WAYS: Way[] = [
  { name: 'a training and its test', then: 'hold', want: 'done' },
  { name: 'one that is stopped while it trains', then: 'hold', stopAfter: 20_000, want: 'stopped' },
  { name: 'one that is closed while it trains', then: 'delete', stopAfter: 20_000, want: 'closed' },
  // (so its machine, held until then, is ended by the runner's own command)
  { name: 'one whose test fails', then: 'hold', want: 'failed' }
]

interface Told {
  w: World
  points: string[]
  kills: number
  /** So many rents that vast.ai never got were dismissed by the user. */
  dismissed: number
  /** The training was made again, since the machine for its test was ended. */
  again: number
}

async function clickThrough(way: Way, killAt = Infinity, together = false, pauseMs = 0, tended = false): Promise<Told> {
  const w = new World(rented(way.then), 5)
  w.together = together
  w.plans = { 'run crawl': [{ items: 1 }], 'run train': [{ longMs: 30_000 }], ...(way.want === 'failed' ? { 'run lora-test': [{ error: 'failed' }] } : {}) }
  // Never two at a time, whoever is alive.
  // (a plain look: this runs at every tick of the clock, and `expect` is slow)
  w.onTime = () => {
    if (w.vast.billing().length > 1) throw new Error('two machines cost money at once')
  }
  const ends = way.want === 'closed' ? 'close' : 'stop'
  w.ask({ request: 'start' })
  const points: string[] = []
  let kills = 0
  let dismissed = 0
  let again = 0
  let asked = way.stopAfter === undefined
  let from: number | null = null
  const inTime = (): boolean => {
    from ??= w.vast.rented.length ? w.now : null
    if (!asked && from !== null && w.now - from >= way.stopAfter!) {
      asked = true
      w.ask({ request: ends })
    }
    return false
  }
  for (let n = 0; n < 25; n++) {
    const r = await w.engine(kills ? Infinity : killAt - points.length, inTime)
    points.push(...w.points)
    if (r.how === 'killed') {
      kills++
      if (pauseMs) await w.pass(pauseMs)
      if (tended) {
        // The launcher starts again: a runner that only ends what nobody works on, and rents nothing.
        const before = w.vast.rented.length
        w.options = { endsOnly: true }
        await w.engine()
        w.options = {}
        expect(w.vast.rented.length).toBe(before)
        const s = w.state()
        const held = w.vast.billing().filter((m) => !s || !stillWorks(s, m.id))
        expect(held, 'a machine that nobody works on').toEqual([])
      }
    }
    const s = w.state()
    if (!s) continue
    const unknown = s.rentals?.find((x) => openNote(x) && x.rental.instance === null)
    // (a stop that came when all was through already changes nothing)
    if ((s.status === way.want && !unknown) || s.status === 'done') return { w, points, kills, dismissed, again }
    const waits = s.status === 'failed' && unknown
    if (tended && s.status === 'failed' && /Make the training again/.test(s.steps[s.step].error?.message ?? '')) {
      // The launcher ended the machine that was held for the test.
      again++
      w.ask({ request: 'rerun', step: '7-train', settings: null })
    } else if (waits) {
      // The user looks at vast.ai: there is none.
      expect(w.vast.find(unknown.rental.label)).toBeUndefined()
      dismissed++
      w.ask({ request: 'rental', how: 'dismiss', key: unknown.rental.key, label: unknown.rental.label, instance: null })
    } else if (asked && way.stopAfter !== undefined) w.ask({ request: ends })
    else w.ask({ request: 'resume' })
  }
  throw new Error(`it never came to an end: ${JSON.stringify(w.state())}\n${w.events().join('\n')}`)
}

/** The interrupted step has its own job on that machine. */
function stillWorks(s: RunState, instance: number): boolean {
  const out = s.steps[s.step].out
  return (s.status === 'working' || s.status === 'checking') && !!s.rentals?.some((n) => n.rental.instance === instance && !n.rental.held && !!out && n.outs.includes(out))
}

export function everyVastPoint(part: number, parts: number): void {
  for (const way of WAYS) {
    it(`${way.name}: from every point no machine is forgotten and no second one rented, part ${part} of ${parts}`, async () => {
      const whole = await clickThrough(way)
      expect(whole.w.vast.rented).toHaveLength(1)
      whole.w.remove()
      expect(whole.points).toContain('net')
      for (let at = part; at <= whole.points.length; at += parts) {
        const what = whole.points[at - 1]
        const often = what === 'state' || what === 'start' || what === 'net'
        const ways: [boolean, number, boolean][] = [[true, 0, false], ...(often ? ([[false, 0, false], [false, 70_000, false], [true, 0, true]] as [boolean, number, boolean][]) : [])]
        for (const [together, pauseMs, tended] of ways) {
          const where = `ended before point ${at} (${what}), ${together ? 'with' : 'without'} its command, ${pauseMs} ms before the next${tended ? ', with a launcher that starts first' : ''}`
          const { w, kills, dismissed, again } = await clickThrough(way, at, together, pauseMs, tended).catch((e: unknown) => {
            throw new Error(where, { cause: e })
          })
          expect(kills, where).toBe(1)
          expect(w.vast.rented.length, where).toBeLessThanOrEqual(1 + again)
          if (way.want === 'done' || way.want === 'failed') expect(w.vast.rented.length, where).toBe(1 + again)
          expect(again, where).toBeLessThanOrEqual(1)
          expect(dismissed, where).toBeLessThan(2)
          expect(w.vast.billing(), where).toEqual([])
          expect(w.state()!.rentals?.filter(openNote) ?? [], where).toEqual([])
          expect(w.running('jobs'), where).toEqual([])
          if (!again) expect(new Set(w.made).size, where).toBe(w.made.length)
          w.remove()
        }
      }
    }, 600_000)
  }
}
