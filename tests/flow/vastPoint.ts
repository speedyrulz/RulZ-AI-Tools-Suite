import { expect, it } from 'vitest'
import { openNote } from '@shared/flow/rentals'
import type { RunState } from '@shared/flow/run'
import { rented, World } from './world'

// As everyPoint.ts, for a workflow that rents: the runner is ended before every single thing it does. Whatever comes after
// that, one machine is rented and not a second one beside it, and none is left that runs with nobody knowing of it.
// (Its run folders are kept in memory, see memoryFs.ts. service.test.ts and real.test.ts have files on the disk.)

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

/**
 * What else goes wrong once the runner was ended: no command can end a machine, vast.ai cannot be reached, or state.json is
 * gone. The first two last for one run of a launcher that starts; the next one, half an hour later, has to make it good.
 */
type Trouble = 'stuck' | 'down' | 'lost'

/** Nobody can go on without the state: whatever is asked, all machines are ended and none is rented. */
async function withoutState(w: World): Promise<void> {
  const before = w.vast.rented.length
  w.loseState()
  w.options = { endsOnly: true }
  await w.engine()
  w.options = {}
  expect(w.vast.billing(), 'a machine of a workflow without its state').toEqual([])
  for (const request of ['resume', 'stop', 'close']) {
    w.ask({ request })
    await w.engine()
    expect(w.vast.billing(), request).toEqual([])
    // (one that had not begun may begin now)
    if (before) expect(w.vast.rented.length, request).toBe(before)
    else expect(w.vast.rented.length, request).toBeLessThan(2)
  }
}

async function clickThrough(way: Way, killAt = Infinity, together = false, pauseMs = 0, tended = false, trouble: Trouble | null = null): Promise<Told> {
  const w = new World(rented(way.then), 5)
  w.together = together
  w.plans = { 'run crawl': [{ items: 1 }], 'run train': [{ longMs: 30_000 }], ...(way.want === 'failed' ? { 'run lora-test': [{ error: 'failed' }] } : {}) }
  // Never two at a time, whoever is alive.
  // (a plain look: this runs at every tick of the clock, and `expect` is slow)
  w.onTime = () => {
    const { length } = w.vast.billing()
    if (length > 1) throw new Error('two machines cost money at once')
    if (new Set(w.running('--kind rental-end').map((r) => r.cmd)).size > 1) throw new Error('two commands end machines at once')
    if (length && w.look?.sure && !w.look.left.length) throw new Error('it says that none is left, and one costs money')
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
      if (trouble === 'lost') {
        await withoutState(w)
        return { w, points, kills, dismissed, again }
      }
      for (const wrong of tended ? (trouble ? [trouble, null] : [null]) : []) {
        // The launcher starts again: a runner that only ends what nobody works on, and rents nothing.
        const before = w.vast.rented.length
        const { plans } = w
        if (wrong === 'stuck') w.plans = { ...plans, 'run rental-end': [{ stuck: true }] }
        w.vast.down = wrong === 'down'
        w.options = { endsOnly: true }
        await w.engine()
        w.options = {}
        w.vast.down = false
        w.plans = plans
        expect(w.vast.rented.length).toBe(before)
        const s = w.state()
        const held = w.vast.billing().filter((m) => !s || !stillWorks(s, m.id))
        // (what could not be ended is still known, so that the next one tries again)
        if (wrong === 'stuck' && held.length) expect(s?.rentals?.some(openNote), 'a machine that was forgotten').toBe(true)
        else expect(held, 'a machine that nobody works on').toEqual([])
        if (wrong === 'down' && s?.look) expect(s.look.sure && s.look.at > w.now - 1000, 'sure without an answer').toBe(false)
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
        type Try = [boolean, number, boolean, Trouble?]
        // (a command was started, and nobody has saved yet which program it is)
        const unsaved = what === 'state' && whole.points[at - 2] === 'start'
        const ways: Try[] = [
          ...(unsaved ? ([[false, 0, true]] as Try[]) : []),
          [true, 0, false], [true, 0, false, 'lost'],
          ...(often ? ([[false, 0, false], [false, 70_000, false], [true, 0, true], [true, 0, true, 'stuck'], [true, 0, true, 'down'], [false, 0, false, 'lost']] as Try[]) : [])
        ]
        for (const [together, pauseMs, tended, trouble] of ways) {
          const where = `ended before point ${at} (${what}), ${together ? 'with' : 'without'} its command, ${pauseMs} ms before the next${tended ? ', with a launcher that starts first' : ''}${trouble ? `, ${trouble}` : ''}`
          const { w, kills, dismissed, again } = await clickThrough(way, at, together, pauseMs, tended, trouble).catch((e: unknown) => {
            throw new Error(where, { cause: e })
          })
          expect(kills, where).toBe(1)
          if (trouble === 'lost') {
            w.remove()
            continue
          }
          expect(w.vast.rented.length, where).toBeLessThanOrEqual(1 + again)
          if (way.want === 'done' || way.want === 'failed') expect(w.vast.rented.length, where).toBe(1 + again)
          expect(again, where).toBeLessThanOrEqual(1)
          expect(dismissed, where).toBeLessThan(2)
          expect(w.vast.billing(), where).toEqual([])
          // A stopped training deletes its machine, or hands it over running, so it can be deleted as approved. (It hands none over when
          // its runner is gone: a STOP that comes before it has let go of the training finds its input closed, so it stops the machine.)
          if (!trouble && (way.then === 'delete' || together || pauseMs)) expect(w.vast.machines, where).toEqual([])
          expect(w.state()!.rentals?.filter(openNote) ?? [], where).toEqual([])
          expect(w.running('jobs'), where).toEqual([])
          if (!again) expect(new Set(w.made).size, where).toBe(w.made.length)
          w.remove()
        }
      }
    }, 600_000)
  }
}
