import { expect, it, vi } from 'vitest'
import type * as Fs from 'node:fs'
import { openNote } from '@shared/flow/rentals'
import { rentsTwice, World } from './world'

// As vastPoint.ts, for a workflow that rents twice: a machine for the captions, a look at them, and another machine for the
// training and its test. The runner is ended before every single thing it does, and somebody goes on with it.
vi.mock('node:fs', async (real) => (await import('./memoryFs')).memoryFs(await real<typeof Fs>()))

/** What the user has the workflow do while it captions, and what it comes to in the end. */
type Way = { stop: null | 'stop' | 'close'; want: 'done' | 'closed' }

/** `tended`: a launcher starts first, whose runner only ends what nobody works on. */
async function clickThrough(way: Way, killAt = Infinity, together = false, tended = false): Promise<{ w: World; points: string[]; kills: number; dismissed: number; again: number }> {
  const w = new World(rentsTwice(), 20)
  w.together = together
  w.plans = { 'run crawl': [{ items: 1 }], 'run caption': [{ longMs: 30_000 }], 'run train': [{ longMs: 30_000 }] }
  w.onTime = () => {
    const { length } = w.vast.billing()
    if (length > 1) throw new Error('two machines cost money at once')
    if (new Set(w.running('--kind rental-end').map((r) => r.cmd)).size > 1) throw new Error('two commands end machines at once')
  }
  const points: string[] = []
  let [kills, dismissed, again] = [0, 0, 0]
  let asked = way.stop === null
  let from: number | null = null
  const inTime = (): boolean => {
    from ??= w.vast.rented.length ? w.now : null
    if (!asked && from !== null && w.now - from >= 15_000) {
      asked = true
      w.ask({ request: way.stop! })
    }
    return false
  }
  w.ask({ request: 'start' })
  for (let n = 0; n < 25; n++) {
    const r = await w.engine(kills ? Infinity : killAt - points.length, inTime)
    points.push(...w.points)
    if (r.how === 'killed') {
      kills++
      if (tended) {
        const before = w.vast.rented.length
        w.options = { endsOnly: true }
        await w.engine()
        w.options = {}
        expect(w.vast.rented.length).toBe(before)
      }
    }
    const s = w.state()
    if (!s) continue
    // (nobody pays for a machine while the user looks at the captions)
    if (r.how === 'rest' && s.status === 'waiting-for-you') expect(w.vast.machines).toEqual([])
    const unknown = s.rentals?.find((x) => openNote(x) && x.rental.instance === null)
    if ((s.status === way.want && !unknown) || s.status === 'done') return { w, points, kills, dismissed, again }
    if (s.status === 'waiting-for-you') w.ask({ request: 'continue', step: '5-review', attempt: s.steps['5-review'].attempt, leaveOut: [], captions: {} })
    else if (s.status === 'failed' && /Make the training again/.test(s.steps[s.step].error?.message ?? '')) {
      again++
      w.ask({ request: 'rerun', step: '7-train', settings: null })
    } else if (s.status === 'failed' && unknown) {
      expect(w.vast.find(unknown.rental.label)).toBeUndefined()
      dismissed++
      w.ask({ request: 'rental', how: 'dismiss', key: unknown.rental.key, label: unknown.rental.label, instance: null })
    } else w.ask({ request: asked && way.want === 'closed' ? 'close' : 'resume' })
  }
  throw new Error(`it never came to an end: ${JSON.stringify(w.state())}\n${w.events().join('\n')}`)
}

for (const way of [{ stop: null, want: 'done' }, { stop: 'stop', want: 'done' }, { stop: 'close', want: 'closed' }] as Way[]) {
  it(`two machines, one after the other${way.stop ? `, ${way.stop} while it captions` : ''}: from every point none is forgotten and none rented twice`, async () => {
    const whole = await clickThrough(way)
    // (after a Stop, another one captions the rest)
    const most = way.stop === null ? 2 : way.stop === 'stop' ? 3 : 1
    expect(whole.w.vast.rented).toHaveLength(most)
    whole.w.remove()
    expect(whole.points.length).toBeGreaterThan(50)
    for (let at = 1; at <= whole.points.length; at++) {
      const what = whole.points[at - 1]
      // (as in vastPoint.ts: the points where something is saved, started or asked are the ones that matter most)
      const often = what === 'state' || what === 'start' || what === 'net'
      for (const [together, tended] of [[true, false], ...(often ? [[false, false], [true, true]] : [])] as [boolean, boolean][]) {
        const where = `ended before point ${at} (${what}), ${together ? 'with' : 'without'} its command${tended ? ', with a launcher that starts first' : ''}`
        const { w, kills, dismissed, again } = await clickThrough(way, at, together, tended).catch((e: unknown) => {
          throw new Error(where, { cause: e })
        })
        expect(kills, where).toBe(1)
        expect(dismissed, where).toBeLessThan(2)
        expect(w.vast.rented.length, where).toBeLessThanOrEqual(most + again)
        expect(w.vast.billing(), where).toEqual([])
        expect(w.state()!.rentals?.filter(openNote) ?? [], where).toEqual([])
        expect(w.running('jobs'), where).toEqual([])
        // each machine was only ever ended by the app that rented it
        for (const [i, a] of w.starts.entries()) {
          if (a[0] !== 'run' || a[2] !== 'rental-end') continue
          expect(w.endsOf(a), where).toEqual([w.startedOf[i] === 'training-captioner' ? 'rulz-cap' : 'rulz-trainer'])
        }
        w.remove()
      }
    }
  }, 600_000)
}
