import { expect, it } from 'vitest'
import { World } from './world'

// The engine is ended before every single thing it does (each file it writes or removes, each command it starts, each look
// at the programs, each result it hashes), and then started again by a user who clicks what the window offers. In several test files, so that
// they run beside each other: each takes its share of the points.

/** Clicks through the eight steps until the workflow is done. The first engine is ended at `killAt`. */
async function clickThrough(killAt = Infinity, together = false, pauseMs = 0): Promise<{ w: World; points: string[]; kills: number }> {
  const w = new World()
  w.together = together
  // (enough to be looked at and saved a few times, little enough to do it hundreds of times)
  w.plans = { 'run crawl': [{ items: 2 }], 'run train': [{ longMs: 6000, items: 2 }], 'run lora-test': [{ items: 2 }] }
  w.ask({ request: 'start' })
  const points: string[] = []
  let kills = 0
  for (let n = 0; n < 20; n++) {
    const r = await w.engine(kills ? Infinity : killAt - points.length)
    points.push(...w.points)
    if (r.how === 'killed') {
      kills++
      if (pauseMs) await w.pass(pauseMs)
    }
    const s = w.state()
    if (s?.status === 'done') return { w, points, kills }
    // (the state was never saved: the request still lies there)
    if (!s) continue
    const at = s.steps[s.step]
    if (s.status === 'waiting-for-you') {
      const fix = s.step === '2-review' ? { leaveOut: ['0002'], captions: {} } : { leaveOut: [], captions: { '0001': 'mira, smiling' } }
      w.ask({ request: 'continue', step: s.step, attempt: at.attempt, ...fix })
    } else {
      expect(['checking', 'working'], `${s.status}: ${at.error?.message}`).toContain(s.status)
      w.ask({ request: 'resume' })
    }
  }
  throw new Error('it never got done')
}

const results = (w: World): unknown => {
  const s = w.state()!
  return [s.corrections, ...Object.entries(s.steps).map(([id, at]) => [id, at.state, at.attempt, at.out, at.out && w.json(at.out, 'result.json')])]
}

const PARTS = 3

export function everyPoint(part: number): void {
  it(`is carried on from every point, part ${part} of ${PARTS}: nothing made twice, no second long job, the same result`, async () => {
    const whole = await clickThrough()
    const want = results(whole.w)
    const made = whole.w.made.length
    const runsOf = (w: World): number => w.starts.filter((a) => a[0] === 'run').length
    whole.w.remove()
    expect(whole.points.filter((p) => p === 'state').length).toBeGreaterThan(50)
    // each of the six job steps: checked at the beginning, checked again, and run
    expect(whole.points.filter((p) => p === 'start').length).toBe(18)
    expect(whole.points).toContain('hash')
    for (let at = part; at <= whole.points.length; at += PARTS) {
      const what = whole.points[at - 1]
      // Its command ends with it; at the points that count also one that lives on, seen at once or when it has ended long ago.
      const ways: [boolean, number][] = [[true, 0], ...(what === 'state' || what === 'start' ? [[false, 0], [false, 70_000]] as [boolean, number][] : [])]
      for (const [together, pauseMs] of ways) {
        const where = `ended before point ${at} (${what}), ${together ? 'with' : 'without'} its command, ${pauseMs} ms before the next`
        const { w, kills } = await clickThrough(at, together, pauseMs).catch((e: unknown) => {
          throw new Error(where, { cause: e })
        })
        expect(kills, where).toBe(1)
        expect(new Set(w.made).size, where).toBe(w.made.length)
        expect(w.made.length, where).toBe(made)
        expect(w.longStarted.length, where).toBe(1)
        // what was through is not even started again: its result was there
        if (what === 'hash') expect(runsOf(w), where).toBe(6)
        expect(results(w), where).toEqual(want)
        expect(w.running('jobs'), where).toEqual([])
        w.remove()
      }
    }
  }, 600_000)
}
