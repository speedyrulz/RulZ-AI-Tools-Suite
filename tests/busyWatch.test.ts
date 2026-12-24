import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import { describe, expect, it, vi } from 'vitest'
import { readStatusAnswer } from '@shared/running'
import type { AppWork } from '@shared/types'
import { BUSY_EVERY_MS, BUSY_SILENT_MS, BusyWatch, type BusyTarget, type WorkAnswer } from '../src/main/busyWatch'
import { workPage } from '../src/main/process'

const busy = (what = 'Training run'): WorkAnswer => readStatusAnswer(200, JSON.stringify({ busy: true, what }))
const idle = (): WorkAnswer => readStatusAnswer(200, '{"busy":false}')
const target = (id: string, port: number, confirmed = true): BusyTarget => ({ id, port, confirmed })

function setup() {
  const s = {
    targets: [target('a', 1)] as BusyTarget[],
    answers: new Map<number, WorkAnswer>(),
    asked: [] as number[],
    awake: [] as boolean[],
    emitted: [] as [string, AppWork | null][],
    logs: [] as string[],
    enabled: true,
    visible: true,
    clock: 0,
    timers: [] as { fn: () => void; ms: number }[],
    failTargets: false,
    gate: null as Promise<void> | null
  }
  const watch = new BusyWatch({
    targets: async () => {
      if (s.failTargets) throw new Error('no list')
      return s.targets
    },
    ask: async (port) => {
      s.asked.push(port)
      if (s.gate) await s.gate
      return s.answers.get(port) ?? 'refused'
    },
    awake: { set: (on) => s.awake.push(on) },
    enabled: () => s.enabled,
    visible: () => s.visible,
    emit: (id, work) => s.emitted.push([id, work]),
    log: (line) => s.logs.push(line),
    now: () => s.clock,
    timers: {
      set: (fn, ms) => {
        const t = { fn, ms }
        s.timers.push(t)
        return t
      },
      clear: (h) => {
        s.timers = s.timers.filter((t) => t !== h)
      }
    }
  })
  /** One look, a period later. */
  const look = async (answer?: WorkAnswer, ms = BUSY_EVERY_MS): Promise<void> => {
    if (answer !== undefined) s.answers.set(1, answer)
    s.clock += ms
    await watch.tick()
  }
  const awake = (): boolean => s.awake.at(-1) ?? false
  return { s, watch, look, awake }
}

describe('keeping the PC awake', () => {
  it('holds while busy and lets go when the app says it is not', async () => {
    const { s, look } = setup()
    await look(busy())
    await look(busy())
    await look(idle())
    expect(s.awake).toEqual([true, false])
    expect(s.emitted.at(-1)).toEqual(['a', { state: 'none' }])
    expect(s.emitted[0]).toEqual(['a', { state: 'busy', what: 'Training run' }])
  })

  it('one refused connection keeps the hold, two in a row release it', async () => {
    const { s, look, awake } = setup()
    await look(busy())
    await look('refused')
    expect(awake()).toBe(true)
    expect(s.emitted.at(-1)).toEqual(['a', null])
    await look('silent')
    await look('refused')
    expect(awake()).toBe(true)
    await look('refused')
    expect(awake()).toBe(false)
  })

  it('no answer keeps the hold for 10 minutes, then releases it and logs once', async () => {
    const { s, look, awake } = setup()
    await look(busy())
    await look('silent')
    await look('silent', BUSY_SILENT_MS - 1)
    expect(awake()).toBe(true)
    expect(s.emitted.at(-1)).toEqual(['a', { state: 'unknown' }])
    await look('silent', 1)
    await look('silent')
    expect(awake()).toBe(false)
    expect(s.logs).toHaveLength(1)
  })

  it('an unreadable answer counts as no answer', async () => {
    const { s, look, awake } = setup()
    await look(busy())
    await look(readStatusAnswer(404, 'no'))
    await look(readStatusAnswer(200, '{"name":"x"}'), BUSY_SILENT_MS - 1)
    expect(awake()).toBe(true)
    expect(s.emitted.at(-1)).toEqual(['a', { state: 'unknown' }])
    await look(undefined, 1)
    expect(awake()).toBe(false)
  })

  it('a good answer starts both counts again', async () => {
    const { look, awake } = setup()
    await look(busy())
    await look('silent')
    await look(busy(), BUSY_SILENT_MS)
    await look('silent')
    await look('silent', BUSY_SILENT_MS - 1)
    expect(awake()).toBe(true)
    await look('refused')
    await look(busy())
    await look('refused')
    expect(awake()).toBe(true)
  })

  it('one busy app among idle ones holds', async () => {
    const { s, watch, awake } = setup()
    s.targets = [target('a', 1), target('b', 2), target('c', 3)]
    s.answers.set(1, idle()).set(2, busy()).set(3, idle())
    await watch.tick()
    expect(awake()).toBe(true)
  })

  it('an unconfirmed busy port holds but is shown on no app', async () => {
    const { s, look, awake } = setup()
    s.targets = [target('a', 1, false)]
    await look(busy())
    expect(awake()).toBe(true)
    expect(s.emitted).toEqual([])
  })

  it('of several ports of one app, busy wins, then none, then unknown', async () => {
    const { s, watch } = setup()
    s.targets = [target('a', 1), target('a', 2), target('a', 3)]
    s.answers.set(1, 'silent').set(2, idle())
    await watch.tick()
    expect(s.emitted).toEqual([['a', { state: 'none' }]])
    s.answers.set(3, busy('x'))
    await watch.tick()
    expect(s.emitted.at(-1)).toEqual(['a', { state: 'busy', what: 'x' }])
  })

  it('takes back what it said, once, when an app is no longer a target', async () => {
    const { s, look } = setup()
    await look(idle())
    s.targets = []
    await look()
    await look()
    expect(s.emitted).toEqual([
      ['a', { state: 'none' }],
      ['a', null]
    ])
  })

  it('with the setting off releases the PC and, hidden, asks nothing', async () => {
    const { s, look, awake } = setup()
    await look(busy())
    s.enabled = false
    s.visible = false
    s.asked = []
    await look()
    expect(awake()).toBe(false)
    expect(s.asked).toEqual([])
    s.visible = true
    await look()
    expect(s.asked).toEqual([1])
    expect(awake()).toBe(false)
  })

  it('still asks a held port that left the targets', async () => {
    const { s, look, awake } = setup()
    await look(busy())
    s.targets = []
    await look()
    expect(s.asked).toEqual([1, 1])
    expect(awake()).toBe(true)
    await look('refused')
    await look('refused')
    expect(awake()).toBe(false)
  })

  it('keeps the hold and goes on when the targets cannot be listed', async () => {
    const { s, watch, look, awake } = setup()
    await look(busy())
    s.failTargets = true
    s.answers.set(1, 'silent')
    watch.start()
    await vi.waitFor(() => expect(s.timers).toHaveLength(1))
    expect(awake()).toBe(true)
    expect(s.timers[0].ms).toBe(BUSY_EVERY_MS)
    // The held port is still asked, so the hold can end.
    expect(s.asked).toEqual([1, 1])
    await look(idle())
    expect(awake()).toBe(false)
  })

  it('counts asking that throws as no answer', async () => {
    const { s, look, awake } = setup()
    await look(busy())
    s.gate = Promise.reject(new Error('broken'))
    s.gate.catch(() => undefined)
    await look()
    expect(awake()).toBe(true)
    await look(undefined, BUSY_SILENT_MS)
    expect(awake()).toBe(false)
  })

  it('does not take back what the look at the running apps said while it was asking', async () => {
    const { s, watch } = setup()
    s.targets = [target('a', 1, false)]
    s.answers.set(1, busy())
    let open = (): void => undefined
    s.gate = new Promise((r) => (open = r))
    s.clock += BUSY_EVERY_MS
    const run = watch.tick()
    await vi.waitFor(() => expect(s.asked).toEqual([1]))
    watch.observe('a', 1, busy() as never)
    open()
    await run
    expect(s.emitted).toEqual([['a', { state: 'busy', what: 'Training run' }]])
    // The next look has no confirmed port for it either: now it goes.
    await watch.tick()
    expect(s.emitted.at(-1)).toEqual(['a', null])
  })

  it('does not ask again what the look at the running apps just read', async () => {
    const { s, watch, look, awake } = setup()
    watch.observe('a', 1, busy() as never)
    expect(awake()).toBe(true)
    await look(idle(), BUSY_EVERY_MS - 1)
    expect(s.asked).toEqual([])
    expect(awake()).toBe(true)
    await look(undefined, 1)
    expect(s.asked).toEqual([1])
    expect(awake()).toBe(false)
  })

  it('ignores anything but a good answer from that look', () => {
    const { s, watch } = setup()
    watch.observe('a', 1, null)
    watch.observe('a', 1, readStatusAnswer(404, ''))
    expect(s.emitted).toEqual([])
    expect(s.awake).toEqual([])
  })

  it('never runs two looks at once, and a kick meanwhile looks once more after', async () => {
    const { s, watch } = setup()
    let open!: () => void
    s.gate = new Promise((r) => (open = r))
    watch.start()
    watch.kick()
    watch.kick()
    expect(watch.tick()).toBe(watch.tick())
    await vi.waitFor(() => expect(s.asked).toEqual([1]))
    expect(s.timers).toEqual([])
    s.gate = null
    open()
    await vi.waitFor(() => expect(s.timers).toHaveLength(1))
    expect(s.asked).toEqual([1, 1])
  })

  it('does nothing before it is started', () => {
    const { s, watch } = setup()
    watch.kick()
    expect(s.asked).toEqual([])
    expect(s.timers).toEqual([])
  })

  it('once disposed releases the PC, stops its timer and ignores what comes later', async () => {
    const { s, watch, look } = setup()
    await look(busy())
    let open!: () => void
    s.gate = new Promise((r) => (open = r))
    watch.start()
    await vi.waitFor(() => expect(s.asked).toHaveLength(2))
    watch.dispose()
    const emitted = s.emitted.length
    open()
    await new Promise((r) => setTimeout(r, 0))
    watch.observe('a', 1, busy() as never)
    watch.kick()
    expect(s.awake).toEqual([true, false])
    expect(s.emitted).toHaveLength(emitted)
    expect(s.timers).toEqual([])
  })
})

describe('asking a port about its work', () => {
  const listen = (server: Server): Promise<number> =>
    new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve((server.address() as AddressInfo).port)))
  const close = (server: Server): Promise<void> => new Promise((resolve) => server.close(() => resolve()))

  it('reads a good answer, and tells a refused connection apart', async () => {
    const server = createServer((req, res) => res.end(req.url === '/_rulz/status' ? '{"busy":true,"what":"Crawl"}' : ''))
    const port = await listen(server)
    try {
      expect(await workPage(port)).toMatchObject({ status: 200, busyKnown: true, busy: 'Crawl' })
    } finally {
      await close(server)
    }
    expect(await workPage(port)).toBe('refused')
  })
})
