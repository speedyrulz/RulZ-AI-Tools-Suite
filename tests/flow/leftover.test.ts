import { describe, expect, it } from 'vitest'
import type { JobFile } from '@shared/flow/contract'
import { endUnnamed } from '../../src/runner/leftover'
import type { Proc } from '../../src/runner/processes'

// A command that was started by a runner that was ended before it could save which program it is.

const T = 1_797_780_000_000
const proc = (pid: number, more: Partial<Proc> = {}): Proc => ({ pid, ppid: 1, path: 'C:\\x\\python.exe', created: `${new Date(T).toISOString().slice(0, -1)}0000Z`, marked: false, ...more })

function pc(rows: Proc[] | null, o: { endsAt?: number; stubborn?: boolean } = {}): { tools: Parameters<typeof endUnnamed>[3]; killed: number[]; now(): number } {
  let now = T + 5000
  const killed: number[] = []
  const tools = {
    list: () => Promise.resolve(rows && rows.filter((r) => !killed.includes(r.pid) && !(r.pid === 7 && now >= (o.endsAt ?? Infinity)))),
    act: (items: { pid: number }[]) => {
      if (!o.stubborn) killed.push(...items.map((i) => i.pid))
      return Promise.resolve([])
    },
    sleep: (ms: number) => ((now += ms), Promise.resolve()),
    idle: (ms: number) => ((now += ms), Promise.resolve()),
    now: () => now
  }
  return { tools, killed, now: () => now }
}
const none = (): 'none' => 'none'

describe('a command that nobody saved', () => {
  it('is over at once when no program has its command line', async () => {
    const p = pc([proc(8)])
    expect(await endUnnamed(['x'], none, 60_000, p.tools)).toEqual({ over: true })
    expect(p.now()).toBe(T + 5000)
  })

  it('gets the time to end by itself, and is ended after that', async () => {
    const soon = pc([proc(7, { marked: true }), proc(8)], { endsAt: T + 20_000 })
    expect(await endUnnamed(['x'], none, 60_000, soon.tools)).toEqual({ over: true })
    expect(soon.killed).toEqual([])
    const late = pc([proc(7, { marked: true }), proc(8)])
    expect(await endUnnamed(['x'], none, 60_000, late.tools)).toEqual({ over: true })
    expect(late.killed).toEqual([7])
    expect(late.now()).toBeGreaterThanOrEqual(T + 65_000)
  })

  it('is known from then on when it would not end, and nothing is certain without a list', async () => {
    const p = pc([proc(7, { marked: true })], { stubborn: true })
    expect(await endUnnamed(['x'], none, 60_000, p.tools)).toMatchObject({ over: false, known: [{ pid: 7, startedAt: T, own: true }] })
    expect(await endUnnamed(['x'], none, 60_000, pc(null).tools)).toEqual({ over: false, procs: [] })
  })

  it('one that is listed without its start time is waited for, not for ever, and never ended', async () => {
    const p = pc([proc(7, { marked: true, created: '' })])
    expect(await endUnnamed(['x'], none, 60_000, p.tools)).toMatchObject({ over: false, procs: [{ pid: 7 }] })
    expect(p.killed).toEqual([])
    expect(p.now()).toBeLessThan(T + 120_000)
    expect(await endUnnamed(['x'], none, 60_000, pc([proc(7, { marked: true, created: '' })], { endsAt: T + 20_000 }).tools)).toEqual({ over: true })
  })

  it('a program that its job.json names is waited for, and never ended', async () => {
    const job = (startedAt: number) => (): JobFile => ({ key: 'rulz-flow-0000000000000001', state: 'started', programs: [{ pid: 7, startedAt, exe: 'python.exe' }], rentals: [] })
    const p = pc([proc(7)])
    expect(await endUnnamed(['x'], job(T), 60_000, p.tools)).toMatchObject({ over: false, procs: [{ pid: 7 }] })
    expect(p.killed).toEqual([])
    expect(await endUnnamed(['x'], job(T), 60_000, pc([proc(7)], { endsAt: T + 20_000 }).tools)).toEqual({ over: true })
    // (the same process id, and another program)
    expect(await endUnnamed(['x'], job(T - 3_600_000), 60_000, pc([proc(7)]).tools)).toEqual({ over: true })
  })
})
