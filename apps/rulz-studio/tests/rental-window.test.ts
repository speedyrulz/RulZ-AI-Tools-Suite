// The rental's way to the window and nowhere else, the question before Studio closes, and the shipped files.
import { readFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import type { RentalApi } from '../src/shared/rental'
import { PHONE_EVENTS, PHONE_INVOKE } from '../src/shared/phone'
import { createRentalHandlers } from '../src/main/rental/handlers'
import { askBeforeQuit, quitQuestion } from '../src/main/rental/quit'

const app = resolve(__dirname, '..')
const read = (file: string): string => readFileSync(join(app, file), 'utf8')

const fake = (): { svc: RentalApi; calls: [string, unknown[]][] } => {
  const calls: [string, unknown[]][] = []
  const svc = new Proxy({} as RentalApi, {
    get: (_t, name) => (...args: unknown[]) => {
      calls.push([String(name), args])
      return Promise.resolve({})
    }
  })
  return { svc, calls }
}

describe('the rental calls', () => {
  it('are all there for the window, and none of them for the phone', () => {
    const handlers = Object.keys(createRentalHandlers(fake().svc))
    const declared = /export interface RentalApi \{([\s\S]*?)\n\}/.exec(read('src/shared/rental.ts'))?.[1] ?? ''
    const names = [...declared.matchAll(/^ {2}(\w+)\(/gm)].map((m) => `rental.${m[1]}`)
    expect(names.length).toBeGreaterThan(20)
    expect([...handlers].sort()).toEqual([...names].sort())
    const preload = read('src/preload/index.ts')
    for (const n of names) expect(preload).toContain(`call('${n}')`)
    expect([...PHONE_INVOKE, ...PHONE_EVENTS].filter((c) => /rental/i.test(c))).toEqual([])
    // The phone host gets `handlers`, which the rental's are never spread into.
    const main = read('src/main/index.ts')
    expect(main.match(/\.\.\.rentalHandlers/g)).toHaveLength(1)
    expect(/createStudioPhoneHost\(\{[\s\S]*?\n {2}\}\)/.exec(main)?.[0]).not.toMatch(/rental/i)
  })

  it('go past open jobs and missing results only with a plain true', async () => {
    const { svc, calls } = fake()
    const h = createRentalHandlers(svc)
    for (const f of [undefined, 1, 'true', {}]) {
      await h['rental.stop'](f)
      await h['rental.destroy']('rulz-studio-00000001', f)
    }
    expect(calls.map(([, a]) => a[a.length - 1])).toEqual(Array(8).fill(false))
    await h['rental.destroy']('rulz-studio-00000001', true)
    expect(calls.at(-1)).toEqual(['destroy', ['rulz-studio-00000001', true]])
  })

  it('refuse a machine that is no number and cut what is too long', async () => {
    const { svc, calls } = fake()
    const h = createRentalHandlers(svc)
    for (const bad of [0, -1, 1.5, '7', null, undefined]) expect(() => h['rental.unignoreMachine'](bad)).toThrow()
    expect(() => h['rental.ignoreMachine'](null)).toThrow()
    await h['rental.ignoreMachine']({ machineId: 7, note: 'x'.repeat(900), gpu: 5, hostId: 'a', dph: Number.NaN })
    expect(calls).toEqual([['ignoreMachine', [{ machineId: 7, note: 'x'.repeat(200), gpu: '', hostId: null, dph: null }]]])
  })
})

describe('closing Studio', () => {
  const info = { label: 'rulz-studio-00000001', dollarsPerHour: 0.27, stopsAt: Date.UTC(2026, 0, 5, 12), selfStopArmed: true, openJobs: 0 }
  const rental = (over: Partial<typeof info> | null = {}) => ({
    quitInfo: vi.fn(() => (over === null ? null : { ...info, ...over })),
    stop: vi.fn(async () => ({}) as never),
    destroy: vi.fn(async () => ({}) as never)
  })

  it('asks nothing when no rental runs', async () => {
    const ask = vi.fn()
    expect(await askBeforeQuit(rental(null), ask, vi.fn())).toBe(true)
    expect(ask).not.toHaveBeenCalled()
  })

  it('does what was chosen, and Esc and Enter change nothing', async () => {
    const r = rental()
    const q = quitQuestion(info)
    expect(q.buttons[q.cancelId]).toBe('Cancel')
    expect(q.defaultId).toBe(q.cancelId)
    expect(await askBeforeQuit(r, async (x) => x.cancelId, vi.fn())).toBe(false)
    expect(await askBeforeQuit(r, async () => 99, vi.fn())).toBe(false)
    expect(await askBeforeQuit(r, async (x) => x.buttons.indexOf('Leave it running'), vi.fn())).toBe(true)
    expect(r.stop).not.toHaveBeenCalled()
    expect(r.destroy).not.toHaveBeenCalled()
    expect(await askBeforeQuit(r, async (x) => x.buttons.indexOf('Stop it and quit'), vi.fn())).toBe(true)
    expect(r.stop).toHaveBeenCalledWith(true)
    expect(await askBeforeQuit(r, async (x) => x.buttons.indexOf('Destroy it and quit'), vi.fn())).toBe(true)
    // Never past missing results.
    expect(r.destroy).toHaveBeenCalledWith(info.label, false)
  })

  it('stays open and says why when the rental could not be ended', async () => {
    const r = rental()
    r.destroy.mockRejectedValue(new Error('2 results are not safely on this PC yet.'))
    const fail = vi.fn(async () => undefined)
    expect(await askBeforeQuit(r, async () => 2, fail)).toBe(false)
    expect(fail).toHaveBeenCalledWith('2 results are not safely on this PC yet.')
  })

  it('says the price, when it stops by itself, and that it may not', () => {
    expect(quitQuestion(info).message).toContain('$0.27 per hour')
    expect(quitQuestion(info).detail).toContain('It stops itself on')
    expect(quitQuestion({ ...info, selfStopArmed: false }).detail).toContain('may go on costing money')
    expect(quitQuestion({ ...info, openJobs: 3 }).detail).toContain('the 3 jobs that are still open on it will fail')
  })
})

it('the installer brings the model list along', () => {
  expect(read('electron-builder.yml')).toMatch(/- from: rentals\r?\n\s+to: rentals/)
})
