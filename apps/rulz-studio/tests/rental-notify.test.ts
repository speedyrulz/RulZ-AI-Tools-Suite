// The notifications about the rented card: what is news, that it is told once also over a restart, the Electron side,
// the window's calls, and the two fields of the rental's state they stand on.
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { PHONE_INVOKE } from '../src/shared/phone'
import type { RentalState, RentalView } from '../src/shared/rental'
import { createNotificationHandlers, createPageOpener, createRentalNotifier, createToaster, decide, NOTHING_TOLD, NOTICES_FILE_NAME, type Note, type ToastLike } from '../src/main/rental/notify'
import { loadSettings } from '../src/main/settings'
import { HOUR, MINUTE, REQUEST, World } from './rental-manager-world'

const NOW = Date.UTC(2026, 11, 20, 12)
const view = (over: Partial<RentalView> = {}): RentalView =>
  ({ label: 'rulz-studio-00000001', phase: 'ready', dollarsPerHour: 0.3, storageDollarsPerHour: 0.02, ask: null, endAction: null, ...over }) as RentalView
const state = (rental: RentalView | null): RentalState => ({ keys: { vastKeySet: true, hfTokenSet: false }, ssh: { available: true, onAccount: true, error: null }, credit: 1, rental })

let dir: string
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), 'rulz-notify-'))
})
afterEach(() => rmSync(dir, { recursive: true, force: true }))

/** A notifier on the test's folder; a new one is a restart of the app. */
const notifier = (enabled = true) => {
  const shown: string[] = []
  const n = createRentalNotifier({ userDataDir: dir, enabled: () => enabled, show: (x) => void shown.push(x.body), now: () => NOW })
  return { shown, tell: (r: Partial<RentalView> | null) => n.state(state(r === null ? null : view(r))) }
}

describe('what is news about a rental', () => {
  it('is told once, also over state events and a restart, and again for the next rental', () => {
    const a = notifier()
    a.tell({ phase: 'starting' })
    a.tell({})
    a.tell({})
    expect(a.shown).toEqual(['Your rental is ready.'])
    const b = notifier()
    b.tell({})
    expect(b.shown).toEqual([])
    b.tell({ label: 'rulz-studio-00000002' })
    expect(b.shown).toEqual(['Your rental is ready.'])
  })

  it('tells a failed setup with its price, and again after a retry that fails', () => {
    const a = notifier()
    a.tell({ phase: 'installing', setupFailed: true })
    a.tell({ phase: 'installing', setupFailed: true })
    expect(a.shown).toHaveLength(1)
    expect(a.shown[0]).toContain('setup of your rental failed')
    expect(a.shown[0]).toContain('$0.300 per hour')
    a.tell({ phase: 'installing' })
    a.tell({ phase: 'installing', setupFailed: true })
    expect(a.shown).toHaveLength(2)
  })

  it('tells each countdown once, with what happens, when, and what would be lost', () => {
    const a = notifier()
    const ask = { since: NOW, actsAt: NOW + 30 * MINUTE, action: 'stop' as const, missing: 2 }
    a.tell({ phase: 'installing', ask })
    a.tell({ phase: 'installing', ask: { ...ask, missing: 1 } })
    expect(a.shown).toEqual(['Without an answer your rental is stopped in 30 minutes. 2 results are not on this PC yet.'])
    a.tell({ phase: 'installing', ask: { since: NOW + 1, actsAt: NOW + 30 * MINUTE, action: 'destroy', missing: 0 } })
    expect(a.shown[1]).toBe('Without an answer your rental is destroyed in 30 minutes.')
    // the same countdown, but a result went missing: what the user was told does not hold any more
    a.tell({ phase: 'installing', ask: { since: NOW + 1, actsAt: NOW + 20 * MINUTE, action: 'stop', missing: 1 } })
    a.tell({ phase: 'installing', ask: { since: NOW + 1, actsAt: NOW + 20 * MINUTE, action: 'stop', missing: 1 } })
    expect(a.shown.slice(2)).toEqual(['Without an answer your rental is stopped in 20 minutes. 1 result is not on this PC yet.'])
  })

  it('tells a stop with its reason and the price of the disk, but never one the user chose or one of unknown origin', () => {
    const a = notifier()
    a.tell({ phase: 'stopped', stopReason: 'dollars' })
    a.tell({ phase: 'stopped', stopReason: 'dollars' })
    expect(a.shown).toEqual(['Your rental reached its limit in dollars and was stopped. Its disk still costs $0.020 per hour until you destroy it.'])
    a.tell({})
    a.tell({ phase: 'ending', endAction: 'stop', stopReason: 'user' })
    a.tell({ phase: 'stopped', stopReason: 'user' })
    expect(a.shown.slice(1)).toEqual(['Your rental is ready.'])
    // ready again after the restart of a stopped one
    a.tell({ phase: 'starting' })
    a.tell({})
    expect(a.shown.slice(2)).toEqual(['Your rental is ready.'])
    expect(decide(NOTHING_TOLD, state(view({ phase: 'stopped' })), NOW).notes).toEqual([])
    expect(decide(NOTHING_TOLD, state(view({ phase: 'stopped', stopReason: 'unknown', storageDollarsPerHour: null })), NOW).notes[0].body).toBe(
      'Your rental has stopped. Its disk still costs money until you destroy it.'
    )
  })

  it('tells one that is gone once, and a destroy only when the app did it unasked', () => {
    const a = notifier()
    a.tell({ phase: 'stopped', gone: true })
    a.tell({ phase: 'stopped', gone: true })
    expect(a.shown).toEqual([expect.stringContaining('no longer has your rental')])

    for (const [why, told] of [['user', 0], ['no-answer', 1]] as const) {
      const b = notifier()
      const label = `rulz-studio-${why}`
      b.tell({ label, phase: 'ending', endAction: 'destroy', stopReason: why })
      b.tell(null)
      b.tell(null)
      expect(b.shown).toHaveLength(told)
    }
  })

  it('says nothing about a destroy from an empty state of a run that never saw the rental', () => {
    notifier().tell({ phase: 'ending', endAction: 'destroy', stopReason: 'no-answer' })
    const b = notifier()
    b.tell(null)
    expect(b.shown).toEqual([])
  })

  it('shows nothing while switched off, and no old news when switched on', () => {
    const off = notifier(false)
    off.tell({})
    expect(off.shown).toEqual([])
    const on = notifier()
    on.tell({})
    expect(on.shown).toEqual([])
  })

  it('starts empty on a damaged file and keeps it small', () => {
    writeFileSync(join(dir, NOTICES_FILE_NAME), '{ nonsense')
    const a = notifier()
    a.tell({})
    expect(a.shown).toHaveLength(1)
    for (let i = 0; i < 20; i++) a.tell({ label: `rulz-studio-${i}` })
    expect(readFileSync(join(dir, NOTICES_FILE_NAME), 'utf8').length).toBeLessThan(400)
  })

  it('shows before it writes down, so a crash in between repeats instead of losing it', () => {
    let atShow = ''
    const n = createRentalNotifier({
      userDataDir: dir,
      enabled: () => true,
      show: () => {
        try {
          atShow = readFileSync(join(dir, NOTICES_FILE_NAME), 'utf8')
        } catch {
          atShow = 'none'
        }
      }
    })
    n.state(state(view()))
    expect(atShow).toBe('none')
  })
})

class FakeToast implements ToastLike {
  fns: Record<string, (e?: { reason?: string }, error?: string) => void> = {}
  shown = false
  constructor(readonly note: Note) {}
  on(event: string, fn: (e?: { reason?: string }, error?: string) => void): void {
    this.fns[event] = fn
  }
  show(): void {
    this.shown = true
  }
}

describe('the Windows notification', () => {
  const make = (supported = true) => {
    const toasts: FakeToast[] = []
    const onClick = vi.fn()
    const toaster = createToaster({ supported: () => supported, create: (n) => toasts[toasts.push(new FakeToast(n)) - 1], onClick })
    return { toasts, onClick, toaster }
  }

  it('is titled by the app and opens on a click', () => {
    const { toasts, onClick, toaster } = make()
    toaster.show({ title: 'RulZ Render', body: 'x' })
    expect(toasts[0].shown).toBe(true)
    expect(onClick).not.toHaveBeenCalled()
    toasts[0].fns.click()
    expect(onClick).toHaveBeenCalledTimes(1)
  })

  it('says why the test one did not appear', async () => {
    const { toasts, toaster } = make()
    const shown = toaster.test()
    toasts[0].fns.show()
    expect(await shown).toEqual({ error: null })
    const failed = toaster.test()
    toasts[1].fns.failed(undefined, 'blocked by policy')
    vi.spyOn(console, 'error').mockImplementation(() => undefined)
    expect((await failed).error).toContain('blocked by policy')
    expect((await make(false).toaster.test()).error).toContain('cannot show notifications')
  })

  it('answers the test within a few seconds when no event comes', async () => {
    vi.useFakeTimers()
    try {
      const p = make().toaster.test()
      await vi.advanceTimersByTimeAsync(5000)
      expect(await p).toEqual({ error: null })
    } finally {
      vi.useRealTimers()
    }
  })

  it('holds the page back until the window listens', () => {
    const sent: string[] = []
    const o = createPageOpener((p) => void sent.push(p))
    o.open('rental')
    expect(sent).toEqual([])
    o.ready()
    o.ready()
    expect(sent).toEqual(['rental'])
    o.open('rental')
    expect(sent).toHaveLength(2)
    o.loading()
    o.open('rental')
    expect(sent).toHaveLength(2)
  })
})

describe('the switch', () => {
  const settings = () => loadSettings(join(dir, 'settings.json'), { defaultLibraryDir: join(dir, 'pics') })

  it('is on by default, is kept, and is not part of the studio settings', () => {
    const s = settings()
    expect(s.notifications()).toEqual({ rental: true })
    s.setNotifications({ rental: false })
    s.set({ theme: 'light' })
    s.setPhone({ trayNoteShown: true })
    expect(settings().notifications()).toEqual({ rental: false })
    expect(Object.keys(s.get()).filter((k) => /notif/i.test(k))).toEqual([])
  })

  it('takes a plain boolean only, and only from the window', async () => {
    const h = createNotificationHandlers(settings(), { test: async () => ({ error: null }) })
    for (const bad of [undefined, null, false, {}, { rental: 0 }, { rental: 'false' }]) expect(() => h['notifications.set'](bad)).toThrow()
    expect(h['notifications.set']({ rental: false })).toEqual({ rental: false })
    expect(h['notifications.get']()).toEqual({ rental: false })
    expect([...PHONE_INVOKE].filter((c) => /notification/i.test(c))).toEqual([])
    expect(await h['notifications.test']()).toEqual({ error: null })
  })
})

describe('the rental says why', () => {
  vi.setConfig({ testTimeout: 120_000 })
  let w: World
  beforeEach(() => {
    w = new World()
    w.jobs = { open: 1, done: 0, missing: 0 }
  })
  afterEach(() => w.close())

  it('a setup failed, until it is tried again, also after a restart; not a ComfyUI that stops answering', async () => {
    w.pc.installs = 'failed'
    await w.rented()
    await w.run(5 * MINUTE)
    expect((await w.rental()).setupFailed).toBe(true)
    await w.restart()
    expect((await w.rental()).setupFailed).toBe(true)
    w.pc.installs = 'done'
    w.pc.install = 'none'
    expect((await w.svc.retrySetup()).rental?.setupFailed).toBeUndefined()
    await w.run(3 * MINUTE)
    w.pc.comfyAnswers = false
    await w.run(3 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'ready', connected: false })
    expect((await w.rental()).setupFailed).toBeUndefined()
  })

  it("the user's stop, kept over a restart", async () => {
    await w.ready()
    await w.svc.stop(true)
    expect((await w.rental()).stopReason).toBe('user')
    await w.run(MINUTE)
    await w.restart()
    expect(await w.rental()).toMatchObject({ phase: 'stopped', stopReason: 'user' })
  })

  it('which limit was reached', async () => {
    await w.ready({ limits: { hours: 0.5, dollars: 5 } })
    await w.run(31 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'stopped', stopReason: 'hours' })
    await w.close()
    w = new World()
    w.jobs = { open: 1, done: 0, missing: 0 }
    await w.ready({ limits: { hours: 8, dollars: 0.5 } })
    await w.run(2 * HOUR)
    expect(await w.rental()).toMatchObject({ phase: 'stopped', stopReason: 'dollars' })
  })

  it('unknown when it was stopped elsewhere', async () => {
    await w.ready()
    w.vast.only().status = 'exited'
    await w.run(2 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'stopped', stopReason: 'unknown' })
  })

  it('that nobody answered, while the destroy is still under way', async () => {
    w.jobs = { open: 0, done: 1, missing: 0 }
    await w.rented(REQUEST)
    w.vast.obeys = false
    await w.run(45 * MINUTE)
    expect(await w.rental()).toMatchObject({ phase: 'ending', endAction: 'destroy', stopReason: 'no-answer' })
    expect((await w.svc.destroy((await w.rental()).label, false)).rental?.stopReason).toBe('user')
  })

  it('reads notes of an older version, which have no reason', async () => {
    await w.ready()
    await w.svc.stop(true)
    await w.run(MINUTE)
    await w.svc.idle()
    const o = w.onDisk()
    delete o.rental!.stopReason
    delete o.rental!.endCause
    await w.restart()
    writeFileSync(w.file, JSON.stringify(o))
    await w.restart()
    const r = await w.rental()
    expect(r.phase).toBe('stopped')
    expect(r.stopReason).toBeUndefined()
  })
})
