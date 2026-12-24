// The one door to the hidden check window: a phone's picture and the agent's checks never run at once, and a check goes first.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { PageReport, PageTarget } from '../src/main/agent/pageCheck'
import { CHECK_BUSY, createPageGate, PageBusy, SHOT_BUSY } from '../src/main/project/pageGate'

const target = (name: string): PageTarget => ({ url: `http://localhost:5173/${name}`, allowedPrefix: 'http://localhost:5173/' })
const report = (url: string): PageReport => ({ url, title: '', messages: [], failedRequests: [], text: '', controls: [], visuals: 0 })
const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 0))

/** A check window whose visits end when the test says so; `log` has what happened, in order. */
function fakeWindow() {
  const log: string[] = []
  const visits: { name: string; signal?: AbortSignal; opts?: unknown; actions?: unknown; end: () => void; fail: (e: Error) => void }[] = []
  let open = 0
  let most = 0
  const gate = createPageGate((t, _wait, signal, actions, opts) => {
    const name = t.url.split('/').pop()!
    log.push(`open ${name}`)
    most = Math.max(most, ++open)
    return new Promise<PageReport>((resolve, reject) => {
      const over = (fn: () => void) => (): void => {
        open--
        log.push(`gone ${name}`)
        fn()
      }
      visits.push({ name, signal, opts, actions, end: over(() => resolve(report(t.url))), fail: (e) => over(() => reject(e))() })
    })
  })
  return { gate, log, visits, most: () => most }
}

describe('page gate', () => {
  it('passes a check on exactly as it was asked', async () => {
    const w = fakeWindow()
    const stop = new AbortController()
    const done = w.gate.check(target('check'), 5, stop.signal, [{ do: 'reload' }], { limitMs: 9, screenshot: true })
    await tick()
    expect(w.visits[0]).toMatchObject({ name: 'check', actions: [{ do: 'reload' }], opts: { limitMs: 9, screenshot: true } })
    expect(w.visits[0].signal).toBe(stop.signal)
    w.visits[0].end()
    expect((await done).url).toBe(target('check').url)
  })

  it('refuses a picture while a check runs, and takes one again afterwards', async () => {
    const w = fakeWindow()
    const check = w.gate.check(target('check'), 0)
    await expect(w.gate.shot(target('shot'), 0, {})).rejects.toThrow(CHECK_BUSY)
    await tick()
    w.visits[0].end()
    await check
    const shot = w.gate.shot(target('shot'), 0, {})
    w.visits[1].end()
    expect((await shot).url).toBe(target('shot').url)
    expect(w.log).toEqual(['open check', 'gone check', 'open shot', 'gone shot'])
  })

  it('refuses a second picture at the same time, without touching the first', async () => {
    const w = fakeWindow()
    const first = w.gate.shot(target('one'), 0, {})
    await expect(w.gate.shot(target('two'), 0, {})).rejects.toThrow(SHOT_BUSY)
    expect(w.visits[0].signal!.aborted).toBe(false)
    w.visits[0].end()
    await first
    expect(w.log).toEqual(['open one', 'gone one'])
  })

  it('a check stops a picture and opens its page only when the picture is fully gone', async () => {
    const w = fakeWindow()
    const shot = w.gate.shot(target('shot'), 0, {})
    const refused = expect(shot).rejects.toThrow(CHECK_BUSY)
    const check = w.gate.check(target('check'), 0)
    expect(w.visits[0].signal!.aborted).toBe(true)
    await tick()
    await tick()
    // The picture is still clearing its storage and filter away.
    expect(w.log).toEqual(['open shot'])
    // Nor can another picture slip in between.
    await expect(w.gate.shot(target('late'), 0, {})).rejects.toThrow(CHECK_BUSY)
    w.visits[0].end()
    await refused
    await tick()
    expect(w.log).toEqual(['open shot', 'gone shot', 'open check'])
    w.visits[1].end()
    await check
    expect(w.most()).toBe(1)
  })

  it('a picture that ends with an error while it is stopped says it was the check, and the check still runs', async () => {
    const w = fakeWindow()
    const refused = expect(w.gate.shot(target('shot'), 0, {})).rejects.toBeInstanceOf(PageBusy)
    const check = w.gate.check(target('check'), 0)
    w.visits[0].fail(new Error('Object has been destroyed'))
    await refused
    await tick()
    w.visits[1].end()
    await check
  })

  it('is free again after a picture or a check that failed', async () => {
    const w = fakeWindow()
    const shot = expect(w.gate.shot(target('shot'), 0, {})).rejects.toThrow('no window today')
    w.visits[0].fail(new Error('no window today'))
    await shot
    const check = expect(w.gate.check(target('check'), 0)).rejects.toThrow('no window today')
    await tick()
    w.visits[1].fail(new Error('no window today'))
    await check
    const again = w.gate.shot(target('again'), 0, {})
    w.visits[2].end()
    await again
  })

  it('is free again when the window code throws at once', async () => {
    const gate = createPageGate(() => {
      throw new Error('at once')
    })
    for (let i = 0; i < 2; i++) {
      await expect(gate.shot(target('shot'), 0, {})).rejects.toThrow('at once')
      await expect(gate.check(target('check'), 0)).rejects.toThrow('at once')
    }
  })

  it('a check that is stopped while it waits for a picture still ends', async () => {
    const w = fakeWindow()
    const refused = expect(w.gate.shot(target('shot'), 0, {})).rejects.toThrow(CHECK_BUSY)
    const stop = new AbortController()
    const check = w.gate.check(target('check'), 0, stop.signal)
    stop.abort()
    w.visits[0].end()
    await refused
    await tick()
    // checkPageInWindow gets the signal that already fired, and ends by itself without opening anything.
    expect(w.visits[1].signal!.aborted).toBe(true)
    w.visits[1].end()
    await check
    const free = w.gate.shot(target('free'), 0, {})
    w.visits[2].end()
    await free
  })

  it('is what the app uses for every page visit', () => {
    const index = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    expect(index.match(/checkPageInWindow/g)).toHaveLength(2) // the import, and the gate made from it
    expect(index).toContain('createPageGate(checkPageInWindow)')
    expect(index.match(/checkPage: pageGate\.check,/g)).toHaveLength(2)
  })
})
