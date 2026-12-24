// Windows notifications for long jobs (src/main/notify.ts): when they stay away, what they say, where a click goes, and
// that nothing of them reaches a job. No Electron: the notification is a fake.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { BatchRun } from '@shared/batch'
import type { BenchmarkRun } from '@shared/benchmark'
import { DEFAULT_SETTINGS } from '@shared/defaults'
import type { DiscoverDownload, DiscoverDownloadState } from '@shared/discover'
import type { EngineUpdateStatus } from '@shared/engineUpdate'
import type { NotifyTarget, WindowJobEnd } from '@shared/notify'
import type { BenchEnded } from '../src/main/bench/runner'
import type { DatasetEnded } from '../src/main/dataset/service'
import type { JudgeEnded } from '../src/main/judge/service'
import type { QuantizeEnded } from '../src/main/models/quantize'
import { JobNotifier, shortName, toastShower, type NotifyDeps, type Toast } from '../src/main/notify'
import { parseSettings } from '../src/main/settings/schema'

function rig(over: Partial<NotifyDeps> = {}) {
  const f = { enabled: true, focused: false, quitting: false }
  const shown: { title: string; body: string; click: () => void }[] = []
  const opened: NotifyTarget[] = []
  const lines: string[] = []
  const n = new JobNotifier({
    enabled: () => f.enabled,
    windowFocused: () => f.focused,
    quitting: () => f.quitting,
    background: false,
    show: (title, body, click) => void shown.push({ title, body, click }),
    open: (t) => void opened.push(t),
    log: (l) => void lines.push(l),
    ...over
  })
  return { n, f, shown, opened, lines, text: () => shown.map((s) => `${s.title} | ${s.body}`) }
}

const dataset = (o: Partial<DatasetEnded> = {}): DatasetEnded => ({ kind: 'write', id: 'd1', title: 'Greetings', stopped: false, complete: true, done: 12, failed: 0, total: 12, ...o })
const judged = (o: Partial<JudgeEnded> = {}): JudgeEnded => ({ source: 'compare', sourceId: 's1', modelName: 'Judge', stopped: false, failed: false, done: 5, noVerdict: 0, total: 5, ...o })
const quantized = (o: Partial<QuantizeEnded> = {}): QuantizeEnded => ({ name: 'Llama-8B', stopped: false, ok: true, made: 2, total: 2, measureFailed: false, ...o })
const benchRun = (id: string, statuses: string[], status = 'done'): BenchmarkRun => ({ id: `r-${id}`, modelId: id, modelName: `Model ${id}`, status, results: statuses.map((s) => ({ status: s })) }) as unknown as BenchmarkRun
const benched = (o: Partial<BenchEnded> = {}): BenchEnded => ({ runs: [benchRun('a', ['ok', 'ok', 'failed'])], models: 1, stopped: false, ...o })
const batch = (statuses: string[], o: Partial<BatchRun> = {}): BatchRun => ({ label: 'base', modelName: 'model', status: 'done', items: statuses.map((s, i) => ({ taskId: `t${i}`, status: s })), ...o }) as unknown as BatchRun
const wbench = (o: Partial<WindowJobEnd> = {}): WindowJobEnd => ({ kind: 'wbench', state: 'finished', id: 'run-1', name: 'My run', done: 8, failed: 0, total: 8, ...o })
const file = (id: string, state: DiscoverDownloadState, o: Partial<DiscoverDownload> = {}): DiscoverDownload => ({ id, state, name: `${id}.gguf`, group: id, localPath: `C:\\models\\${id}.gguf`, ...o }) as DiscoverDownload
const engine = (runId: number, outcome: EngineUpdateStatus['outcome'], running = false): EngineUpdateStatus => ({ runId, running, outcome }) as EngineUpdateStatus
const built = (o: object = {}): NonNullable<EngineUpdateStatus['outcome']> => ({ ok: true, message: 'Built in C:\\llama', warnings: [], build: { build: 13171, dir: 'C:\\llama' } as never, ...o })

/** Every kind of job, ended by itself. */
const JOBS: [string, (n: JobNotifier) => void, NotifyTarget][] = [
  ['dataset writing', (n) => n.dataset(dataset()), { page: 'datasets', id: 'd1' }],
  ['dataset judging', (n) => n.dataset(dataset({ kind: 'judge' })), { page: 'datasets', id: 'd1' }],
  ['a practice run', (n) => n.batch(batch(['solved']), false), { page: 're' }],
  ['the benchmark', (n) => n.bench(benched()), { page: 'models', view: 'benchmark', id: 'a' }],
  ['Compare judging', (n) => n.judge(judged()), { page: 'chat', view: 'compare', id: 's1' }],
  ['Writing judging', (n) => n.judge(judged({ source: 'wbench', sourceId: 'w1' })), { page: 'writing', view: 'wbench', id: 'w1' }],
  ['quantizing', (n) => n.quantize(quantized()), { page: 'models', view: 'quantize' }],
  ['a download', (n) => (n.downloads([file('a', 'downloading')]), n.downloads([file('a', 'done')])), { page: 'discover' }],
  ['a llama.cpp build', (n) => n.engineUpdate(engine(1, built())), { page: 'settings', view: 'engine' }],
  ['the writing benchmark', (n) => n.windowJob(wbench()), { page: 'writing', view: 'wbench', id: 'run-1' }]
]

let warn: ReturnType<typeof vi.spyOn>
beforeEach(() => void (warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)))
afterEach(() => warn.mockRestore())

describe.each(JOBS)('%s', (_name, end, target) => {
  it('gives one notification, and a click opens its page', () => {
    const r = rig()
    end(r.n)
    expect(r.shown).toHaveLength(1)
    expect(r.opened).toEqual([])
    r.shown[0].click()
    expect(r.opened).toEqual([target])
  })

  it('gives none when it is off, the window is in front or the app is quitting', () => {
    for (const quiet of [{ enabled: false }, { focused: true }, { quitting: true }]) {
      const r = rig()
      Object.assign(r.f, quiet)
      end(r.n)
      expect(r.shown).toEqual([])
    }
  })

  it('only writes its title to the log in a background test run', () => {
    const r = rig({ background: true })
    end(r.n)
    expect(r.shown).toEqual([])
    expect(r.lines).toEqual([expect.stringMatching(/^\[notification\] .+ finished$/)])
    r.f.enabled = false
    end(r.n)
    expect(r.lines).toHaveLength(1)
  })

  it('is not hurt by a notification that throws, nor by a click that does', () => {
    const boom = (): never => {
      throw new Error('no notifications')
    }
    expect(() => end(rig({ show: boom }).n)).not.toThrow()
    expect(() => end(rig({ enabled: boom }).n)).not.toThrow()
    const r = rig({ open: boom })
    end(r.n)
    expect(() => r.shown[0].click()).not.toThrow()
    expect(warn).toHaveBeenCalledTimes(3)
  })
})

describe('after Stop', () => {
  it('nothing is said', () => {
    const r = rig()
    r.n.dataset(dataset({ stopped: true, complete: false, done: 3 }))
    r.n.dataset(dataset({ kind: 'judge', stopped: true, complete: false }))
    r.n.batch(batch(['solved', 'pending'], { status: 'stopped' }), true)
    r.n.bench(benched({ stopped: true }))
    r.n.judge(judged({ stopped: true, failed: true }))
    r.n.quantize(quantized({ stopped: true, ok: false }))
    r.n.engineUpdate(engine(1, built({ ok: false, build: null, cancelled: true })))
    expect(r.shown).toEqual([])
  })
})

describe('the text', () => {
  const said = (end: (n: JobNotifier) => void): string => {
    const r = rig()
    end(r.n)
    expect(r.shown).toHaveLength(1)
    return r.text()[0]
  }

  it('names the job, the run or model, and counts', () => {
    expect(said((n) => n.dataset(dataset({ done: 1200, failed: 3, total: 1203 })))).toBe('Dataset writing finished | Greetings: 1,200 outputs written, 3 failed.')
    expect(said((n) => n.dataset(dataset({ complete: false, done: 1, failed: 1, total: 12 })))).toBe('Dataset writing failed | Greetings: 1 output written, 1 failed, 10 not written.')
    expect(said((n) => n.dataset(dataset({ done: 0, failed: 12 })))).toMatch(/^Dataset writing failed/)
    expect(said((n) => n.dataset(dataset({ kind: 'judge', done: 10, failed: 2 })))).toBe('Dataset judging finished | Greetings: 10 of 12 outputs judged, 2 without a suggestion.')
    expect(said((n) => n.batch(batch(['solved', 'wrong', 'error']), false))).toBe('Practice run finished | base: 1 of 3 tasks solved, 1 with an error.')
    // It stopped by itself: the spending limit, or no host left.
    expect(said((n) => n.batch(batch(['solved', 'pending'], { status: 'stopped', label: '', stopReason: 'The key is refused.' }), false))).toBe('Practice run failed | model: 1 of 2 tasks solved, 1 not run.')
    expect(said((n) => n.bench(benched()))).toBe('Benchmark finished | Model a: 2 of 3 combinations measured.')
    expect(said((n) => n.bench(benched({ runs: [benchRun('a', ['failed'])] })))).toMatch(/^Benchmark failed/)
    expect(said((n) => n.bench(benched({ runs: [benchRun('a', ['ok']), benchRun('b', ['failed']), benchRun('c', ['ok'])], models: 3 })))).toBe('Benchmark finished | 2 of 3 models measured.')
    expect(said((n) => n.judge(judged({ noVerdict: 1 })))).toBe('Compare judging finished | Judge: 4 of 5 pairs judged, 1 without a clear verdict.')
    expect(said((n) => n.judge(judged({ source: 'wbench', failed: true, done: 2 })))).toBe('Writing benchmark judging failed | Judge: 2 of 5 pairs judged.')
    expect(said((n) => n.quantize(quantized({ ok: false, made: 1 })))).toBe('Quantize failed | Llama-8B: 1 of 2 files written.')
    expect(said((n) => n.quantize(quantized({ measureFailed: true })))).toBe('Quantize finished | Llama-8B: 2 of 2 files written. Not every file could be measured.')
    expect(said((n) => n.windowJob(wbench({ state: 'paused', done: 3 })))).toBe('Writing benchmark paused | My run: 3 of 8 outputs written. Another job uses the model.')
    expect(said((n) => n.windowJob(wbench({ name: '', done: 0, failed: 8 })))).toBe('Writing benchmark failed | 0 of 8 outputs written, 8 failed.')
  })

  it('never has a folder or an error of the llama.cpp build in it', () => {
    expect(said((n) => n.engineUpdate(engine(1, built())))).toBe('llama.cpp build finished | Build 13171 is ready to switch to.')
    expect(said((n) => n.engineUpdate(engine(1, built({ ok: false }))))).toBe('llama.cpp build failed | Build 13171 could not be made. The build in use stays.')
    expect(said((n) => n.engineUpdate(engine(1, built({ ok: false, build: null }))))).toBe('llama.cpp build failed | Nothing was built. The build in use stays.')
  })

  it('keeps names short and on one line', () => {
    expect(shortName('  a\r\n\tb\u0000c ')).toBe('a b c')
    expect([...shortName('😀'.repeat(200))]).toHaveLength(80)
    expect(() => encodeURIComponent(shortName('😀'.repeat(200)))).not.toThrow()
    expect(shortName({ toString: () => 'x' })).toBe('')
    expect(said((n) => n.dataset(dataset({ title: 'x'.repeat(5000) }))).length).toBeLessThan(160)
  })
})

describe('downloads', () => {
  /** Sends the lists one after the other and gives what was said. */
  const after = (...lists: DiscoverDownload[][]): string[] => {
    const r = rig()
    for (const l of lists) r.n.downloads(l)
    return r.text()
  }

  it('gives one message when the last of two files is done', () => {
    const r = rig()
    r.n.downloads([file('a', 'downloading'), file('b', 'queued')])
    r.n.downloads([file('a', 'verifying'), file('b', 'queued')])
    r.n.downloads([file('a', 'done'), file('b', 'queued')])
    r.n.downloads([file('a', 'done'), file('b', 'downloading')])
    expect(r.shown).toEqual([])
    r.n.downloads([file('a', 'done'), file('b', 'done')])
    r.n.downloads([file('a', 'done'), file('b', 'done')])
    r.n.downloads([])
    expect(r.text()).toEqual(['Downloads finished | 2 files downloaded.'])
    // The next queue counts from zero.
    r.n.downloads([file('b', 'done'), file('c', 'downloading')])
    r.n.downloads([file('b', 'done'), file('c', 'failed')])
    expect(r.text().slice(1)).toEqual(['Download failed | c.gguf'])
  })

  it('counts the failed ones, and one that was cleared from the list meanwhile', () => {
    expect(after([file('a', 'downloading'), file('b', 'queued')], [file('a', 'failed'), file('b', 'downloading')], [file('a', 'failed'), file('b', 'done')])).toEqual(['Downloads finished | 1 file downloaded, 1 failed.'])
    expect(after([file('a', 'downloading'), file('b', 'queued')], [file('a', 'done'), file('b', 'downloading')], [file('b', 'downloading')], [file('b', 'done')])).toEqual(['Downloads finished | 2 files downloaded.'])
  })

  it('says nothing when the queue ends with a pause or a cancel, nor for files that were not downloaded now', () => {
    expect(after([file('a', 'downloading')], [file('a', 'paused')])).toEqual([])
    expect(after([file('a', 'downloading')], [file('a', 'cancelled')])).toEqual([])
    expect(after([file('a', 'downloading'), file('b', 'queued')], [file('a', 'done'), file('b', 'downloading')], [file('a', 'done'), file('b', 'cancelled')])).toEqual([])
    expect(after([file('a', 'queued')], [])).toEqual([])
    expect(after([file('a', 'done'), file('b', 'failed'), file('c', 'paused')])).toEqual([])
  })

  it('leaves a paused file out of the message', () => {
    expect(after([file('a', 'downloading'), file('b', 'queued')], [file('a', 'downloading'), file('b', 'paused')], [file('a', 'done'), file('b', 'paused')])).toEqual(['Download finished | a.gguf'])
  })

  it('does not bring up a queue later that ended while the window was in front', () => {
    const r = rig()
    r.f.focused = true
    r.n.downloads([file('a', 'downloading')])
    r.n.downloads([file('a', 'done')])
    r.f.focused = false
    r.n.downloads([file('a', 'done')])
    expect(r.shown).toEqual([])
  })

  it('opens My Models for a model update', () => {
    const r = rig()
    const group = 'update:m.gguf'
    r.n.downloads([file('a', 'downloading', { group })])
    r.n.downloads([file('a', 'done', { group })])
    r.shown[0].click()
    expect([r.shown[0].title, r.opened]).toEqual(['Model update finished', [{ page: 'models' }]])
  })
})

describe('the llama.cpp build', () => {
  it('is told once, though its outcome stays in every later status', () => {
    const r = rig()
    r.n.engineUpdate(engine(1, null, true))
    r.n.engineUpdate(engine(1, built()))
    r.n.engineUpdate(engine(1, built()))
    // The next update starts with the old outcome still there or cleared.
    r.n.engineUpdate(engine(2, built(), true))
    expect(r.shown).toHaveLength(1)
    r.n.engineUpdate(engine(2, built({ ok: false })))
    expect(r.shown.map((s) => s.title)).toEqual(['llama.cpp build finished', 'llama.cpp build failed'])
  })

  it('does not bring up later one that ended while the window was in front', () => {
    const r = rig()
    r.f.focused = true
    r.n.engineUpdate(engine(1, built()))
    r.f.focused = false
    r.n.engineUpdate(engine(1, built()))
    expect(r.shown).toEqual([])
  })
})

describe('a job in the window', () => {
  it('is refused when it is not one of the known jobs or states', () => {
    const r = rig()
    for (const bad of [null, undefined, 'wbench', 7, {}, [], { ...wbench(), kind: 'chat' }, { ...wbench(), kind: ['wbench'] }, { ...wbench(), state: 'hacked' }, { ...wbench(), kind: 'toString' }]) r.n.windowJob(bad)
    expect(r.shown).toEqual([])
  })

  it('gets its strings cut and its numbers checked', () => {
    const r = rig()
    r.n.windowJob({ ...wbench(), name: 'x'.repeat(1e6), id: '../../etc', done: -1, failed: 'many', total: Infinity, page: 'settings' })
    expect(r.shown[0].body).toBe(`${'x'.repeat(79)}…: 0 of 0 outputs written.`)
    r.shown[0].click()
    expect(r.opened).toEqual([{ page: 'writing', view: 'wbench' }])
  })
})

describe('the notifications themselves', () => {
  class FakeToast implements Toast {
    listeners = new Map<string, (d: { reason?: string }) => void>()
    visible = false
    on(event: string, fn: (d: { reason?: string }) => void): this {
      this.listeners.set(event, fn)
      return this
    }
    show(): void {
      this.visible = true
    }
    fire(event: string, reason?: string): void {
      this.listeners.get(event)?.({ reason })
    }
  }

  it('are shown and pass on the click', () => {
    const made: FakeToast[] = []
    const show = toastShower(() => (made.push(new FakeToast()), made.at(-1)!))
    const click = vi.fn()
    show('t', 'b', click)
    expect(made[0].visible).toBe(true)
    // Timed out: it waits in the Action Center, where it can still be clicked.
    made[0].fire('close', 'timedOut')
    expect(click).not.toHaveBeenCalled()
    made[0].fire('click')
    expect(click).toHaveBeenCalledTimes(1)
  })

  it('are left out where Windows has none', () => {
    expect(() => toastShower(() => null)('t', 'b', () => undefined)).not.toThrow()
  })
})

describe('the setting', () => {
  it('is on by default, also for settings from before it existed', () => {
    expect(DEFAULT_SETTINGS.notifyWhenDone).toBe(true)
    expect(parseSettings({}).notifyWhenDone).toBe(true)
    expect(parseSettings({ notifyWhenDone: 'yes' }).notifyWhenDone).toBe(true)
    expect(parseSettings({ notifyWhenDone: false }).notifyWhenDone).toBe(false)
  })
})
