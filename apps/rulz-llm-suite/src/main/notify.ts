// One Windows notification when a long job ends by itself while the window is not in front. This only watches: nothing here
// changes a job, and nothing it throws reaches one. The text has the job, a run or model name and counts; never a prompt,
// a reply, criteria, an error's text or a file path. No Electron import: tests can load this file.
import type { BatchRun } from '@shared/batch'
import type { DiscoverDownload, DiscoverDownloadState } from '@shared/discover'
import type { EngineUpdateStatus } from '@shared/engineUpdate'
import { WINDOW_JOBS, WINDOW_JOB_STATES, type NotifyTarget, type WindowJobEnd } from '@shared/notify'
import type { BenchEnded } from './bench/runner'
import type { DatasetEnded } from './dataset/service'
import type { JudgeEnded } from './judge/service'
import type { QuantizeEnded } from './models/quantize'

export interface NotifyDeps {
  /** The notifyWhenDone setting. */
  enabled: () => boolean
  /** The window is visible, not minimized and has the focus. */
  windowFocused: () => boolean
  quitting: () => boolean
  /** RULZ_BACKGROUND: a test run of the app shows nothing and writes a line to the log instead. */
  background: boolean
  show: (title: string, body: string, onClick: () => void) => void
  /** Brings the window to the front on this page. */
  open: (target: NotifyTarget) => void
  log?: (line: string) => void
}

const NAME_MAX = 80

/** A name on one line, cut to its limit (never in the middle of a character). */
export function shortName(raw: unknown, max = NAME_MAX): string {
  // eslint-disable-next-line no-control-regex
  const s = [...(typeof raw === 'string' ? raw.slice(0, 2000) : '').replace(/[\u0000-\u001f\u007f\s]+/g, ' ').trim()]
  return s.length > max ? `${s.slice(0, max - 1).join('').trimEnd()}…` : s.join('')
}

const num = (n: number): string => n.toLocaleString('en-US')
const plural = (n: number, one: string): string => `${num(n)} ${one}${n === 1 ? '' : 's'}`
/** "12 outputs written, 1 failed.": the first part always, the others when there are any. */
const counts = (first: string, ...rest: [number, string][]): string => `${[first, ...rest.filter(([n]) => n > 0).map(([n, what]) => `${num(n)} ${what}`)].join(', ')}.`
const named = (name: string, text: string): string => (name ? `${name}: ${text}` : text)

const ACTIVE: DiscoverDownloadState[] = ['queued', 'downloading', 'verifying']

export class JobNotifier {
  /** Downloads seen waiting or running since the queue was last empty, each with its last state. */
  private downloading = new Map<string, Pick<DiscoverDownload, 'state' | 'name' | 'group'>>()
  /** The last llama.cpp update whose end was handled. */
  private engineRun = 0

  constructor(private readonly deps: NotifyDeps) {}

  /** Runs `fn`; a failure in here is logged and goes no further. */
  private guard(fn: () => void): void {
    try {
      fn()
    } catch (err) {
      console.warn(`Could not show a notification: ${err instanceof Error ? err.message : String(err)}`)
    }
  }

  private tell(title: string, body: string, target: NotifyTarget): void {
    const d = this.deps
    if (!d.enabled() || d.quitting()) return
    if (d.background) return (d.log ?? console.log)(`[notification] ${title}`)
    if (d.windowFocused()) return
    d.show(title, body, () => this.guard(() => d.open(target)))
  }

  dataset(e: DatasetEnded): void {
    this.guard(() => {
      if (e.stopped) return
      const ok = e.complete && !(e.done === 0 && e.failed > 0)
      const text =
        e.kind === 'write'
          ? counts(`${plural(e.done, 'output')} written`, [e.failed, 'failed'], [e.total - e.done - e.failed, 'not written'])
          : counts(`${num(e.done)} of ${plural(e.total, 'output')} judged`, [e.failed, 'without a suggestion'])
      this.tell(`${e.kind === 'write' ? 'Dataset writing' : 'Dataset judging'} ${ok ? 'finished' : 'failed'}`, named(shortName(e.title), text), { page: 'datasets', id: e.id })
    })
  }

  /** `stopped`: the user (or the app that started it over the API) stopped the run. */
  batch(run: BatchRun, stopped: boolean): void {
    this.guard(() => {
      if (stopped) return
      const of = (...s: string[]): number => run.items.filter((i) => s.includes(i.status)).length
      const [solved, errors, left] = [of('solved'), of('error'), of('pending', 'running')]
      const models = run.models?.length ?? 0
      const name = shortName(run.label) || (models > 1 ? plural(models, 'model') : shortName(run.modelName))
      const ok = run.status === 'done' && errors < run.items.length
      this.tell(`Practice run ${ok ? 'finished' : 'failed'}`, named(name, counts(`${num(solved)} of ${plural(run.items.length, 'task')} solved`, [errors, 'with an error'], [left, 'not run'])), { page: 're' })
    })
  }

  /** The load-settings benchmark: once for the whole queue. */
  bench(e: BenchEnded): void {
    this.guard(() => {
      if (e.stopped || !e.runs.length) return
      const measured = e.runs.map((r) => r.results.filter((x) => x.status === 'ok').length)
      const models = e.runs.filter((r, i) => r.status === 'done' && measured[i] > 0).length
      const first = e.runs[0]
      const body =
        e.models > 1
          ? counts(`${num(models)} of ${plural(e.models, 'model')} measured`)
          : named(shortName(first.modelName), counts(`${num(measured[0])} of ${plural(first.results.length, 'combination')} measured`))
      this.tell(`Benchmark ${models > 0 ? 'finished' : 'failed'}`, body, { page: 'models', view: 'benchmark', id: first.modelId })
    })
  }

  judge(e: JudgeEnded): void {
    this.guard(() => {
      if (e.stopped) return
      const verdicts = e.done - e.noVerdict
      const ok = !e.failed && !(verdicts === 0 && e.noVerdict > 0)
      const compare = e.source === 'compare'
      this.tell(
        `${compare ? 'Compare judging' : 'Writing benchmark judging'} ${ok ? 'finished' : 'failed'}`,
        named(shortName(e.modelName), counts(`${num(verdicts)} of ${plural(e.total, 'pair')} judged`, [e.noVerdict, 'without a clear verdict'])),
        compare ? { page: 'chat', view: 'compare', id: e.sourceId } : { page: 'writing', view: 'wbench', id: e.sourceId }
      )
    })
  }

  quantize(e: QuantizeEnded): void {
    this.guard(() => {
      if (e.stopped) return
      const body = named(shortName(e.name), `${counts(`${num(e.made)} of ${plural(e.total, 'file')} written`)}${e.measureFailed ? ' Not every file could be measured.' : ''}`)
      this.tell(`Quantize ${e.ok ? 'finished' : 'failed'}`, body, { page: 'models', view: 'quantize' })
    })
  }

  /** The Discover list after each change: one message when nothing waits or runs any more. */
  downloads(list: DiscoverDownload[]): void {
    this.guard(() => {
      const seen = this.downloading
      const now = new Map(list.map((d) => [d.id, d]))
      let endedByItself = false
      for (const [id, was] of seen) {
        const d = now.get(id)
        // Taken off the list: a finished one still counts.
        if (!d) {
          if (ACTIVE.includes(was.state)) seen.delete(id)
        } else if (ACTIVE.includes(was.state) && (d.state === 'done' || d.state === 'failed')) endedByItself = true
      }
      for (const d of list) if (seen.has(d.id) || ACTIVE.includes(d.state)) seen.set(d.id, { state: d.state, name: d.name, group: d.group })
      const all = [...seen.values()]
      if (!all.length || all.some((d) => ACTIVE.includes(d.state))) return
      seen.clear()
      // The last one was paused or cancelled: the user ended the queue.
      if (!endedByItself) return
      const ended = all.filter((d) => d.state === 'done' || d.state === 'failed')
      const done = ended.filter((d) => d.state === 'done').length
      const update = ended.every((d) => d.group.startsWith('update:'))
      const what = update ? 'Model update' : ended.length === 1 ? 'Download' : 'Downloads'
      this.tell(`${what} ${done === 0 ? 'failed' : 'finished'}`, ended.length === 1 ? shortName(ended[0].name) : counts(`${plural(done, 'file')} downloaded`, [ended.length - done, 'failed']), { page: update ? 'models' : 'discover' })
    })
  }

  /** The llama.cpp updater's status after each change. Its last outcome stays in it, so each update is handled once. */
  engineUpdate(s: EngineUpdateStatus): void {
    this.guard(() => {
      if (s.running || !s.outcome || s.runId <= this.engineRun) return
      this.engineRun = s.runId
      if (s.outcome.cancelled) return
      const build = s.outcome.build ? `Build ${s.outcome.build.build}` : ''
      const body = s.outcome.ok ? `${build || 'The new build'} is ready to switch to.` : `${build ? `${build} could not be made` : 'Nothing was built'}. The build in use stays.`
      this.tell(`llama.cpp build ${s.outcome.ok ? 'finished' : 'failed'}`, body, { page: 'settings', view: 'engine' })
    })
  }

  /** A job that ran in the window. What the window sends is not trusted: a fixed list of jobs, short strings, whole numbers. */
  windowJob(raw: unknown): void {
    this.guard(() => {
      const j = (raw && typeof raw === 'object' ? raw : {}) as Partial<Record<keyof WindowJobEnd, unknown>>
      if (!WINDOW_JOBS.some((k) => k === j.kind)) return
      const state = WINDOW_JOB_STATES.find((s) => s === j.state)
      if (!state) return
      const whole = (n: unknown): number => (typeof n === 'number' && Number.isSafeInteger(n) && n > 0 ? n : 0)
      const [done, failed, total] = [whole(j.done), whole(j.failed), whole(j.total)]
      const id = typeof j.id === 'string' && /^[\w-]{1,64}$/.test(j.id) ? j.id : undefined
      const shown = state === 'finished' && done === 0 && failed > 0 ? 'failed' : state
      const text = counts(`${num(done)} of ${plural(total, 'output')} written`, [failed, 'failed'])
      this.tell(`Writing benchmark ${shown}`, named(shortName(j.name), `${text}${state === 'paused' ? ' Another job uses the model.' : ''}`), { page: 'writing', view: 'wbench', ...(id ? { id } : {}) })
    })
  }
}

/** The part of Electron's Notification used here. */
export interface Toast {
  on(event: 'click' | 'failed', listener: () => void): unknown
  on(event: 'close', listener: (details: { reason?: string }) => void): unknown
  show(): void
}

/**
 * Shows notifications and keeps the newest ones: one that is garbage collected loses its click. A notification that timed
 * out waits in the Action Center and can still be clicked there, so only a dismissed one is let go.
 */
export function toastShower(make: (title: string, body: string) => Toast | null, keep = 20): NotifyDeps['show'] {
  const kept = new Set<Toast>()
  return (title, body, onClick) => {
    const toast = make(title, body)
    if (!toast) return
    kept.add(toast)
    for (const old of kept) {
      if (kept.size <= keep) break
      kept.delete(old)
    }
    toast.on('click', () => {
      kept.delete(toast)
      onClick()
    })
    toast.on('failed', () => void kept.delete(toast))
    toast.on('close', (details) => {
      if (details?.reason !== 'timedOut') kept.delete(toast)
    })
    toast.show()
  }
}
