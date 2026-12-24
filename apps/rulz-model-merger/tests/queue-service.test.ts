import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { QUEUE_INTERRUPTED_TEXT, QUEUE_KINDS, QUEUE_MAX_ENTRIES, QUEUE_RESTART_REASON, QUEUE_VERSION, type QueueAddRequest, type QueueKind, type QueueState } from '@shared/queue'
import { QUANT_QUEUE_NO_RENTAL } from '@shared/quant'
import { BusyError, TargetError } from '../src/main/queue/busy'
import { validateMixBuildRequest, validateQuickQuantRecipe } from '../src/main/queue/validate'
import { QUEUE_MOVED_NOTE, QueueService, type JobView, type PrecheckResult, type QueueAdapter, type QueueHost, type QueueStoreLike, type TargetNow } from '../src/main/queue/service'
import { QueueStore, type QueueLoad } from '../src/main/queue/store'

// ---------------------------------------------------------------- fakes (no real timers: gates and fake timers)

class Gate {
  promise: Promise<void>
  open!: () => void
  constructor() {
    this.promise = new Promise<void>((r) => {
      this.open = r
    })
  }
}

class FakeAdapter implements QueueAdapter {
  readonly needsTarget: boolean
  readonly changedText = 'The workflow file changed since this job was added. Add it again.'
  readonly started: unknown[] = []
  readonly cancelled: string[] = []
  jobs = new Map<string, JobView>()
  listeners = new Set<(j: JobView) => void>()
  stampValue: string | null = null
  precheckImpl: () => Promise<PrecheckResult> = async () => ({ problems: [], memory: null })
  startImpl: (recipe: unknown, n: number) => Promise<JobView> = async (_r, n) => this.running(`${this.kind}-${n}`)
  private seq = 0

  constructor(
    readonly kind: QueueKind,
    needsTarget = false
  ) {
    this.needsTarget = needsTarget
  }

  running = (id: string): JobView => {
    const j: JobView = { id, status: 'running', error: null }
    this.jobs.set(id, j)
    return j
  }
  // A merge uses local files only on the own server, as the real adapter does; a sweep never does.
  usesLocalFiles = (t?: { mode: string } | null): boolean => (this.kind === 'merge' ? t?.mode === 'own' : !this.needsTarget)
  validate = (r: unknown): unknown => r
  title = (r: unknown): string => `${this.kind}: ${(r as { name: string }).name}`
  stamp = async (): Promise<string | null> => this.stampValue
  precheck = (): Promise<PrecheckResult> => this.precheckImpl()
  start = (recipe: unknown): Promise<JobView> => {
    this.started.push(recipe)
    return this.startImpl(recipe, ++this.seq)
  }
  find: (id: string) => JobView | null | Promise<JobView | null> = (id) => this.jobs.get(id) ?? null
  cancel = async (id: string): Promise<void> => {
    this.cancelled.push(id)
  }
  onJob = (l: (j: JobView) => void): (() => void) => {
    this.listeners.add(l)
    return () => this.listeners.delete(l)
  }
  /** A service's job event; the job's stored state changes first, as in the real services. */
  emit(id: string, status: string, error: string | null = null, failedCells?: number): void {
    const j: JobView = { id, status, error, failedCells }
    this.jobs.set(id, j)
    for (const l of [...this.listeners]) l(j)
  }
}

class FakeStore implements QueueStoreLike {
  loaded: QueueLoad = { file: null, notice: null, locked: null }
  saves: Array<{ stopOnFailure: boolean; entries: Array<{ id: string; status: string }> }> = []
  failSave = false
  saveGate: Gate | null = null
  private chain: Promise<void> = Promise.resolve()
  async load(): Promise<QueueLoad> {
    return this.loaded
  }
  save(body: { stopOnFailure: boolean; entries: unknown[] }): Promise<void> {
    const snapshot = JSON.parse(JSON.stringify(body))
    const run = this.chain.then(async () => {
      if (this.saveGate) await this.saveGate.promise
      if (this.failSave) throw new Error('disk full')
      this.saves.push(snapshot)
    })
    this.chain = run.then(
      () => undefined,
      () => undefined
    )
    return run
  }
  whenIdle(): Promise<void> {
    return this.chain
  }
  last(): { stopOnFailure: boolean; entries: Array<{ id: string; status: string; error?: string }> } {
    return this.saves[this.saves.length - 1] as never
  }
}

interface Rig {
  q: QueueService
  adapters: Record<QueueKind, FakeAdapter>
  store: FakeStore
  host: QueueHost & { busy: string | null; target: () => Promise<TargetNow>; targetNow: TargetNow; wslNow: { comfyDir: string; modelsDir: string }; frees: number }
  states: QueueState[]
}

function rig(opts: { memoryWaitMs?: number } = {}): Rig {
  const adapters = {} as Record<QueueKind, FakeAdapter>
  for (const k of QUEUE_KINDS) adapters[k] = new FakeAdapter(k, k === 'merge' || k === 'grid')
  const store = new FakeStore()
  const states: QueueState[] = []
  const host = {
    busy: null as string | null,
    targetNow: { ok: true, target: { mode: 'own' } } as TargetNow,
    wslNow: { comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' },
    frees: 0,
    busyWhat() {
      return this.busy
    },
    async target() {
      return this.targetNow
    },
    place() {
      return this.targetNow.ok ? this.targetNow.target : null
    },
    wsl() {
      return { ...this.wslNow }
    },
    async freeOwnServer() {
      this.frees++
    }
  }
  const q = new QueueService({ store, adapters, host, onState: (s) => states.push(s), pollMs: 1000, memoryWaitMs: opts.memoryWaitMs ?? 60_000 })
  return { q, adapters, store, host, states }
}

const flush = async (): Promise<void> => {
  await vi.advanceTimersByTimeAsync(0)
}
const advance = async (ms: number): Promise<void> => {
  await vi.advanceTimersByTimeAsync(ms)
}
const req = (kind: QueueKind, name: string): QueueAddRequest => ({ kind, recipe: { name } }) as unknown as QueueAddRequest
const names = (q: QueueService): string[] => q.get().entries.map((e) => `${(e.recipe as { name: string }).name}:${e.status}`)

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  vi.useRealTimers()
})

describe('the loop', () => {
  it('does not start by itself, runs in order, one at a time, and stops when nothing waits', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('quantize', 'b'))
    await r.q.add(req('extract', 'c'))
    await advance(5000)
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(r.q.get().running).toBe(false)

    r.q.start()
    await flush()
    expect(names(r.q)).toEqual(['a:running', 'b:waiting', 'c:waiting'])
    expect(r.adapters.quantize.started).toHaveLength(0)

    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    expect(names(r.q)).toEqual(['a:done', 'b:running', 'c:waiting'])
    r.adapters.quantize.emit('quantize-1', 'done')
    await flush()
    expect(names(r.q)).toEqual(['a:done', 'b:done', 'c:running'])
    r.adapters.extract.emit('extract-2', 'done')
    await flush()
    expect(names(r.q)).toEqual(['a:done', 'b:done', 'c:done'])
    expect(r.q.get().running).toBe(false)
  })

  it('takes jobs added while it runs, in order', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    await r.q.add(req('extract', 'b'))
    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    expect(names(r.q)).toEqual(['a:done', 'b:running'])
  })

  it('waits while a job the user started directly runs, and shows what it waits for', async () => {
    const r = rig()
    r.host.busy = 'a merge'
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(r.q.get().waiting).toBe('Waiting for a merge to finish.')
    expect(r.q.get().entries[0].status).toBe('checking')
    await advance(3000)
    expect(r.adapters.extract.started).toHaveLength(0)
    r.host.busy = null
    await advance(1000)
    expect(r.adapters.extract.started).toHaveLength(1)
    expect(r.q.get().waiting).toBeNull()
  })

  it('looks again right before the start: a direct job that began during the checks is waited for', async () => {
    const r = rig()
    const gate = new Gate()
    r.adapters.extract.precheckImpl = async () => {
      await gate.promise
      return { problems: [], memory: null }
    }
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    r.host.busy = 'a comparison'
    gate.open()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(0)
    r.host.busy = null
    await advance(1000)
    expect(r.adapters.extract.started).toHaveLength(1)
  })

  it('a busy refusal is never the job failing: it waits and tries again', async () => {
    const r = rig()
    let first = true
    r.adapters.extract.startImpl = async () => {
      if (first) {
        first = false
        throw new BusyError('An extract is already running.')
      }
      return r.adapters.extract.running('e1')
    }
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(1)
    expect(r.q.get().entries[0].status).toBe('checking')
    await advance(1000)
    expect(r.adapters.extract.started).toHaveLength(2)
    expect(r.q.get().entries[0].status).toBe('running')
  })

  it('the same kind twice in a row: the next job waits until the service is free, not until the final event', async () => {
    // A service clears its busy flag after the final event (extract, LoRA merge, quant).
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    r.host.busy = 'an extract'
    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    expect(r.q.get().entries[0].status).toBe('done')
    expect(r.adapters.extract.started).toHaveLength(1)
    expect(r.q.get().waiting).toBe('Waiting for an extract to finish.')
    r.host.busy = null
    await advance(1000)
    expect(r.adapters.extract.started).toHaveLength(2)
  })

  it('an event that comes before start() has answered ends the job', async () => {
    const r = rig()
    r.adapters.extract.startImpl = async () => {
      r.adapters.extract.emit('early', 'done')
      return { id: 'early', status: 'running', error: null }
    }
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    expect(names(r.q)[0]).toBe('a:done')
    expect(r.adapters.extract.started).toHaveLength(2)
  })

  it('find(jobId) ends a job whose event was never seen', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    r.adapters.extract.jobs.set('extract-1', { id: 'extract-1', status: 'done', error: null })
    await advance(1000)
    expect(r.q.get().entries[0].status).toBe('done')
  })

  it('a failed job stops the queue by default, with the reason; the next job stays waiting', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    r.adapters.extract.emit('extract-1', 'error', 'The ComfyUI server went away.')
    await flush()
    const s = r.q.get()
    expect(s.entries[0]).toMatchObject({ status: 'error', error: 'The ComfyUI server went away.' })
    expect(s.entries[1].status).toBe('waiting')
    expect(s.running).toBe(false)
    expect(s.pauseReason).toContain('failed')
  })

  it('with stop on failure off, the next job runs', async () => {
    const r = rig()
    r.q.setStopOnFailure(false)
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    r.adapters.extract.emit('extract-1', 'error', 'x')
    await flush()
    expect(names(r.q)).toEqual(['a:error', 'b:running'])
  })

  it('a start that throws something else is a failed check of that job', async () => {
    const r = rig()
    r.adapters.extract.startImpl = async () => {
      throw new Error('The rank must be 1 to 512.')
    }
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    expect(r.q.get().entries[0]).toMatchObject({ status: 'error', error: 'The rank must be 1 to 512.' })
  })

  it('cancel from the Queue page uses the service cancel, and the queue goes on', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    await r.q.cancelCurrent()
    expect(r.adapters.extract.cancelled).toEqual(['extract-1'])
    r.adapters.extract.emit('extract-1', 'cancelled')
    await flush()
    expect(names(r.q)).toEqual(['a:cancelled', 'b:running'])
  })

  it('cancel from the job\'s own page (an event the queue did not cause) is the same', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    r.adapters.extract.emit('extract-1', 'cancelled')
    await flush()
    expect(names(r.q)).toEqual(['a:cancelled', 'b:running'])
  })

  it('cancel while the job is still being checked cancels the entry', async () => {
    const r = rig()
    r.host.busy = 'a merge'
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    await r.q.cancelCurrent()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(names(r.q)[0]).toBe('a:cancelled')
  })

  it('pause after this job: the job ends normally, then the queue stops', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    r.q.pause()
    expect(r.q.get().pausing).toBe(true)
    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    expect(names(r.q)).toEqual(['a:done', 'b:waiting'])
    expect(r.q.get()).toMatchObject({ running: false, pausing: false })
    r.q.start()
    await flush()
    expect(names(r.q)).toEqual(['a:done', 'b:running'])
  })

  it('isRunning: true while it runs or waits for another job, false once paused or out of jobs', async () => {
    const r = rig()
    r.host.busy = 'a merge'
    await r.q.add(req('extract', 'a'))
    expect(r.q.isRunning()).toBe(false)
    r.q.start()
    await flush()
    expect(r.q.isRunning()).toBe(true)
    r.q.pause()
    await flush()
    expect(r.q.isRunning()).toBe(false)
    r.host.busy = null
    r.q.start()
    await flush()
    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    expect(r.q.isRunning()).toBe(false)
  })

  it('a pause before the job has started stops it from starting', async () => {
    const r = rig()
    r.host.busy = 'a merge'
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    r.q.pause()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(names(r.q)).toEqual(['a:waiting'])
    expect(r.q.get().running).toBe(false)
  })

  it('a sweep that is done with failed cells is done, with the count', async () => {
    const r = rig()
    await r.q.add(req('grid', 'g'))
    r.q.start()
    await flush()
    r.adapters.grid.emit('grid-1', 'done', null, 2)
    await flush()
    expect(r.q.get().entries[0]).toMatchObject({ status: 'done', note: '2 cells failed.' })
  })
})

describe('where a job goes', () => {
  it('a server job whose connection is another server stays waiting and pauses the queue', async () => {
    const r = rig()
    await r.q.add(req('merge', 'm'))
    r.host.targetNow = { ok: true, target: { mode: 'url', url: 'http://10.0.0.2:8188' } }
    r.q.start()
    await flush()
    expect(r.adapters.merge.started).toHaveLength(0)
    expect(r.q.get().entries[0].status).toBe('waiting')
    expect(r.q.get()).toMatchObject({ running: false })
    expect(r.q.get().pauseReason).toContain('not the one this job was added for')
  })

  it('a server that is gone pauses with its reason and does not fail every job', async () => {
    const r = rig()
    await r.q.add(req('merge', 'm1'))
    await r.q.add(req('merge', 'm2'))
    r.host.targetNow = { ok: false, reason: 'The own server is not running. Start it on the Server page.' }
    r.q.start()
    await flush()
    expect(names(r.q)).toEqual(['m1:waiting', 'm2:waiting'])
    expect(r.q.get().pauseReason).toBe('The own server is not running. Start it on the Server page.')
  })

  it('a start that the service refuses for its target (TargetError) keeps the job waiting', async () => {
    const r = rig()
    r.adapters.merge.startImpl = async () => {
      throw new TargetError('This server was not started by the app. Accept its shared queue first.')
    }
    await r.q.add(req('merge', 'm'))
    r.q.start()
    await flush()
    expect(r.q.get().entries[0].status).toBe('waiting')
    expect(r.q.get().pauseReason).toContain('Accept its shared queue')
  })

  it('a changed ComfyUI folder keeps a job that uses local files waiting', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    r.host.wslNow = { ...r.host.wslNow, comfyDir: 'D:\\other\\ComfyUI' }
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(r.q.get().entries[0].status).toBe('waiting')
    expect(r.q.get().pauseReason).toContain('The ComfyUI folder or models folder is not the one this job was added with')
  })

  it('a changed workflow file or mix fails the job with the adapter\'s sentence, and nothing starts', async () => {
    const r = rig()
    r.adapters.grid.stampValue = 'hash-1'
    await r.q.add(req('grid', 'g'))
    r.adapters.grid.stampValue = 'hash-2'
    r.q.start()
    await flush()
    expect(r.adapters.grid.started).toHaveLength(0)
    expect(r.q.get().entries[0]).toMatchObject({ status: 'error', error: 'The workflow file changed since this job was added. Add it again.' })
  })
})

describe('checks and memory', () => {
  it('frees memory before the check of each job, once per job when nothing was waited for', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    expect(r.host.frees).toBe(1)
    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    expect(r.host.frees).toBe(2)
  })

  it('a problem from the precheck fails the job with the sentences', async () => {
    const r = rig()
    r.adapters.extract.precheckImpl = async () => ({ problems: ['Model A was not found.', 'The output exists.'], memory: null })
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    expect(r.q.get().entries[0]).toMatchObject({ status: 'error', error: 'Model A was not found. The output exists.' })
    expect(r.adapters.extract.started).toHaveLength(0)
  })

  it('tight memory where the page only warns: waits up to the limit, starts anyway and keeps the warning', async () => {
    const r = rig({ memoryWaitMs: 5000 })
    r.adapters.merge.precheckImpl = async () => ({ problems: [], memory: { hard: false, message: 'The merge may need about 40.0 GiB of memory and only 20.0 GiB is free.' } })
    await r.q.add(req('merge', 'm'))
    r.q.start()
    await flush()
    expect(r.q.get().waiting).toBe('Waiting for memory to free up.')
    await advance(4000)
    expect(r.adapters.merge.started).toHaveLength(0)
    await advance(2000)
    expect(r.adapters.merge.started).toHaveLength(1)
    expect(r.q.get().entries[0].note).toContain('40.0 GiB')
  })

  it('memory that frees up during the wait starts the job without a warning', async () => {
    const r = rig()
    let tight = true
    r.adapters.merge.precheckImpl = async () => ({ problems: [], memory: tight ? { hard: false, message: 'tight' } : null })
    await r.q.add(req('merge', 'm'))
    r.q.start()
    await flush()
    tight = false
    await advance(1000)
    expect(r.adapters.merge.started).toHaveLength(1)
    expect(r.q.get().entries[0].note).toBeNull()
  })

  it('tight memory that is a problem on the page fails after the wait, with the numbers', async () => {
    const r = rig({ memoryWaitMs: 3000 })
    const text = 'This needs about 30.0 GiB of memory and only 10.0 GiB is free. Close other programs or use a lower rank.'
    r.adapters.extract.precheckImpl = async () => ({ problems: [], memory: { hard: true, message: text } })
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    await advance(4000)
    expect(r.q.get().entries[0]).toMatchObject({ status: 'error', error: text })
    expect(r.adapters.extract.started).toHaveLength(0)
  })
})

describe('editing the list against the loop', () => {
  it('a job that is being checked or running cannot be moved or removed; waiting ones can', async () => {
    const r = rig()
    r.host.busy = 'a merge'
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    await r.q.add(req('extract', 'c'))
    r.q.start()
    await flush()
    const [a, b, c] = r.q.get().entries
    expect(a.status).toBe('checking')
    expect(() => r.q.remove(a.id)).toThrow(/cannot be removed/)
    expect(() => r.q.move(a.id, 1)).toThrow(/Only a waiting job/)
    r.q.move(c.id, -1)
    expect(names(r.q)).toEqual(['a:checking', 'c:waiting', 'b:waiting'])
    r.q.move(c.id, -1) // already first among the waiting ones: nothing to swap with
    expect(names(r.q)).toEqual(['a:checking', 'c:waiting', 'b:waiting'])
    r.q.remove(b.id)
    expect(names(r.q)).toEqual(['a:checking', 'c:waiting'])
    r.host.busy = null
    await advance(1000)
    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    expect(names(r.q)).toEqual(['a:done', 'c:running'])
  })

  it('retry makes an ended entry wait again at the end, with a new stamp', async () => {
    const r = rig()
    r.adapters.grid.stampValue = 's1'
    await r.q.add(req('grid', 'g'))
    await r.q.add(req('grid', 'h'))
    r.q.start()
    await flush()
    r.adapters.grid.emit('grid-1', 'error', 'boom')
    await flush()
    r.adapters.grid.stampValue = 's2'
    const failed = r.q.get().entries[0]
    await r.q.retry(failed.id)
    const s = r.q.get()
    expect(s.entries.map((e) => (e.recipe as { name: string }).name)).toEqual(['h', 'g'])
    expect(s.entries[1]).toMatchObject({ status: 'waiting', stamp: 's2', error: null, jobId: null })
    await expect(r.q.retry(s.entries[0].id)).rejects.toThrow(/ended/)
  })

  it('clear finished removes only ended entries', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    r.q.pause()
    r.q.clearFinished()
    expect(names(r.q)).toEqual(['b:running'])
  })

  it('holds at most 100 entries', async () => {
    const r = rig()
    for (let i = 0; i < QUEUE_MAX_ENTRIES; i++) await r.q.add(req('extract', `e${i}`))
    await expect(r.q.add(req('extract', 'one more'))).rejects.toThrow(/full/)
  })

  it('refuses a kind it does not know', async () => {
    const r = rig()
    await expect(r.q.add({ kind: 'verify', recipe: {} } as never)).rejects.toThrow(/cannot be queued/)
  })
})

describe('the file', () => {
  it('after a restart, checking and running entries are interrupted, nothing runs and nothing starts', async () => {
    const r = rig()
    const base = { addedAt: 1, target: null, wsl: { ...r.host.wslNow }, stamp: null, jobId: null, error: null, note: null, startedAt: null, finishedAt: null }
    r.store.loaded = {
      file: {
        version: QUEUE_VERSION,
        stopOnFailure: false,
        entries: [
          { ...base, id: 'a', kind: 'extract', title: 'Extract: a', recipe: { name: 'a' }, status: 'running', jobId: 'j' },
          { ...base, id: 'b', kind: 'extract', title: 'Extract: b', recipe: { name: 'b' }, status: 'checking' },
          { ...base, id: 'c', kind: 'extract', title: 'Extract: c', recipe: { name: 'c' }, status: 'waiting' }
        ]
      },
      notice: null,
      locked: null
    }
    await r.q.load()
    await advance(5000)
    const s = r.q.get()
    expect(s.running).toBe(false)
    expect(s.stopOnFailure).toBe(false)
    expect(s.pauseReason).toBe(QUEUE_RESTART_REASON)
    expect(s.entries.map((e) => e.status)).toEqual(['interrupted', 'interrupted', 'waiting'])
    expect(s.entries[0].error).toBe(QUEUE_INTERRUPTED_TEXT)
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(r.store.last().entries.map((e) => e.status)).toEqual(['interrupted', 'interrupted', 'waiting'])
  })

  it('an unknown kind or a recipe of the wrong shape is kept as an error and never run; retry reads it again', async () => {
    const r = rig()
    r.adapters.extract.validate = (v) => {
      if (!(v && typeof v === 'object' && 'name' in v)) throw new Error('The recipe is not valid.')
      return v
    }
    const base = { addedAt: 1, target: null, wsl: null, stamp: null, jobId: null, error: null, note: null, startedAt: null, finishedAt: null, status: 'waiting' }
    r.store.loaded = {
      file: {
        version: QUEUE_VERSION,
        stopOnFailure: true,
        entries: [
          { ...base, id: 'a', kind: 'mystery', title: 'x', recipe: {} },
          { ...base, id: 'b', kind: 'extract', title: 'y', recipe: 42 },
          'not even an object'
        ]
      },
      notice: null,
      locked: null
    }
    await r.q.load()
    const s = r.q.get()
    expect(s.entries).toHaveLength(3)
    expect(s.entries.every((e) => e.status === 'error' && e.kind === 'invalid')).toBe(true)
    expect(s.entries[1].error).toContain('could not be read')
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(0)
    await expect(r.q.retry(s.entries[0].id)).rejects.toThrow(/not known/)
    await expect(r.q.retry(s.entries[1].id)).rejects.toThrow(/not valid/)
  })

  it('an entry that could not be read keeps its kind over later app starts, so Try again still works', async () => {
    const first = rig()
    first.adapters.extract.validate = () => {
      throw new Error('The recipe is not valid.')
    }
    const base = { addedAt: 1, target: null, wsl: null, stamp: null, jobId: null, error: null, note: null, startedAt: null, finishedAt: null, status: 'waiting' }
    first.store.loaded = {
      file: { version: QUEUE_VERSION, stopOnFailure: true, entries: [{ ...base, id: 'b', kind: 'extract', title: 'y', recipe: { name: 'b' } }] },
      notice: null,
      locked: null
    }
    await first.q.load()
    await flush()
    const saved = JSON.parse(JSON.stringify(first.store.last())) as { stopOnFailure: boolean; entries: unknown[] }
    expect(saved.entries[0]).toMatchObject({ kind: 'invalid', rawKind: 'extract' })

    // The next start, with an app that can read the recipe.
    const second = rig()
    second.store.loaded = { file: { version: QUEUE_VERSION, ...saved } as never, notice: null, locked: null }
    await second.q.load()
    const id = second.q.get().entries[0].id
    expect(second.q.get().entries[0].status).toBe('error')
    second.q.start()
    await flush()
    expect(second.adapters.extract.started).toHaveLength(0) // never run by itself
    const s = await second.q.retry(id)
    expect(s.entries[0]).toMatchObject({ kind: 'extract', status: 'waiting' })
  })

  it('a newer file refuses adding and changing, with the reason', async () => {
    const r = rig()
    r.store.loaded = { file: null, notice: null, locked: 'The queue file was saved by a newer version of the app.' }
    await r.q.load()
    await expect(r.q.add(req('extract', 'a'))).rejects.toThrow(/newer version/)
    expect(() => r.q.start()).toThrow(/newer version/)
    expect(r.q.get().locked).toContain('newer version')
  })

  it('a damaged file notice is shown', async () => {
    const r = rig()
    r.store.loaded = { file: null, notice: 'The queue file was damaged. It was kept as queue.damaged-1.json.', locked: null }
    await r.q.load()
    expect(r.q.get().notice).toContain('damaged')
    expect(r.q.get().entries).toEqual([])
  })

  it('when saving fails the queue goes on in memory, shows it, and does not start the next job until a save works', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    await flush() // the saves of the two adds are written
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(1)
    r.store.failSave = true
    r.q.setStopOnFailure(true)
    await flush()
    expect(r.q.get().entries[0].status).toBe('running') // the running job is not stopped by a failed save
    expect(r.q.get().saveError).toContain('disk full')
    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    expect(r.adapters.extract.started).toHaveLength(1)
    expect(r.q.get().running).toBe(false)
    expect(r.q.get().entries[0].status).toBe('done')
    expect(r.q.get().pauseReason).toContain('next job was not started')
    r.store.failSave = false
    r.q.start()
    await flush()
    expect(r.q.get().saveError).toBeNull()
    expect(r.adapters.extract.started).toHaveLength(2)
  })

  it('never saves running as true', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    expect(JSON.stringify(r.store.saves)).not.toContain('"running":true')
  })
})

describe('quit', () => {
  it('no job starts after dispose, also when a check was in flight; the entry waits again', async () => {
    const r = rig()
    const gate = new Gate()
    r.adapters.extract.precheckImpl = async () => {
      await gate.promise
      return { problems: [], memory: null }
    }
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    const done = r.q.dispose()
    gate.open()
    await flush()
    await done
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(r.store.last().entries.map((e) => e.status)).toEqual(['waiting', 'waiting'])
  })

  it('no job starts after dispose while it waits for a direct job', async () => {
    const r = rig()
    r.host.busy = 'a merge'
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    const done = r.q.dispose()
    r.host.busy = null
    await advance(5000)
    await done
    expect(r.adapters.extract.started).toHaveLength(0)
  })

  it('the job the quit stops is saved as interrupted; a late error event changes nothing and stops nothing', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    const done = r.q.dispose()
    // The own server dies after the queue is disposed: the job ends as error.
    r.adapters.extract.emit('extract-1', 'error', 'The server stopped.')
    await flush()
    await done
    const last = r.store.last()
    expect(last.entries.map((e) => e.status)).toEqual(['interrupted', 'waiting'])
    expect(last.entries[0].error).toBe(QUEUE_INTERRUPTED_TEXT)
    expect(r.adapters.extract.started).toHaveLength(1)
    expect(r.q.get().entries[0].status).toBe('interrupted')
  })

  it('dispose resolves only after the last write', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    r.store.saveGate = new Gate()
    let resolved = false
    const done = r.q.dispose().then(() => {
      resolved = true
    })
    await flush()
    expect(resolved).toBe(false)
    r.store.saveGate.open()
    await done
    expect(resolved).toBe(true)
    expect(r.store.last().entries[0].status).toBe('interrupted')
  })

  it('a start that was called when the quit came is saved as interrupted', async () => {
    const r = rig()
    const gate = new Gate()
    r.adapters.extract.startImpl = async () => {
      await gate.promise
      return r.adapters.extract.running('e1')
    }
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(1)
    const done = r.q.dispose()
    gate.open()
    await flush()
    await done
    expect(r.store.last().entries[0].status).toBe('interrupted')
  })
})

describe('review fixes', () => {
  it('a save that fails when a job ends stops the next start', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await r.q.add(req('extract', 'b'))
    r.q.start()
    await flush()
    r.store.failSave = true
    r.adapters.extract.emit('extract-1', 'done')
    await flush()
    expect(r.adapters.extract.started).toHaveLength(1)
    expect(r.q.get()).toMatchObject({ running: false })
    expect(r.q.get().saveError).toContain('disk full')
    expect(r.q.get().entries.map((e) => e.status)).toEqual(['done', 'waiting'])
  })

  it('a cancel pressed while start() has not answered reaches the job once it has an id', async () => {
    const r = rig()
    const gate = new Gate()
    r.adapters.extract.startImpl = async () => {
      await gate.promise
      return r.adapters.extract.running('e1')
    }
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    await r.q.cancelCurrent()
    expect(r.adapters.extract.cancelled).toEqual([])
    gate.open()
    await flush()
    expect(r.adapters.extract.cancelled).toEqual(['e1'])
    r.adapters.extract.emit('e1', 'cancelled')
    await flush()
    expect(r.q.get().entries[0].status).toBe('cancelled')
  })

  it('a look at the job that ends after the quit does not overwrite the interrupted entry', async () => {
    const r = rig()
    const gate = new Gate()
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    r.adapters.extract.find = async (id: string) => {
      await gate.promise
      return { id, status: 'done', error: null }
    }
    await advance(1000)
    const done = r.q.dispose()
    gate.open()
    await flush()
    await done
    expect(r.q.get().entries[0].status).toBe('interrupted')
    expect(r.store.last().entries[0].status).toBe('interrupted')
  })
})

describe('second review fixes', () => {
  it('a job whose claim cannot be saved is not started and stays waiting', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    await flush()
    r.store.failSave = true
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(names(r.q)).toEqual(['a:waiting'])
    expect(r.q.get().running).toBe(false)
    expect(r.q.get().pauseReason).toContain('next job was not started')
    r.store.failSave = false
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(1)
  })

  it('a server or folder setting changed during the checks holds the job instead of running it elsewhere', async () => {
    for (const kind of ['merge', 'extract'] as const) {
      const r = rig()
      const gate = new Gate()
      r.adapters[kind].precheckImpl = async () => {
        await gate.promise
        return { problems: [], memory: null }
      }
      await r.q.add(req(kind, 'a'))
      r.q.start()
      await flush()
      if (kind === 'merge') r.host.targetNow = { ok: true, target: { mode: 'url', url: 'http://other:8188' } }
      else r.host.wslNow = { ...r.host.wslNow, modelsDir: 'D:\\elsewhere' }
      gate.open()
      await flush()
      expect(r.adapters[kind].started).toHaveLength(0)
      expect(names(r.q)).toEqual(['a:waiting'])
      expect(r.q.get().running).toBe(false)
      expect(r.q.get().pauseReason).toBeTruthy()
    }
  })

  it('a waiting entry of the file without its server or folder settings is an error and never run', async () => {
    const r = rig()
    const base = { addedAt: 1, target: null, wsl: null, stamp: null, jobId: null, error: null, note: null, startedAt: null, finishedAt: null, status: 'waiting' }
    r.store.loaded = {
      file: {
        version: QUEUE_VERSION,
        stopOnFailure: true,
        entries: [
          { ...base, id: 'a', kind: 'extract', title: 'a', recipe: { name: 'a' } },
          { ...base, id: 'b', kind: 'merge', title: 'b', recipe: { name: 'b' } }
        ]
      },
      notice: null,
      locked: null
    }
    await r.q.load()
    expect(r.q.get().entries.map((e) => e.status)).toEqual(['error', 'error'])
    r.q.start()
    await advance(5000)
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(r.adapters.merge.started).toHaveLength(0)
    await r.q.retry('a')
    expect(r.q.get().entries.map((e) => e.status)).toEqual(['error', 'waiting'])
  })

  it('a cancel pressed while a start fails ends the entry as cancelled and does not reach its next try', async () => {
    const r = rig()
    const gate = new Gate()
    r.adapters.extract.startImpl = async (_x, n) => {
      if (n > 1) return r.adapters.extract.running('again')
      await gate.promise
      throw new Error('no')
    }
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    await r.q.cancelCurrent()
    gate.open()
    await flush()
    expect(names(r.q)).toEqual(['a:cancelled'])
    await r.q.retry(r.q.get().entries[0].id)
    r.q.start()
    await flush()
    expect(names(r.q)).toEqual(['a:running'])
    expect(r.adapters.extract.cancelled).toEqual([])
  })

  it('every change has a higher number', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    r.q.start()
    await flush()
    const revs = r.states.map((s) => s.rev)
    expect(revs.length).toBeGreaterThan(2)
    expect(revs.every((v, i) => i === 0 || v > revs[i - 1])).toBe(true)
  })
})

describe('queue file of version 1 (the WSL days)', () => {
  const v1base = { addedAt: 1, stamp: null, jobId: null, error: null, note: null, startedAt: null, finishedAt: null }
  const oldWsl = { distro: 'Ubuntu-24.04', comfyDir: '~/ComfyUI', modelsDir: '' }
  const entry = (id: string, kind: string, over: Record<string, unknown> = {}): Record<string, unknown> => ({
    ...v1base,
    id,
    kind,
    title: `${kind}: ${id}`,
    recipe: { name: id },
    target: null,
    wsl: oldWsl,
    status: 'waiting',
    ...over
  })

  it('a waiting job that uses local files gets the folders of this moment and a note; the others stay as they were', async () => {
    const r = rig()
    r.store.loaded = {
      file: {
        version: 1,
        stopOnFailure: true,
        entries: [
          entry('x', 'extract'),
          entry('l', 'loraMerge', { note: 'Memory was tight.' }),
          entry('m-own', 'merge', { target: { mode: 'own' } }),
          entry('m-url', 'merge', { target: { mode: 'url', url: 'http://h:8188' }, wsl: null }),
          entry('g', 'grid', { target: { mode: 'own' }, wsl: null })
        ]
      },
      notice: null,
      locked: null
    }
    await r.q.load()
    const e = r.q.get().entries
    expect(e.map((x) => x.status)).toEqual(['waiting', 'waiting', 'waiting', 'waiting', 'waiting'])
    const place = { comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' }
    expect(e[0].wsl).toEqual(place)
    expect(e[0].note).toBe(QUEUE_MOVED_NOTE)
    expect(QUEUE_MOVED_NOTE).toBe('Moved to Windows; it will run with the Windows ComfyUI folder.')
    expect(e[1].wsl).toEqual(place)
    expect(e[1].note).toBe(`Memory was tight. ${QUEUE_MOVED_NOTE}`)
    expect(e[2].wsl).toEqual(place)
    expect(e[2].note).toBe(QUEUE_MOVED_NOTE)
    expect(e[3].wsl).toBeNull()
    expect(e[3].note).toBeNull()
    expect(e[4].wsl).toBeNull()
    expect(e[4].note).toBeNull()
    // no trace of the distro or the Linux folder
    expect(JSON.stringify(e)).not.toContain('Ubuntu')
    expect(JSON.stringify(e)).not.toContain('~/ComfyUI')
    expect(r.q.get().pauseReason).toBe(QUEUE_RESTART_REASON)
    // saved at once, as the new version's entries
    expect(r.store.saves.length).toBeGreaterThan(0)
    expect(r.store.last().entries.map((x) => x.status)).toEqual(['waiting', 'waiting', 'waiting', 'waiting', 'waiting'])
    // and the migrated job runs
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(1)
  })

  // Old: both waiting jobs became errors ("Quantize is not available on Windows yet") and nothing was started. Now Quantize
  // runs on this PC: they are kept like the other kinds (the Windows folders and a note) and started. Only a job that
  // asked for a vast.ai rental fails, with that plain text.
  it('waiting Quantize and mix-build jobs are kept, moved to the Windows folders and run', async () => {
    const r = rig()
    r.store.loaded = {
      file: { version: 1, stopOnFailure: true, entries: [entry('q', 'quantize'), entry('mix', 'quantMix'), entry('qd', 'quantize', { status: 'done', jobId: 'j1' })] },
      notice: null,
      locked: null
    }
    await r.q.load()
    const e = r.q.get().entries
    expect(e.map((x) => x.status)).toEqual(['waiting', 'waiting', 'done'])
    expect(e[0].kind).toBe('quantize')
    expect(e[1].kind).toBe('quantMix')
    expect(e[0].error).toBeNull()
    expect(e[0].wsl).toEqual({ comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' })
    expect(e[0].note).toBe(QUEUE_MOVED_NOTE)
    r.q.start()
    await advance(5000)
    expect(r.adapters.quantize.started).toHaveLength(1)
  })

  it('a waiting Quantize job that asked for a vast.ai rental fails with the rentals text and is never started', async () => {
    const r = rig()
    r.adapters.quantize.validate = validateQuickQuantRecipe
    r.adapters.quantMix.validate = validateMixBuildRequest
    const quick = { source: 's.safetensors', format: 'nvfp4', outputName: 'o' }
    r.store.loaded = {
      file: {
        version: 1,
        stopOnFailure: false,
        entries: [
          entry('v', 'quantize', { recipe: { ...quick, target: 'vast' } }),
          entry('vm', 'quantMix', { recipe: { reportId: 'r', mixId: 'm', outputName: 'o', target: 'vast' } }),
          entry('local', 'quantize', { recipe: quick })
        ]
      },
      notice: null,
      locked: null
    }
    await r.q.load()
    const e = r.q.get().entries
    expect(e.map((x) => x.status)).toEqual(['error', 'error', 'waiting'])
    expect(e[0].error).toBe(QUANT_QUEUE_NO_RENTAL)
    expect(e[1].error).toBe(QUANT_QUEUE_NO_RENTAL)
    expect(QUANT_QUEUE_NO_RENTAL).toBe('Measurements on a rented machine are not run from the queue. Start them on the Quantize page.')
    expect(e[0].finishedAt).not.toBeNull()
    r.q.start()
    await advance(5000)
    expect(r.adapters.quantize.started).toEqual([quick])
    expect(r.adapters.quantMix.started).toHaveLength(0)
  })

  it('adding a Quantize job that asks for a vast.ai rental is refused with the rentals text', async () => {
    const r = rig()
    r.adapters.quantize.validate = validateQuickQuantRecipe
    await expect(r.q.add({ kind: 'quantize', recipe: { source: 's', format: 'nvfp4', outputName: 'o', target: 'vast' } } as never)).rejects.toThrow(QUANT_QUEUE_NO_RENTAL)
    expect(r.q.get().entries).toHaveLength(0)
  })

  it('a quantize job whose service says it is busy waits and starts later (never fails)', async () => {
    const r = rig()
    let first = true
    r.adapters.quantize.startImpl = async () => {
      if (first) {
        first = false
        throw new BusyError('A measurement is going.')
      }
      return r.adapters.quantize.running('q-1')
    }
    await r.q.add(req('quantize', 'a'))
    r.q.start()
    await flush()
    expect(r.q.get().entries[0].status).toBe('checking')
    expect(r.q.get().entries[0].error).toBeNull()
    await advance(1000)
    expect(r.adapters.quantize.started).toHaveLength(2)
    expect(r.q.get().entries[0].status).toBe('running')
  })

  it('jobs that ended or were interrupted keep no folders, and keep their state', async () => {
    const r = rig()
    r.store.loaded = {
      file: {
        version: 1,
        stopOnFailure: true,
        entries: [entry('a', 'extract', { status: 'done', jobId: 'j1' }), entry('b', 'extract', { status: 'running', jobId: 'j2' }), entry('c', 'extract', { status: 'error', error: 'It failed.' })]
      },
      notice: null,
      locked: null
    }
    await r.q.load()
    const e = r.q.get().entries
    expect(e.map((x) => x.status)).toEqual(['done', 'interrupted', 'error'])
    expect(e.map((x) => x.wsl)).toEqual([null, null, null])
    expect(e.map((x) => x.note)).toEqual([null, null, null])
    expect(e[2].error).toBe('It failed.')
    // Try again gives the ended job the current folders
    await r.q.retry('a')
    expect(r.q.get().entries.find((x) => x.id === 'a')?.wsl).toEqual({ comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' })
  })

  it('a file already of the new version is read as it is: no note, no new folders, nothing saved by the load', async () => {
    const r = rig()
    const mine = { comfyDir: 'D:\\old\\ComfyUI', modelsDir: 'D:\\models' }
    r.store.loaded = { file: { version: QUEUE_VERSION, stopOnFailure: true, entries: [entry('x', 'extract', { wsl: mine })] }, notice: null, locked: null }
    await r.q.load()
    const e = r.q.get().entries[0]
    expect(e.status).toBe('waiting')
    expect(e.wsl).toEqual(mine)
    expect(e.note).toBeNull()
    expect(r.store.saves).toHaveLength(0)
  })

  it('on disk: a version 1 file is read, saved again as version 2, and its waiting job is kept', async () => {
    const r = rig()
    const d = mkdtempSync(join(tmpdir(), 'rulz-queue-mig-'))
    try {
      const file = join(d, 'queue.json')
      writeFileSync(file, JSON.stringify({ version: 1, app: 'RulZ Model Merger', stopOnFailure: true, entries: [entry('x', 'extract')] }))
      const q = new QueueService({ store: new QueueStore(file), adapters: r.adapters, host: r.host, onState: () => undefined, pollMs: 1000 })
      await q.load()
      await vi.waitFor(() => expect(JSON.parse(readFileSync(file, 'utf8')).version).toBe(2))
      const saved = JSON.parse(readFileSync(file, 'utf8'))
      expect(saved.entries).toHaveLength(1)
      expect(saved.entries[0]).toMatchObject({ id: 'x', status: 'waiting', note: QUEUE_MOVED_NOTE, wsl: { comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' } })
      expect(JSON.stringify(saved)).not.toContain('Ubuntu')
      await q.dispose()
    } finally {
      rmSync(d, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 })
    }
  })
})

describe('the ComfyUI and models folders of a job', () => {
  it('the same Windows folder written another way (case, slashes, a trailing separator) is the same folder', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    r.host.wslNow = { comfyDir: 'c:/AI/comfyui/', modelsDir: '' }
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(1)
  })

  it('only the two folders are stored with a job, whatever else the host answers with', async () => {
    const r = rig()
    r.host.wslNow = { comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '', distro: 'Ubuntu' } as never
    await r.q.add(req('extract', 'a'))
    expect(r.q.get().entries[0].wsl).toEqual({ comfyDir: 'C:\\ai\\ComfyUI', modelsDir: '' })
  })

  it('another models folder keeps the job waiting and says which settings changed', async () => {
    const r = rig()
    await r.q.add(req('extract', 'a'))
    r.host.wslNow = { ...r.host.wslNow, modelsDir: 'D:\\models' }
    r.q.start()
    await flush()
    expect(r.adapters.extract.started).toHaveLength(0)
    expect(r.q.get().pauseReason).toBe('The ComfyUI folder or models folder is not the one this job was added with. Change it back or remove the job.')
  })
})
