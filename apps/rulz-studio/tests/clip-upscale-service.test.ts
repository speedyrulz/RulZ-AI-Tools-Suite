// Upscaled clips: the list and its order, against a scripted upscaler. Time passes only when the service waits.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { ALREADY_UPSCALED, CLIP_UPSCALE_MAX, IDLE_BEFORE_MS, type ClipUpscale, type ClipUpscaleSettings } from '../src/shared/clipUpscale'
import type { LibraryItem } from '../src/shared/types'
import { Aborted, Lost, NotRunning, Refused, Unreachable, type Only, type RenderView, type StatusView, type UpscalerClient } from '../src/main/clipUpscale/client'
import {
  CLIP_GONE,
  CLOSED,
  createClipUpscaleService,
  HOLD_REASON,
  NEEDS_SETUP,
  OTHER_FILE,
  STOPPED,
  WAITS_IDLE,
  WAITS_OTHER,
  type ClipUpscaleDeps,
  type ClipUpscaleService
} from '../src/main/clipUpscale/service'
import { makeTempDir, removeDir } from './helpers/fakeClient'
import { makeSettings } from './helpers/fakeRecipes'

const HOW = { size: 'fullhd', speed: 'fast' } as const
const MODELS = 'Nothing was started: models have to be downloaded first, about 43 GB. Start once more with download (--download on the command line) to allow that.'

/** The upscaler: what it holds, and everything it was asked. Renders go on until the test ends them, unless `quick`. */
class FakeUpscaler {
  runs = true
  quick = true
  path: string | null = null
  stops = 0
  turn = 0
  starting = false
  job: RenderView | null = null
  log: string[] = []
  onlys: (Only | undefined)[] = []
  started = 0
  /** Goes up with every start of the app, whoever starts it. */
  life = 1
  /** Runs in place of the command, or before it when it returns nothing. */
  on: Partial<Record<'open' | 'setup' | 'start' | 'status' | 'stop' | 'release' | 'quit' | 'ensure', () => unknown>> = {}
  private n = 0

  constructor(private readonly dir: string) {}

  begin(path: string | null, id = `job-${++this.n}`): RenderView {
    this.path = path
    return (this.job = { id, state: 'running', stage: 'Rendering', detail: 'part 1 of 2', percent: 10, left: 90, error: null, files: [] })
  }
  finish(): void {
    const file = join(this.dir, `${this.job!.id}.mp4`)
    writeFileSync(file, 'big')
    Object.assign(this.job!, { state: 'done', percent: 100, left: null, files: [file] })
  }
  view(): StatusView {
    return { app: `life-${this.life}`, stops: this.stops, starting: this.starting, path: this.path, busy: null, job: this.job && { ...this.job } }
  }
  client(): UpscalerClient {
    const step = async (name: keyof FakeUpscaler['on'], note?: string, signal?: AbortSignal): Promise<void> => {
      if (signal?.aborted) throw new Aborted()
      if (!this.runs && name !== 'ensure') throw new NotRunning()
      if (note) this.log.push(note)
      const left = new Promise<never>((_r, no) => signal?.addEventListener('abort', () => no(new Aborted())))
      left.catch(() => undefined)
      await Promise.race([Promise.resolve(this.on[name]?.()), left])
    }
    return {
      ensure: async (signal, onStart) => {
        await step('ensure', undefined, signal)
        if (!this.runs) {
          onStart()
          this.started++
          this.life++
          this.runs = true
        }
        return this.view()
      },
      status: async (signal) => {
        await step('status', undefined, signal)
        const v = this.view()
        if (this.quick && this.job?.state === 'running') this.finish()
        return v
      },
      open: async (path, only, signal) => {
        this.onlys.push(only)
        await step('open', `open ${path.split(/[\\/]/).pop()}`, signal)
        this.path = path
        return ++this.turn
      },
      setup: async (how, only, signal) => {
        this.onlys.push(only)
        await step('setup', `setup ${how.size} ${how.speed}`, signal)
      },
      start: async (only, signal) => {
        this.onlys.push(only)
        await step('start', 'start', signal)
        this.begin(this.path)
        return this.view()
      },
      stop: async () => {
        await step('stop', 'stop')
        this.stops++
        if (this.job?.state === 'running') this.job.state = 'stopped'
      },
      release: async () => {
        await step('release', 'release')
      },
      quit: async () => {
        await step('quit', 'quit')
        this.runs = false
      }
    }
  }
}

let root: string
let app: FakeUpscaler
let clock: number
let items: Map<string, LibraryItem>
let added: LibraryItem[][]
let lists: ClipUpscale[][]
let settings: ClipUpscaleSettings
let installed: boolean
let services: ClipUpscaleService[]
let sched: { log: string[]; held: boolean; idle: number; waiting: boolean; busyAt: number; onRefresh?: () => void; onRelease?: () => void }

function clip(id: string, over: Partial<LibraryItem> = {}): LibraryItem {
  const file = join(root, `${id}.mp4`)
  writeFileSync(file, 'clip')
  const item = { id, file, kind: 'video', settings: makeSettings({ recipeId: 'h3' }), sentPrompt: `A prompt of ${id}`, tags: [], ...over } as LibraryItem
  items.set(id, item)
  return item
}

function make(over: Partial<ClipUpscaleDeps> = {}): ClipUpscaleService {
  const s = createClipUpscaleService({
    appDataDir: root,
    find: () => (installed ? { ok: true, upscaler: { file: 'x', args: [], dataDir: root } } : { ok: false, reason: 'It is not installed.' }),
    connect: () => app.client(),
    scheduler: {
      holdLocal: (reason) => void (sched.log.push(`hold ${reason}`), (sched.held = true)),
      releaseLocal: () => void (sched.log.push('release'), (sched.held = false), sched.onRelease?.()),
      localIdleFor: () => sched.idle && Math.max(sched.idle, clock - sched.busyAt),
      localWaiting: () => sched.waiting,
      freeLocal: async () => void sched.log.push('free'),
      refresh: async () => {
        sched.onRefresh?.()
        return []
      }
    },
    library: {
      get: (id) => items.get(id) ?? null,
      hasItem: (id) => items.has(id),
      filePath: (id) => items.get(id)?.file ?? null,
      addUpscaled: async ({ source, file, how }) => {
        expect(existsSync(file)).toBe(true)
        return clip(`${source.id}-up`, { upscaled: how, sourceItemId: source.id })
      }
    },
    recipeTask: (id) => (id === 'h3' ? 'text-to-video' : 'text-to-image'),
    settings: { clipUpscale: () => settings, setClipUpscale: (s2) => (settings = s2) },
    onList: (l) => void lists.push(l),
    onAdded: (i) => void added.push(i),
    now: () => clock,
    sleep: (ms, signal) =>
      new Promise((ok, no) =>
        setImmediate(() => {
          if (signal?.aborted) return no(new Aborted())
          clock += ms
          ok()
        })
      ),
    ...over
  })
  services.push(s)
  return s
}

async function until(what: () => unknown, name = String(what)): Promise<void> {
  for (let i = 0; i < 20_000; i++) {
    if (await what()) return
    await new Promise((r) => setImmediate(r))
  }
  throw new Error(`It did not happen: ${name}`)
}
const turns = async (n = 50): Promise<void> => {
  for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r))
}
const one = async (s: ClipUpscaleService, itemId: string): Promise<ClipUpscale> => (await s.list()).find((u) => u.itemId === itemId)!
const ended = (s: ClipUpscaleService): Promise<void> => until(async () => (await s.list()).every((u) => !['waiting', 'running'].includes(u.state)) && !sched.held, 'every clip to end')
const onDisk = (): Record<string, unknown>[] => (JSON.parse(readFileSync(join(root, 'clip-upscales.json'), 'utf8')) as { items: Record<string, unknown>[] }).items

beforeEach(() => {
  root = makeTempDir()
  mkdirSync(join(root, 'results'))
  app = new FakeUpscaler(join(root, 'results'))
  clock = 1_000_000
  items = new Map()
  added = []
  lists = []
  settings = { ...HOW, auto: false }
  installed = true
  services = []
  sched = { log: [], held: false, idle: IDLE_BEFORE_MS, waiting: false, busyAt: clock }
  vi.spyOn(console, 'error').mockImplementation(() => undefined)
})
afterEach(async () => {
  await Promise.all(services.map((s) => s.stop()))
  vi.restoreAllMocks()
  removeDir(root)
})

describe('one clip', () => {
  it('holds the cards, renders, files the result and lets go', async () => {
    clip('a')
    const s = make()
    s.start()
    expect(await s.add(['a'], { size: '2k', speed: 'full' })).toEqual({ added: 1 })
    await ended(s)
    expect(await one(s, 'a')).toMatchObject({ state: 'done', resultId: 'a-up', title: 'A prompt of a', auto: false, how: { size: '2k', speed: 'full' } })
    expect(app.log).toEqual(['open a.mp4', 'setup 2k full', 'start', 'release'])
    expect(app.onlys).toEqual([{ stops: 0 }, { open: 1, stops: 0 }, { open: 1, stops: 0 }])
    expect(sched.log).toEqual([`hold ${HOLD_REASON}`, 'free', 'release'])
    expect(added.map((l) => l.map((i) => i.id))).toEqual([['a-up']])
    expect(JSON.stringify(await s.list())).not.toMatch(/begun|renderId/)
  })

  it('waits until ComfyUI has nothing to do, and looks once more under the hold', async () => {
    clip('a')
    sched.idle = 0
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).doing === WAITS_IDLE)
    await turns()
    expect(sched.log).toEqual([])
    let looks = 0
    sched.onRefresh = () => {
      // another program began a job since the last look
      if (++looks === 1) {
        sched.idle = 0
        setImmediate(() => (sched.idle = IDLE_BEFORE_MS))
      }
    }
    sched.idle = IDLE_BEFORE_MS
    await ended(s)
    expect(sched.log).toEqual([`hold ${HOLD_REASON}`, 'release', `hold ${HOLD_REASON}`, 'free', 'release'])
  })

  it('shows the stage and how far it is, at most twice a second', async () => {
    clip('a')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    expect(await one(s, 'a')).toMatchObject({ state: 'running', doing: 'Rendering: part 1 of 2', progress: 0.1, left: 90 })
    const before = lists.length
    await turns()
    expect(lists.length).toBe(before) // nothing changed
    expect(onDisk()[0]).toMatchObject({ state: 'running', begun: true, renderId: 'job-1' })
    expect(onDisk()[0]).not.toHaveProperty('progress')
    app.finish()
    await ended(s)
  })

  it('waits for a render of somebody else without the hold, and leaves it alone', async () => {
    clip('a')
    app.quick = false
    app.begin('/other.mp4', 'theirs')
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).doing === WAITS_OTHER)
    await turns()
    expect(sched.held).toBe(false)
    expect(app.log).toEqual([])
    app.finish()
    app.quick = true
    await ended(s)
    expect(app.log).toEqual(['open a.mp4', 'setup fullhd fast', 'start', 'release'])
  })

  it('takes a render of somebody else that began during its own start the same way', async () => {
    clip('a')
    app.on.start = () => {
      app.on = {}
      app.quick = false
      app.begin(app.path, 'theirs')
      throw new Refused('A render is running already. Wait until it is finished, or stop it.', 'app')
    }
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).doing === WAITS_OTHER)
    expect(await one(s, 'a')).toMatchObject({ state: 'waiting' })
    app.finish()
    app.quick = true
    await ended(s)
    expect((await one(s, 'a')).state).toBe('done')
    expect(app.log).not.toContain('stop')
  })
})

describe('what goes wrong', () => {
  const fails = async (set: () => void): Promise<{ a: ClipUpscale; b: ClipUpscale }> => {
    clip('a')
    clip('b')
    set()
    const s = make()
    s.start()
    await s.add(['a', 'b'], HOW)
    await ended(s)
    expect(sched.log.at(-1)).toBe('release')
    return { a: await one(s, 'a'), b: await one(s, 'b') }
  }
  /** Only the first clip meets it. */
  const once = (name: 'open' | 'start' | 'status', e: Error) => () => {
    app.on[name] = () => {
      app.on = {}
      throw e
    }
  }

  it('stopped in the upscaler: only this clip, in words about that', async () => {
    const r = await fails(once('start', new Refused('The render was stopped before it began.', 'stopped')))
    expect(r.a).toMatchObject({ state: 'failed', error: STOPPED })
    expect(r.b.state).toBe('done')
  })

  it('stopped during the render, or failed there', async () => {
    const r = await fails(() => {
      app.quick = false
      let n = 0
      app.on.status = () => {
        if (app.job?.state !== 'running') return
        if (++n === 1) app.job.state = 'stopped'
        else Object.assign(app.job, { state: 'error', error: 'The card has too little memory.' })
      }
    })
    expect(r.a.error).toBe(STOPPED)
    expect(r.b.error).toBe('RulZ Video Upscaler says: The card has too little memory.')
  })

  it('missing models or a license: every clip fails, and says what to do in the upscaler', async () => {
    const r = await fails(once('start', new Refused(MODELS, 'mode')))
    expect([r.a.error, r.b.error]).toEqual([NEEDS_SETUP, NEEDS_SETUP])
    expect(NEEDS_SETUP).not.toContain('--')
    expect(app.log.filter((x) => x.startsWith('open'))).toEqual(['open a.mp4'])
  })

  it('no render is possible in the app: every clip fails', async () => {
    const r = await fails(once('start', new Refused('The engine is not set up yet.', 'app')))
    expect([r.a.error, r.b.error]).toEqual(Array(2).fill('RulZ Video Upscaler says: The engine is not set up yet.'))
  })

  it('somebody opened another file: only this clip', async () => {
    const r = await fails(() => {
      app.on.start = () => {
        app.on = {}
        app.path = '/other.mp4'
        throw new Refused('The file was closed in the app meanwhile, or another one was opened, so nothing more was done with it.', 'app')
      }
    })
    expect(r.a.error).toBe(OTHER_FILE)
    expect(r.b.state).toBe('done')
  })

  it('an app that cannot open any clip says why, and the others are not tried', async () => {
    const r = await fails(() => void (app.on.open = () => { throw new Refused('The engine is not set up yet. Open the Engine page and install it, then try again.', 'app') }))
    expect([r.a.error, r.b.error]).toEqual(Array(2).fill('RulZ Video Upscaler says: The engine is not set up yet. Open the Engine page and install it, then try again.'))
    expect(app.log).toEqual(['open a.mp4'])
  })

  it('another file that came while the clip was opened fails only this clip', async () => {
    const r = await fails(once('open', new Refused('Another file was opened meanwhile, or this one was closed.', 'app')))
    expect(r.a.error).toBe(OTHER_FILE)
    expect(r.b.state).toBe('done')
  })

  it('one status without an answer does not end a render or give the cards back', async () => {
    clip('a')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    let missed = 0
    app.on.status = () => {
      if (++missed > 3) app.on = {}
      else throw new Unreachable('It does not answer.')
    }
    await until(() => missed > 3)
    await turns()
    expect(sched.held).toBe(true)
    expect((await one(s, 'a')).state).toBe('running')
    app.finish()
    await ended(s)
    expect((await one(s, 'a')).state).toBe('done')
  })

  it('a stop is sent also when the first look after the cancel gets no answer', async () => {
    clip('a')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    app.on.status = () => {
      app.on = {}
      throw new Unreachable('It does not answer.')
    }
    await s.cancel((await one(s, 'a')).id)
    await ended(s)
    expect(app.job?.state).toBe('stopped')
  })

  it('a refusal about the clip itself is said as the app said it', async () => {
    expect((await fails(once('open', new Refused('This file cannot be read.')))).a.error).toBe('RulZ Video Upscaler says: This file cannot be read.')
  })

  it('the app was closed during the render', async () => {
    const r = await fails(() => {
      app.on.status = () => {
        if (!app.job) return
        app.on = {}
        app.runs = false
        throw new Lost()
      }
    })
    expect(r.a.error).toBe(CLOSED)
    expect(r.b.state).toBe('done')
    expect(app.started).toBe(1)
  })

  it('an app that hangs while it opens a clip is noticed', async () => {
    const r = await fails(() => {
      app.on.open = () => {
        app.on = {
          status: () => {
            app.on = {}
            throw new Unreachable('It does not answer.')
          }
        }
        return new Promise(() => undefined)
      }
    })
    expect(r.a.error).toBe('It does not answer.')
    expect(r.b.state).toBe('done')
  })

  it('a start that does not work fails them all', async () => {
    const r = await fails(() => void (app.on.ensure = () => { throw new Unreachable('It did not answer within a minute.') }))
    expect([r.a.error, r.b.error]).toEqual(Array(2).fill('It did not answer within a minute.'))
  })

  it('a copy that fails keeps the file there', async () => {
    clip('a')
    const s = make({ library: { get: (id) => items.get(id) ?? null, hasItem: () => true, filePath: (id) => items.get(id)?.file ?? null, addUpscaled: async () => { throw new Error('The disk is full.') } } })
    s.start()
    await s.add(['a'], HOW)
    await ended(s)
    expect((await one(s, 'a')).error).toContain('could not be copied to the library: The disk is full. It is still in the results')
  })
})

describe('the row', () => {
  it('goes on under one hold, in the order they were added', async () => {
    for (const id of ['a', 'b', 'c']) clip(id)
    const s = make()
    s.start()
    await s.add(['b', 'a', 'b'], HOW)
    await s.add(['a', 'c'], HOW)
    expect((await s.list()).map((u) => u.itemId)).toEqual(['c', 'a', 'b'])
    await ended(s)
    expect(app.log.filter((x) => x.startsWith('open'))).toEqual(['open b.mp4', 'open a.mp4', 'open c.mp4'])
    expect(sched.log).toEqual([`hold ${HOLD_REASON}`, 'free', 'release'])
  })

  it('lets jobs that wait because of it go before the next clip', async () => {
    clip('a')
    clip('b')
    sched.waiting = true
    const s = make()
    s.start()
    await s.add(['a', 'b'], HOW)
    await ended(s)
    expect(sched.log).toEqual([`hold ${HOLD_REASON}`, 'free', 'release', `hold ${HOLD_REASON}`, 'free', 'release'])
  })

  it('waits for the work of another program before every clip, without the hold', async () => {
    clip('a')
    clip('b')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a', 'b'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    sched.idle = 0
    app.finish()
    await until(async () => (await one(s, 'b')).doing === WAITS_IDLE)
    await turns()
    expect(app.log).not.toContain('open b.mp4')
    expect(sched.held).toBe(false)
    sched.idle = IDLE_BEFORE_MS
    app.quick = true
    await ended(s)
    expect((await one(s, 'b')).state).toBe('done')
    // what that program had loaded is unloaded too
    expect(sched.log.filter((x) => x === 'free')).toHaveLength(2)
  })

  it('has ComfyUI unload again when work came and went during a clip', async () => {
    clip('a')
    clip('b')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a', 'b'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    clock += 600_000
    sched.busyAt = clock - 60_000
    app.finish()
    app.quick = true
    await ended(s)
    expect(sched.log).toEqual([`hold ${HOLD_REASON}`, 'free', 'free', 'release'])
  })

  it('closes the app it started before the jobs that wait get the cards', async () => {
    clip('a')
    clip('b')
    app.runs = false
    sched.waiting = true
    const running: boolean[] = []
    sched.onRelease = () => void running.push(app.runs)
    const s = make()
    s.start()
    await s.add(['a', 'b'], HOW)
    await ended(s)
    expect(running).toEqual([false, false])
    expect(app.started).toBe(2)
  })

  it('does not close an app that the person started again meanwhile', async () => {
    clip('a')
    clip('b')
    app.runs = false
    const s = make({
      onAdded: () => {
        // closed and opened again by the person, between two clips
        app.life++
        app.path = null
        app.job = null
      }
    })
    s.start()
    await s.add(['a', 'b'], HOW)
    await ended(s)
    expect(app.started).toBe(1)
    expect(app.log).not.toContain('quit')
  })

  it('does not close an app that the person used in between', async () => {
    clip('a')
    clip('b')
    app.runs = false
    let first = true
    const s = make({
      onAdded: () => {
        if (first) app.path = '/other.mp4'
        first = false
      }
    })
    s.start()
    await s.add(['a'], HOW)
    await ended(s)
    await s.add(['b'], HOW)
    await ended(s)
    expect((await one(s, 'b')).state).toBe('done')
    expect(app.log).not.toContain('quit')
  })

  it('fails clips that were moved to the Recycle Bin while they wait', async () => {
    clip('a')
    clip('b')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a', 'b'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    items.delete('b')
    await until(async () => (await one(s, 'b')).state === 'failed')
    expect(await one(s, 'b')).toMatchObject({ error: CLIP_GONE })
    // the one that renders is not wanted any more either
    items.delete('a')
    await ended(s)
    expect(app.log.slice(-2)).toEqual(['stop', 'release'])
    expect(await one(s, 'a')).toMatchObject({ state: 'failed', error: CLIP_GONE })
  })

  it('closes the app at the end only when it was started from here and nobody uses it', async () => {
    clip('a')
    clip('b')
    app.runs = false
    const s = make()
    s.start()
    await s.add(['a', 'b'], HOW)
    await ended(s)
    expect(app.started).toBe(1)
    expect(app.log.filter((x) => x === 'quit')).toHaveLength(1)
    expect(app.log.at(-1)).toBe('quit')
    // now somebody started it
    app.runs = true
    clip('c')
    await s.add(['c'], HOW)
    await ended(s)
    expect(app.log.filter((x) => x === 'quit')).toHaveLength(1)
  })

  it('has an app that the person opened let go of its models before the queue gets the cards, also an old one that cannot', async () => {
    clip('a')
    clip('b')
    const s = make()
    s.start()
    let held: boolean | undefined
    app.on.release = () => void (held = sched.held)
    await s.add(['a'], HOW)
    await ended(s)
    await until(() => !sched.held)
    expect(held).toBe(true)
    expect(app.log).not.toContain('quit')
    app.on.release = () => {
      throw new Refused('This is not a command.')
    }
    await s.add(['b'], HOW)
    await ended(s)
    await until(() => !sched.held)
    expect((await one(s, 'b')).state).toBe('done')
  })

  it('leaves it open when another file is open there, and does not mind a quit that fails', async () => {
    clip('a')
    clip('b')
    app.runs = false
    const s = make({ onAdded: () => void (app.path = '/other.mp4') })
    s.start()
    await s.add(['a'], HOW)
    await ended(s)
    expect(app.log).not.toContain('quit')
    app.runs = false
    app.on.quit = () => { throw new Refused('A render is running.') }
    const s2 = make({ appDataDir: join(root, 'two') })
    s2.start()
    await s2.add(['b'], HOW)
    await ended(s2)
    expect((await one(s2, 'b')).state).toBe('done')
  })
})

describe('cancel and retry', () => {
  it('a waiting one is only taken out', async () => {
    clip('a')
    sched.idle = 0
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await s.cancel((await one(s, 'a')).id)
    await turns()
    expect(await one(s, 'a')).toMatchObject({ state: 'cancelled' })
    expect(app.log).toEqual([])
    sched.idle = IDLE_BEFORE_MS
    await s.retry((await one(s, 'a')).id)
    await ended(s)
    expect((await one(s, 'a')).state).toBe('done')
  })

  it('stops its render and waits for the end of it before anything else', async () => {
    clip('a')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    app.on.stop = () => {
      app.job!.state = 'stopping'
    }
    await s.cancel((await one(s, 'a')).id)
    expect((await one(s, 'a')).state).toBe('cancelled')
    await until(() => app.log.includes('stop'))
    await turns(20)
    expect(sched.held).toBe(true)
    app.job!.state = 'stopped'
    await ended(s)
    expect(app.log.filter((x) => x === 'stop')).toHaveLength(1)
  })

  it('never stops somebody else', async () => {
    clip('a')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    // ours ended, and another one began since the last look
    app.on.status = () => {
      app.on = {}
      app.begin('/other.mp4', 'theirs')
    }
    await s.cancel((await one(s, 'a')).id)
    await ended(s)
    expect(app.log).not.toContain('stop')
  })

  it('stops a start that is under way, also when the render begins just then', async () => {
    clip('a')
    app.quick = false
    let go: () => void = () => undefined
    app.on.start = () => {
      app.starting = true
      return new Promise<void>((r) => (go = r)).then(() => void (app.starting = false))
    }
    app.on.stop = () => {
      if (!app.job) {
        setImmediate(go) // it begins all the same
        throw new Refused('No render is running.')
      }
    }
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(() => app.starting)
    await s.cancel((await one(s, 'a')).id)
    await ended(s)
    expect(app.job?.state).toBe('stopped')
    expect((await one(s, 'a')).state).toBe('cancelled')
  })

  it('sends no stop while the clip is only being opened', async () => {
    clip('a')
    app.on.open = () => new Promise(() => undefined)
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(() => app.log.length > 0)
    await s.cancel((await one(s, 'a')).id)
    await ended(s)
    expect(app.log).toEqual(['open a.mp4'])
  })

  it('a clip that is tried again at once runs after the first render has ended', async () => {
    clip('a')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    const { id } = await one(s, 'a')
    await s.cancel(id)
    await s.retry(id)
    await until(() => app.log.filter((x) => x === 'start').length === 2)
    app.quick = true
    await ended(s)
    expect(app.log.slice(0, 5)).toEqual(['open a.mp4', 'setup fullhd fast', 'start', 'stop', 'open a.mp4'])
    expect((await one(s, 'a')).state).toBe('done')
  })

  it('finds the render again after the app only did not answer', async () => {
    clip('a')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    app.on.status = () => { throw new Unreachable('It does not answer.') }
    await ended(s)
    app.on = {}
    await s.retry((await one(s, 'a')).id)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    app.finish()
    await ended(s)
    expect(app.log.filter((x) => x === 'start')).toHaveLength(1)
    expect((await one(s, 'a')).state).toBe('done')
  })

  it('clears the ended ones and refuses what makes no sense', async () => {
    clip('a')
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await ended(s)
    const { id } = await one(s, 'a')
    await expect(s.retry(id)).rejects.toThrow('failed or was cancelled')
    await expect(s.cancel('nobody')).rejects.toThrow('not in the list')
    await s.clearFinished()
    expect(await s.list()).toEqual([])
    expect(onDisk()).toEqual([])
  })
})

describe('closing RulZ Render', () => {
  /** A service whose render is under way when it is stopped. */
  async function closedDuringRender(): Promise<void> {
    clip('a')
    app.quick = false
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await until(async () => (await one(s, 'a')).progress !== undefined)
    sched.log = []
    await s.stop()
    expect(onDisk()[0]).toMatchObject({ state: 'running', renderId: 'job-1' })
    expect(app.log).not.toContain('stop')
    // the queue gets no cards in the last moment
    expect(sched.log).toEqual([])
    sched.held = false
  }

  it('the next start takes the render over, without waiting for ComfyUI', async () => {
    await closedDuringRender()
    sched.idle = 0
    const s = make()
    expect(await one(s, 'a')).toMatchObject({ state: 'waiting' })
    s.start()
    expect(sched.held).toBe(true) // at once, before the queue starts
    await until(async () => (await one(s, 'a')).state === 'running')
    app.finish()
    await ended(s)
    expect((await one(s, 'a')).state).toBe('done')
    expect(app.log.filter((x) => x === 'start')).toHaveLength(1)
  })

  it('takes a result that was finished meanwhile', async () => {
    await closedDuringRender()
    app.finish()
    app.path = '/other.mp4'
    const s = make()
    s.start()
    await ended(s)
    expect((await one(s, 'a')).resultId).toBe('a-up')
    expect(app.log.filter((x) => x === 'start')).toHaveLength(1)
  })

  it('leaves a render of somebody else of the same file alone', async () => {
    await closedDuringRender()
    app.begin(app.path, 'theirs')
    const s = make()
    s.start()
    await until(async () => (await one(s, 'a')).doing === WAITS_OTHER)
    expect(sched.held).toBe(false)
    await s.cancel((await one(s, 'a')).id)
    await ended(s)
    expect(app.log).not.toContain('stop')
    expect(app.job).toMatchObject({ id: 'theirs', state: 'running' })
  })

  it('a render whose start was still under way is stopped by a cancel, and keeps the cards until then', async () => {
    clip('a')
    app.quick = false
    app.on.start = () => {
      app.starting = true
      return new Promise(() => undefined)
    }
    const first = make()
    first.start()
    await first.add(['a'], HOW)
    await until(() => app.starting)
    await first.stop()
    expect(onDisk()[0]).toMatchObject({ begun: true, turn: 1, app: 'life-1' })
    app.on = { stop: () => void (app.starting = false) }
    const s = make()
    s.start()
    await turns()
    expect(sched.held).toBe(true)
    await s.cancel((await one(s, 'a')).id)
    await ended(s)
    expect(app.log.filter((x) => x === 'stop')).toHaveLength(1)
    expect(app.starting).toBe(false)
  })

  it('a cancel before the first answer of the app stops the render too', async () => {
    await closedDuringRender()
    let asked = false
    app.on.status = () => {
      if (asked) return
      asked = true
      return new Promise(() => undefined)
    }
    const s = make()
    s.start()
    await until(() => asked)
    await s.cancel((await one(s, 'a')).id)
    await ended(s)
    expect(app.job?.state).toBe('stopped')
  })

  it('closes the app it had started before the restart', async () => {
    app.runs = false
    await closedDuringRender()
    const s = make()
    s.start()
    await until(async () => (await one(s, 'a')).state === 'running')
    app.finish()
    await ended(s)
    expect(app.log.at(-1)).toBe('quit')
  })

  it('does it again when nothing of it is there', async () => {
    await closedDuringRender()
    app.runs = false
    app.job = null
    app.quick = true
    const s = make()
    s.start()
    await ended(s)
    expect((await one(s, 'a')).state).toBe('done')
    expect(app.log.filter((x) => x === 'start')).toHaveLength(2)
  })

  it('waits for an empty card before the clip after the one it took over', async () => {
    await closedDuringRender()
    clip('b')
    sched.idle = 0
    const s = make()
    s.start()
    await s.add(['b'], HOW)
    await until(async () => (await one(s, 'a')).state === 'running')
    app.finish()
    await until(async () => (await one(s, 'b')).doing === WAITS_IDLE)
    await turns()
    expect(app.log.filter((x) => x.startsWith('open'))).toHaveLength(1)
    sched.idle = IDLE_BEFORE_MS
    app.quick = true
    await ended(s)
    expect((await one(s, 'b')).state).toBe('done')
  })

  it('keeps a damaged file aside and drops damaged entries', async () => {
    writeFileSync(join(root, 'clip-upscales.json'), '{ half')
    expect(await make().list()).toEqual([])
    expect(existsSync(join(root, 'clip-upscales.json.bad'))).toBe(true)
    const good = { id: 'u1', itemId: 'a', title: 't', how: HOW, state: 'failed', auto: false, addedAt: 1, error: 'x' }
    writeFileSync(join(root, 'clip-upscales.json'), JSON.stringify({ version: 1, items: [null, { ...good, id: '../x' }, { ...good, how: {} }, { ...good, state: 'odd' }, good, good] }))
    expect(await make().list()).toEqual([good])
  })

  it('keeps at most 100 ended ones', async () => {
    const item = (i: number): object => ({ id: `u${i}`, itemId: 'x', title: '', how: HOW, state: 'done', auto: false, addedAt: i })
    writeFileSync(join(root, 'clip-upscales.json'), JSON.stringify({ version: 1, items: Array.from({ length: 120 }, (_, i) => item(i)) }))
    clip('a')
    const s = make()
    s.start()
    await s.add(['a'], HOW)
    await ended(s)
    const list = await s.list()
    expect(list).toHaveLength(100)
    expect(list[0].itemId).toBe('a')
    expect(list.at(-1)!.id).toBe('u21')
  })
})

describe('what may be added', () => {
  it('refuses what is no clip, upscaled already, unknown or too many, and adds nothing then', async () => {
    clip('a')
    clip('up', { upscaled: HOW })
    clip('pic', { kind: 'image' })
    const s = make()
    await expect(s.add(['a', 'up'], HOW)).rejects.toThrow(ALREADY_UPSCALED)
    await expect(s.add(['a', 'pic'], HOW)).rejects.toThrow('Only clips')
    await expect(s.add(['a', 'nobody'], HOW)).rejects.toThrow(CLIP_GONE)
    expect(await s.list()).toEqual([])
    const many = Array.from({ length: CLIP_UPSCALE_MAX }, (_, i) => clip(`m${i}`).id)
    await s.add(many, HOW)
    await expect(s.add(['a'], HOW)).rejects.toThrow('At most 200')
    installed = false
    expect(await s.state()).toEqual({ ok: false, reason: 'It is not installed.' })
    await expect(s.add(['a'], HOW)).rejects.toThrow('It is not installed.')
  })

  it('the switch takes new clips of the Video page only', async () => {
    const s = make()
    const all = [
      clip('v'),
      clip('test', { testId: 't1' }),
      clip('up', { upscaled: HOW }),
      clip('flow', { settings: makeSettings({ recipeId: 'workflow' }) }),
      clip('pic', { kind: 'image', settings: makeSettings({ recipeId: 'krea' }) })
    ]
    s.libraryAdded(all)
    expect(await s.list()).toEqual([])
    await s.setSettings({ size: '2k', speed: 'full', auto: true })
    s.libraryAdded(all)
    expect((await s.list()).map((u) => [u.itemId, u.auto, u.how])).toEqual([['v', true, { size: '2k', speed: 'full' }]])
  })

  it('the switch keeps clips beyond the limit in the list, to be tried again', async () => {
    settings.auto = true
    const s = make() // not started: they pile up
    s.libraryAdded(Array.from({ length: CLIP_UPSCALE_MAX - 1 }, (_, i) => clip(`m${i}`)))
    s.libraryAdded([clip('fits'), clip('late')])
    expect((await one(s, 'fits')).state).toBe('waiting')
    expect(await one(s, 'late')).toMatchObject({ state: 'failed', auto: true, error: expect.stringContaining('At most 200') })
  })

  it('the switch without an upscaler leaves a failed entry and nothing else', async () => {
    installed = false
    settings.auto = true
    const s = make()
    s.start()
    s.libraryAdded([clip('v')])
    await ended(s)
    expect(await one(s, 'v')).toMatchObject({ state: 'failed', error: 'It is not installed.' })
    expect(sched.log).toEqual([])
  })
})
