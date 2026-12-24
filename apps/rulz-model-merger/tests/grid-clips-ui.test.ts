// "Keep video clips" in the window: the setting in the form, through the store, History and the queue; fetching a clip; and one
// control that plays one or two clips in step. The renderer is loaded with dynamic imports, as grid-lora-file-ui.test.ts does.
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { GridClipInfo, GridJob, GridRequest } from '../src/shared/grid'
import type { HistoryEntry } from '../src/shared/history'
import { DEFAULT_RECIPE } from '../src/shared/merge'
import { applyAdd } from '../src/shared/gridAdd'
import { applyZoom } from '../src/shared/zoom'
import { CLIP_DRIFT, cellClip, clipFacts, ClipPlayer, clipProblems, clipTime, leaveScrubBar, openClip, stepFix, type ClipElement } from '../src/renderer/src/lib/clips'

const clip: GridClipInfo = { frames: ['8', 0], fps: 16, fpsAssumed: false, audio: null }
const template = (over: object = {}) => ({
  path: 'C:\\w\\video.json',
  name: 'video.json',
  error: null,
  warnings: [],
  modelLoader: { id: '1', classType: 'UNETLoader' },
  promptInput: { id: '2', input: 'text', classType: 'CLIPTextEncode' },
  seedInputs: [],
  imageOutputs: ['9'],
  defaultPrompt: null,
  clip,
  ...over
})
const request = (over: Partial<GridRequest> = {}): GridRequest => ({
  recipe: { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors' },
  axis: { kind: 'ratio', loraIndex: null, values: [0, 0.5] },
  rowKind: 'prompts',
  prompts: ['one'],
  seed: 1,
  templatePath: 'C:\\w\\video.json',
  ...over
})
const gridJob = (req: GridRequest = request({ clips: true })): GridJob => ({
  id: 'g1',
  request: req,
  templateName: 'video.json',
  status: 'done',
  serverUrl: 'u',
  own: true,
  createdAt: 1,
  finishedAt: 2,
  cells: [
    { col: 0, row: 0, status: 'done', file: 'c0-r0.png', error: null, seconds: 1, clip: { file: 'c0-r0.mp4', bytes: 9, sound: true } },
    { col: 1, row: 0, status: 'done', file: 'c1-r0.png', error: null, seconds: 1 }
  ],
  progress: null,
  error: null
})

describe('words', () => {
  it('says where the frame rate and the sound come from', () => {
    expect(clipFacts(clip)).toBe('16 frames per second, from the workflow. The workflow has no sound.')
    expect(clipFacts({ ...clip, fps: 24, fpsAssumed: true, audio: ['1', 0] })).toBe("The workflow does not say its frame rate, so 24 frames per second is assumed. The workflow's sound comes along.")
    expect(clipFacts({ ...clip, fps: 23.976023976 })).toContain('23.98 frames')
    expect(clipFacts({ ...clip, fps: 24, fpsAssumed: true, fpsLink: ['21', 1] })).toBe('The frame rate comes from another node of the workflow. When the app cannot read it, the clips play at 24 frames per second. The workflow has no sound.')
  })
  it('says which of two clips cannot be shown', () => {
    const [fine, gone, broken] = [{ error: null, broken: false }, { error: 'It is gone.', broken: false }, { error: null, broken: true }]
    expect(clipProblems([gone, fine], false)).toEqual(['It is gone.'])
    expect(clipProblems([fine, gone], true)).toEqual(['B: It is gone.'])
    expect(clipProblems([gone, gone], true)).toEqual(['A: It is gone.', 'B: It is gone.'])
    expect(clipProblems([broken, fine], true)).toEqual(['A: This clip cannot be played, so only the image is shown.'])
    expect(clipProblems([fine, fine], true)).toEqual([])
  })
  it('writes times', () => {
    expect([0, 3.45, 59.99, 61, 0.3, Number.NaN, -1].map(clipTime)).toEqual(['0:00.0', '0:03.4', '0:59.9', '1:01.0', '0:00.3', '0:00.0', '0:00.0'])
  })
  it('knows which cells have a clip', () => {
    const job = gridJob()
    expect(cellClip(job, { col: 0, row: 0 })?.file).toBe('c0-r0.mp4')
    expect([cellClip(job, { col: 1, row: 0 }), cellClip(job, { col: 5, row: 5 }), cellClip(job, null)]).toEqual([null, null, null])
    job.cells[0].status = 'cancelled'
    expect(cellClip(job, { col: 0, row: 0 })).toBeNull()
  })
})

describe('the setting', () => {
  it('goes along with zoom and add', () => {
    for (const clips of [true, false]) {
      expect(applyZoom(request({ clips }), { values: [0.1, 0.2] }).clips).toBe(clips)
      expect(applyAdd(request({ clips }), { values: [0, 0.2] }).clips).toBe(clips)
    }
    expect('clips' in applyZoom(request(), { values: [0.1, 0.2] })).toBe(false)
  })

  it('lets the window play blob URLs, and nothing else new', () => {
    const text = readFileSync(resolve(__dirname, '../electron.vite.config.ts'), 'utf8')
    expect(text.match(/media-src[^"',]*/g)).toEqual(['media-src blob:'])
  })

  describe('with the stores', () => {
    const invokeMock = vi.fn()
    let loaded: object
    const calls = (ch: string): unknown[][] => invokeMock.mock.calls.filter((c) => c[0] === ch)
    const at = (path: string): string => `../src/renderer/src/${path}`
    beforeEach(() => {
      vi.resetModules()
      invokeMock.mockReset()
      vi.doMock('sonner', () => ({ toast: { error: vi.fn(), info: vi.fn(), success: vi.fn() } }))
      ;(globalThis as unknown as { window: unknown }).window = { rulz: { invoke: invokeMock, on: () => () => undefined }, setTimeout, clearTimeout }
      loaded = template()
      invokeMock.mockImplementation(async (ch: string) => {
        if (ch === 'grid:start') return gridJob()
        if (ch === 'grid:loadTemplate') return loaded
        if (ch === 'queue:add') return { rev: 1, running: false, entries: [] }
        throw new Error('no mock')
      })
    })
    const stores = async () => {
      const { useGrid } = await import(/* @vite-ignore */ at('stores/grid'))
      const { useMerge } = await import(/* @vite-ignore */ at('stores/merge'))
      useMerge.setState({ recipe: request().recipe } as never)
      useGrid.setState({ prompts: ['one'], seed: 1, rowKind: 'prompts', valuesText: '0, 0.5', grids: [] } as never)
      return useGrid
    }
    const sent = async (useGrid: { getState: () => { start: () => Promise<void> } }): Promise<GridRequest> => {
      await useGrid.getState().start()
      return calls('grid:start').at(-1)?.[1] as GridRequest
    }

    it('is on for a video workflow and is sent, also to the queue; another workflow puts it back on', async () => {
      const useGrid = await stores()
      await useGrid.getState().chooseTemplate()
      expect((await sent(useGrid)).clips).toBe(true)
      useGrid.getState().setClips(false)
      expect((await sent(useGrid)).clips).toBe(false)
      await useGrid.getState().addToQueue()
      expect((calls('queue:add')[0][1] as { recipe: GridRequest }).recipe.clips).toBe(false)
      // The same file read again keeps the answer, another one does not.
      await useGrid.getState().chooseTemplate()
      expect(useGrid.getState().clips).toBe(false)
      loaded = template({ path: 'C:\\w\\other.json' })
      await useGrid.getState().chooseTemplate()
      expect(useGrid.getState().clips).toBe(true)
    })

    it('another workflow from a test set puts it back on, the same one keeps the answer', async () => {
      const useGrid = await stores()
      const rows = { rowKind: 'prompts', prompts: ['one'], seed: 1, seeds: [] }
      await useGrid.getState().chooseTemplate()
      useGrid.getState().setClips(false)
      await useGrid.getState().loadTestRows(rows, 'C:\\w\\video.json')
      expect(useGrid.getState().clips).toBe(false)
      loaded = template({ path: 'C:\\w\\other.json' })
      await useGrid.getState().loadTestRows(rows, 'C:\\w\\other.json')
      expect(useGrid.getState().clips).toBe(true)
    })

    it('is sent as off on a server reached by URL, and the choice is kept for the own server', async () => {
      const useGrid = await stores()
      const { useApp } = await import(/* @vite-ignore */ at('stores/app'))
      await useGrid.getState().chooseTemplate()
      useApp.setState({ settings: { connection: { mode: 'url' } } } as never)
      expect((await sent(useGrid)).clips).toBe(false)
      await useGrid.getState().addToQueue()
      expect((calls('queue:add')[0][1] as { recipe: GridRequest }).recipe.clips).toBe(false)
      useApp.setState({ settings: { connection: { mode: 'own' } } } as never)
      expect((await sent(useGrid)).clips).toBe(true)
    })

    it('is not sent with a workflow that makes no video', async () => {
      const useGrid = await stores()
      loaded = template({ clip: undefined })
      await useGrid.getState().chooseTemplate()
      expect('clips' in (await sent(useGrid))).toBe(false)
    })

    it('comes back from History as it was, and an older sweep without it is made again without clips', async () => {
      const useGrid = await stores()
      const { useHistory } = await import(/* @vite-ignore */ at('stores/history'))
      for (const [saved, again] of [[true, true], [false, false], [undefined, false]] as const) {
        const req = JSON.parse(JSON.stringify(request({ clips: saved }))) as GridRequest
        expect(await useHistory.getState().reopen({ kind: 'grid', job: gridJob(req) } as HistoryEntry)).toBe(true)
        expect(useGrid.getState().clips).toBe(again)
        expect((await sent(useGrid)).clips).toBe(again)
      }
      // A reopened sweep of images says nothing about the next workflow.
      loaded = template({ clip: undefined })
      await useHistory.getState().reopen({ kind: 'grid', job: gridJob(request()) } as HistoryEntry)
      expect(useGrid.getState().clips).toBe(true)
    })

    describe('drawn', () => {
      // A server render reads zustand's INITIAL state, so the state a test wants is put there as well as in the store.
      const seed = (store: { setState: (p: never) => void; getInitialState: () => object }, patch: Record<string, unknown>): void => {
        Object.assign(store.getInitialState(), patch)
        store.setState(patch as never)
      }
      const draw = async (file: string, name: string, props: object, grid: object, app: object = {}, results: object = {}): Promise<string> => {
        seed((await import(/* @vite-ignore */ at('stores/grid'))).useGrid, grid as Record<string, unknown>)
        seed((await import(/* @vite-ignore */ at('stores/app'))).useApp, app as Record<string, unknown>)
        seed((await import(/* @vite-ignore */ at('stores/results'))).useResults, results as Record<string, unknown>)
        const { createElement } = await import('react')
        const { renderToStaticMarkup } = await import('react-dom/server')
        const mod = await import(/* @vite-ignore */ at(`components/${file}`))
        const ui = await import(/* @vite-ignore */ at('components/ui'))
        return renderToStaticMarkup(createElement(ui.TooltipProvider, null, createElement(mod[name], props)))
      }

      it('the form shows it only for a video workflow, and says why it is off on another server', async () => {
        const own = { settings: { connection: { mode: 'own' } } }
        const on = await draw('grid/SetupCards', 'TemplateCard', {}, { template: template() }, own)
        expect(on).toContain('Keep video clips')
        expect(on).toContain('Clips take disk space')
        expect(on).toContain('aria-checked="true"')
        const url = await draw('grid/SetupCards', 'TemplateCard', {}, { template: template() }, { settings: { connection: { mode: 'url' } } })
        expect(url).toContain('Clips need the app&#x27;s own server')
        expect(url).toMatch(/aria-checked="false"[^>]*disabled=""/)
        for (const t of [template({ clip: undefined }), template({ error: 'broken' }), null]) expect(await draw('grid/SetupCards', 'TemplateCard', {}, { template: t }, own)).not.toContain('Keep video clips')
      })

      describe('below a dialog', () => {
        afterEach(() => {
          for (const m of ['react', '@radix-ui/react-dialog', `${at('components/results/ClipPlayer')}`]) vi.doUnmock(m)
        })

        it('the clips of the compare view stop, whichever dialog it is', async () => {
          const covered: unknown[] = []
          vi.doMock(at('components/results/ClipPlayer'), () => ({
            useClips: (_j: unknown, _c: unknown, o: { covered?: boolean }) => {
              covered.push(o.covered)
              return { layers: [() => null, () => null], controls: null }
            }
          }))
          const { useDialogs, dialogOpened } = await import(/* @vite-ignore */ at('stores/dialogs'))
          const props = { job: gridJob(), a: { col: 0, row: 0 }, b: { col: 1, row: 0 } }
          const [one, two] = [dialogOpened(), dialogOpened()]
          one()
          for (const open of [useDialogs.getState().open, (two(), useDialogs.getState().open)]) {
            seed(useDialogs, { open })
            await draw('results/CompareView', 'CompareView', props, {})
          }
          expect(covered).toEqual([true, false])
        })

        it('every kind of dialog says that it is there, and that it is gone', async () => {
          // A server render runs no effects and draws no portals: both are done here by hand.
          const ends: Array<() => void> = []
          vi.doMock('react', async (original) => ({
            ...(await original<typeof import('react')>()),
            useEffect: (fn: () => (() => void) | undefined) => {
              if (/dialogOpened/.test(String(fn))) ends.push(fn() as () => void)
            }
          }))
          vi.doMock('@radix-ui/react-dialog', () => {
            const show = ({ children }: { children?: unknown }): unknown => children ?? null
            return { Root: ({ open, children }: { open: boolean; children: unknown }) => (open ? children : null), Portal: show, Overlay: show, Content: show, Title: show, Description: show, Close: show }
          })
          const { useDialogs } = await import(/* @vite-ignore */ at('stores/dialogs'))
          const count = async (file: string, name: string, props: object, results: object = {}): Promise<number> => {
            await draw(file, name, props, {}, {}, results)
            const n = useDialogs.getState().open
            for (const end of ends.splice(0)) end()
            expect(useDialogs.getState().open).toBe(0)
            return n
          }
          const ui = { onOpenChange: () => undefined, title: 'x' }
          expect(await count('ui', 'Dialog', { ...ui, open: true })).toBe(1)
          expect(await count('ui', 'Dialog', { ...ui, open: false })).toBe(0)
          expect(await count('results/BlindDialog', 'BlindDialog', { job: gridJob() })).toBe(1)
          const frame = { cols: 1, rows: 1, title: 'x', description: 'x', done: true, image: null }
          expect(await count('results/FullSizeOverlay', 'FullSizeFrame', frame, { open: { col: 0, row: 0 } })).toBe(1)
          expect(await count('results/FullSizeOverlay', 'FullSizeFrame', frame, { open: null })).toBe(0)
        })
      })

      it('only a tile with a clip has the mark', async () => {
        const out = await draw('results/ResultsGrid', 'ResultsGrid', { job: gridJob(), starredOnly: false }, {})
        expect(out.match(/Has a video clip/g)).toHaveLength(1)
        expect(out.match(/full size, with its video clip"/g)).toHaveLength(1)
      })

      it('the compare view shows that the clip is on its way, and which one has none', async () => {
        const out = await draw('results/CompareView', 'CompareView', { job: gridJob(), a: { col: 0, row: 0 }, b: { col: 1, row: 0 } }, {})
        expect(out).toContain('Loading clip')
        expect(out).toContain('B has no clip; its image is shown.')
        const without = gridJob()
        delete without.cells[0].clip
        expect(await draw('results/CompareView', 'CompareView', { job: without, a: { col: 0, row: 0 }, b: { col: 1, row: 0 } }, {})).not.toMatch(/clip/)
      })
    })
  })
})

describe('fetching a clip', () => {
  afterEach(() => void vi.restoreAllMocks())
  const spies = () => ({ made: vi.spyOn(URL, 'createObjectURL'), gone: vi.spyOn(URL, 'revokeObjectURL') })

  it('hands out a blob URL and takes it back', async () => {
    const { made, gone } = spies()
    const url = await new Promise<string>((r) => {
      const close = openClip(async () => new Uint8Array([1, 2, 3]), (u) => setTimeout(() => (close(), r(u)), 0), () => undefined)
    })
    const blob = made.mock.calls[0][0] as Blob
    expect([blob.type, [...new Uint8Array(await blob.arrayBuffer())]]).toEqual(['video/mp4', [1, 2, 3]])
    expect(gone.mock.calls).toEqual([[url]])
  })

  it('tells the view to forget the URL when it takes it back: the same clip can be opened again', async () => {
    const { gone } = spies()
    const told: string[] = []
    const close = openClip(async () => new Uint8Array(1), () => told.push('url'), () => undefined, () => told.push(`end ${gone.mock.calls.length}`))
    await new Promise((r) => setTimeout(r, 5))
    close()
    expect(told).toEqual(['url', 'end 1'])
    // The view hands that in.
    expect(readFileSync(resolve(__dirname, '../src/renderer/src/components/results/ClipPlayer.tsx'), 'utf8')).toContain('() => setGot(null)')
  })

  it('makes none for a clip that comes too late, and tells an error only to a view that is there', async () => {
    const { made, gone } = spies()
    const [onUrl, onError] = [vi.fn(), vi.fn()]
    openClip(async () => new Uint8Array(1), onUrl, onError)()
    openClip(async () => Promise.reject(new Error('gone')), onUrl, onError)()
    openClip(async () => Promise.reject(new Error('gone')), onUrl, onError)
    await new Promise((r) => setTimeout(r, 5))
    expect([made.mock.calls.length, gone.mock.calls.length, onUrl.mock.calls.length, onError.mock.calls.length]).toEqual([0, 0, 0, 1])
  })
})

describe('playing', () => {
  class Fake implements ClipElement {
    currentTime = 0
    paused = true
    readyState = 4
    loop = false
    muted = false
    seeks = 0
    constructor(readonly duration: number) {}
    /** How often it was started from its end, which goes back to the first frame, as in a <video>. */
    rewinds = 0
    async play(): Promise<void> {
      if (this.currentTime >= this.duration) {
        this.currentTime = 0
        this.rewinds++
      }
      this.paused = false
    }
    pause(): void {
      this.paused = true
    }
    /** Time goes on, as in a <video>. */
    pass(s: number): void {
      if (this.paused) return
      this.currentTime += s
      if (this.currentTime < this.duration) return
      if (this.loop) this.currentTime %= this.duration
      else {
        this.currentTime = this.duration
        this.paused = true
      }
    }
  }
  const both = (a: Fake, b: Fake, playing = true): ClipPlayer => {
    const p = new ClipPlayer(playing)
    p.use([a, b], null)
    return p
  }

  it('starts two clips together, only when both can', () => {
    const [a, b] = [new Fake(2), new Fake(2)]
    b.readyState = 1
    const p = both(a, b)
    expect(p.tick()).toEqual({ time: 0, duration: 2 })
    expect([a.paused, b.paused]).toEqual([true, true])
    b.readyState = 4
    p.tick()
    expect([a.paused, b.paused, a.loop, b.loop]).toEqual([false, false, true, true])
    p.playing = false
    p.tick()
    expect([a.paused, b.paused]).toEqual([true, true])
  })

  it('knows nothing before the length of each is known, and starts nothing by itself when it should not', () => {
    const p = both(new Fake(2), new Fake(Number.NaN))
    expect(p.tick()).toBeNull()
    const a = new Fake(2)
    const still = new ClipPlayer(false)
    still.use([a], null)
    expect(still.tick()).toEqual({ time: 0, duration: 2 })
    expect(a.paused).toBe(true)
    expect(new ClipPlayer(true).tick()).toBeNull()
  })

  it('keeps them in step: one that lags is moved, small differences and the start of the loop are left alone', () => {
    const [a, b] = [new Fake(2), new Fake(2)]
    const p = both(a, b)
    a.currentTime = 1
    b.currentTime = 0.5
    p.tick()
    expect(b.currentTime).toBe(1)
    b.currentTime = 1 + CLIP_DRIFT / 2
    p.tick()
    expect(b.currentTime).toBe(1 + CLIP_DRIFT / 2)
    expect(stepFix(0.01, 2, 1.99, 2)).toBeNull()
    expect(stepFix(0.01, 2, 1, 2)).toBe(0.01)
    // Not while its picture is still being looked for: it would never arrive.
    b.readyState = 1
    b.currentTime = 0.2
    p.tick()
    expect(b.currentTime).toBe(0.2)
  })

  it('a shorter clip waits at its end for the next round', () => {
    const [a, b] = [new Fake(1), new Fake(2)]
    const p = both(a, b)
    const seen: Array<[number, number]> = []
    for (let i = 0; i < 50; i++) {
      p.tick()
      seen.push([a.currentTime, b.currentTime])
      a.pass(0.05)
      b.pass(0.05)
    }
    for (const [x, y] of seen) expect(Math.abs(x - Math.min(y, 1))).toBeLessThanOrEqual(CLIP_DRIFT)
    expect([a.loop, b.loop]).toEqual([false, true])
  })

  it('a shorter clip that ends a moment before the leader gets there is not started again', () => {
    const [a, b] = [new Fake(1), new Fake(2)]
    const p = both(a, b)
    p.tick()
    // It runs a few milliseconds ahead, which is near enough to be left alone.
    a.pass(0.01)
    let rounds = 0
    for (let i = 0; i < 2000; i++) {
      const before = b.currentTime
      a.pass(0.004)
      b.pass(0.004)
      if (b.currentTime < before) rounds++
      p.tick()
    }
    expect(rounds).toBeGreaterThan(2)
    expect(a.rewinds).toBe(0)
    // And it does play in every round.
    p.seek(0.5)
    p.tick()
    expect(a.paused).toBe(false)
  })

  it('the mouse gives the arrow keys back to the full size view when it lets go of the scrub bar', () => {
    const focus = vi.fn()
    const closest = vi.fn((): unknown => ({ focus }))
    leaveScrubBar({ closest })
    expect(closest).toHaveBeenCalledWith('[role="dialog"]')
    expect(focus).toHaveBeenCalledTimes(1)
    // Compare is no dialog: the focus stays.
    expect(() => leaveScrubBar({ closest: () => null })).not.toThrow()
    expect(readFileSync(resolve(__dirname, '../src/renderer/src/components/results/ClipPlayer.tsx'), 'utf8')).toContain('leaveScrubBar(e.currentTarget)')
  })

  it('scrubs both, within each one, and lets one be heard', () => {
    const [a, b] = [new Fake(1), new Fake(2)]
    const p = both(a, b)
    p.seek(1.5)
    expect([a.currentTime, b.currentTime]).toEqual([1, 1.5])
    p.seek(-1)
    expect([a.currentTime, b.currentTime]).toEqual([0, 0])
    expect([a.muted, b.muted]).toEqual([true, true])
    p.use([a, b], b)
    expect([a.muted, b.muted]).toEqual([true, false])
  })
})
