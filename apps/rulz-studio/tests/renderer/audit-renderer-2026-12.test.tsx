import { createElement } from 'react'
import { renderToString } from 'react-dom/server'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { TooltipProvider } from '@renderer/components/ui'
import { CreatePage } from '@renderer/pages/CreatePage'
import { EditPage } from '@renderer/pages/EditPage'
import { GalleryPage } from '@renderer/pages/GalleryPage'
import { SettingsPage } from '@renderer/pages/SettingsPage'
import { VideoPage } from '@renderer/pages/VideoPage'
import { useApp } from '@renderer/stores/app'
import { useCatalog } from '@renderer/stores/catalog'
import { useCreate } from '@renderer/stores/create'
import { useEdit } from '@renderer/stores/edit'
import { startEvents } from '@renderer/stores/events'
import { useGallery } from '@renderer/stores/gallery'
import { useJobs } from '@renderer/stores/jobs'
import { useVideo } from '@renderer/stores/video'
import { boot, teardown, type Harness } from './helpers'
import type { Job, RecipeCheck } from '@shared/types'

// Shared switches for the mocks below (vi.mock is hoisted above the imports).
const ctl = vi.hoisted(() => ({
  storeHookCalls: 0,
  runEffects: false,
  cleanups: [] as (() => void)[],
  forceDraft: null as string | null,
  nullStates: 0,
  captured: [] as Record<string, unknown>[]
}))

// renderToString reads a store's *initial* state, so the stores serve their current state; every store hook call is
// counted (R1).
vi.mock('zustand', async (importOriginal) => {
  const z = await importOriginal<typeof import('zustand')>()
  return {
    ...z,
    create: () => (init: never) => {
      const api = z.createStore(init)
      const live = { ...api, getInitialState: api.getState }
      const hook = (selector: (s: unknown) => unknown) => {
        ctl.storeHookCalls++
        return z.useStore(live as never, selector as never)
      }
      return Object.assign(hook, api)
    }
  }
})

// There is no DOM here: effects can be run during the render (R4), and the first state that starts as null can be
// given a value (R7: the address box's draft).
vi.mock('react', async (importOriginal) => {
  const r = await importOriginal<typeof import('react')>()
  return {
    ...r,
    useEffect: (fn: () => void | (() => void), deps?: unknown[]) => {
      r.useEffect(fn, deps)
      if (ctl.runEffects) {
        try {
          const c = fn()
          if (typeof c === 'function') ctl.cleanups.push(c)
        } catch {
          // effects that set state while rendering are not the ones under test
        }
      }
    },
    useState: (init: unknown) => {
      const [v, set] = r.useState(init)
      // PromptHelperCard's draft is the third useState(null) of the Settings page (found by trying; the earlier ones belong to other cards).
      if (init === null && ctl.forceDraft !== null && ctl.nullStates++ === 2) return [ctl.forceDraft, set]
      return [v, set]
    }
  }
})

// Records the props of the address box (R7) so its onBlur can be called.
vi.mock('react/jsx-dev-runtime', async (importOriginal) => {
  const r = await importOriginal<typeof import('react/jsx-dev-runtime')>()
  return {
    ...r,
    jsxDEV: (type: never, props: Record<string, unknown>, ...rest: never[]) => {
      if (props && props['aria-label'] === 'LLM Suite address') ctl.captured.push(props)
      return (r.jsxDEV as (...a: unknown[]) => unknown)(type, props, ...rest)
    }
  }
})

const html = (el: () => ReturnType<typeof createElement>): string =>
  renderToString(createElement(TooltipProvider, null, createElement(el))).replaceAll('<!-- -->', '')

let h: Harness
beforeEach(async () => {
  h = await boot({ withVideo: true })
  await useGallery.getState().load()
})
afterEach(() => {
  ctl.runEffects = false
  ctl.forceDraft = null
  ctl.nullStates = 0
  ctl.captured.length = 0
  ctl.cleanups.splice(0).forEach((c) => c())
  vi.unstubAllGlobals()
  teardown()
})

const tick = () => new Promise<void>((r) => setTimeout(r, 0))

describe('R1 Gallery selection bar keeps its hook count', () => {
  it('calls the same number of store hooks with and without a selection', () => {
    useGallery.setState({ selected: [] })
    ctl.storeHookCalls = 0
    html(GalleryPage)
    const none = ctl.storeHookCalls
    useGallery.setState({ selected: [useGallery.getState().items[0].id] })
    ctl.storeHookCalls = 0
    html(GalleryPage)
    expect(ctl.storeHookCalls).toBe(none)
  })
})

describe('R2 catalog refetches once a server is online', () => {
  it('an empty answer is not cached, and a server coming online refills lists and LoRAs', async () => {
    const st = h.fake.fake.state
    const files = st.files
    const loras = st.loras
    // No server answered yet: main returns [] for both.
    st.files = {}
    st.loras = []
    useCatalog.setState(useCatalog.getInitialState(), true)
    await useCatalog.getState().load()
    await useCatalog.getState().ensureFolder('diffusion_models')
    expect(useCatalog.getState().loras).toEqual([])
    // asking again re-asks (the empty list was not cached as loaded)
    st.files = files
    await useCatalog.getState().ensureFolder('diffusion_models')
    expect(useCatalog.getState().files.diffusion_models?.length).toBeGreaterThan(0)

    // The server-online event refetches what was asked while nothing answered.
    st.files = {}
    useCatalog.setState({ files: {} })
    await useCatalog.getState().ensureFolder('text_encoders')
    const off = startEvents()
    try {
      for (const s of st.statuses) s.online = false
      h.fake.fake.emitServers()
      st.files = files
      st.loras = loras
      h.fake.fake.setOnline(st.statuses[0].id, true)
      h.fake.fake.emitServers()
      await tick()
      await tick()
      expect(useCatalog.getState().loras.length).toBe(loras.length)
      expect(useCatalog.getState().files.text_encoders?.length).toBeGreaterThan(0)
      // no refetch while the set of online servers stays the same
      const before = st.calls.length
      h.fake.fake.emitServers()
      await tick()
      expect(st.calls.length).toBe(before)
    } finally {
      off()
    }
  })

  it('a late empty answer of the first load does not wipe LoRAs a refresh filled meanwhile', async () => {
    const studio = h.fake as unknown as { models: { loras: () => Promise<unknown> } }
    const orig = studio.models.loras
    let release: (v: unknown) => void = () => undefined
    studio.models.loras = () => new Promise((r) => (release = r)) // the first load's answer comes late
    useCatalog.setState(useCatalog.getInitialState(), true)
    const first = useCatalog.getState().load()
    studio.models.loras = orig
    await useCatalog.getState().refreshLoras() // a server came online meanwhile
    const filled = useCatalog.getState().loras.length
    expect(filled).toBeGreaterThan(0)
    release([]) // the first load still answers what main said while no server was up
    await first
    expect(useCatalog.getState().loras.length).toBe(filled)
  })
})

describe('R3 gallery loading flag never sticks', () => {
  it('reload() while loadMore() runs clears loading', async () => {
    const g = () => useGallery.getState()
    // Enough pictures that loadMore has something to ask for.
    useGallery.setState({ total: g().items.length + 50 })
    const more = g().loadMore()
    expect(g().loading).toBe(true)
    await g().reload()
    await more
    expect(g().loading).toBe(false)
  })
  it('load() superseded by reload() clears loading', async () => {
    const g = () => useGallery.getState()
    const first = g().load()
    await g().reload()
    await first
    expect(g().loading).toBe(false)
  })
})

describe('R4 Ctrl+Enter ignores key repeat', () => {
  const press = async (page: () => ReturnType<typeof createElement>, store: { setState: (p: object) => void }, key: 'generate' | 'start'): Promise<number> => {
    const handlers: ((e: unknown) => void)[] = []
    vi.stubGlobal('window', {
      addEventListener: (t: string, f: (e: unknown) => void) => {
        if (t === 'keydown') handlers.push(f)
      },
      removeEventListener: () => undefined
    })
    const fn = vi.fn(async () => true)
    store.setState({ [key]: fn })
    ctl.runEffects = true
    html(page)
    ctl.runEffects = false
    expect(handlers.length).toBeGreaterThan(0)
    const ev = (repeat: boolean) => ({ ctrlKey: true, key: 'Enter', repeat, preventDefault: () => undefined })
    for (const f of handlers) {
      f(ev(false))
      f(ev(true))
      f(ev(true))
    }
    return fn.mock.calls.length / handlers.length
  }
  it('Create', async () => expect(await press(CreatePage, useCreate, 'generate')).toBe(1))
  it('Edit', async () => expect(await press(EditPage, useEdit, 'start')).toBe(1))
  it('Video', async () => expect(await press(VideoPage, useVideo, 'generate')).toBe(1))
})

describe('R5 only the newest check sets checks', () => {
  const checkOf = (id: string, ok: boolean): RecipeCheck[] => [{ serverId: id, ok, missingNodes: [], missingModels: [], badValues: [] }]
  const slow = (h0: Harness, answers: RecipeCheck[][]) => {
    const waiters: ((c: RecipeCheck[]) => void)[] = []
    h0.fake.recipes.check = () => new Promise<RecipeCheck[]>((res) => waiters.push(res))
    return { release: (i: number) => waiters[i](answers[i]), count: () => waiters.length }
  }
  it('Create: an older check answering last is dropped, and generate stops when its own check was superseded', async () => {
    const c = slow(h, [checkOf('a', false), checkOf('b', true)])
    const first = useCreate.getState().runCheck()
    useCreate.setState({ models: { ...useCreate.getState().models, diffusion: 'other.safetensors' } })
    const second = useCreate.getState().runCheck()
    c.release(1)
    await second
    c.release(0)
    expect(await first).toBeNull()
    expect(useCreate.getState().checks).toEqual(checkOf('b', true))
  })
  it('Create: a newer background check with the same choice does not stop generate', async () => {
    const c = slow(h, [checkOf('a', true), checkOf('a', true)])
    const submitted = h.fake.fake.state.submitted.length
    const g = useCreate.getState().generate()
    await tick()
    void useCreate.getState().runCheck() // the check a 'servers' event starts
    c.release(1)
    c.release(0)
    expect(await g).toBe(true)
    expect(h.fake.fake.state.submitted.length).toBe(submitted + 1)
    expect(h.errors).toEqual([])
  })
  it('Create: a model change during the check stops generate with a notice', async () => {
    const c = slow(h, [checkOf('a', true)])
    const submitted = h.fake.fake.state.submitted.length
    const g = useCreate.getState().generate()
    await tick()
    useCreate.setState({ models: { ...useCreate.getState().models, diffusion: 'other.safetensors' } })
    c.release(0)
    expect(await g).toBe(false)
    expect(h.fake.fake.state.submitted.length).toBe(submitted)
    expect(h.errors.join(' ')).toContain('Press Generate again')
  })
  it('Edit: an older check answering last is dropped', async () => {
    const recipeId = useEdit.getState().recipeId
    expect(recipeId).toBeTruthy()
    const c = slow(h, [checkOf('a', false), checkOf('b', true)])
    const first = useEdit.getState().runCheck()
    useEdit.setState({ models: { ...useEdit.getState().models, diffusion: 'other.safetensors' } })
    const second = useEdit.getState().runCheck()
    c.release(1)
    await second
    c.release(0)
    expect(await first).toBeNull()
    expect(useEdit.getState().checks).toEqual(checkOf('b', true))
  })
})

describe('R6 finished jobs lose their preview', () => {
  const job = (id: string, state: Job['state']): Job => ({ ...useJobs.getState().jobs[0], id, state })
  it('drops previews of done, failed and cancelled jobs, keeps the object when nothing changed', () => {
    const j = useJobs.getState()
    j.setJobs([job('a', 'running'), job('b', 'running'), job('c', 'running'), job('d', 'running')])
    for (const id of ['a', 'b', 'c', 'd']) j.setPreview({ jobId: id, dataUrl: 'data:' + id } as never)
    const before = useJobs.getState().previews
    useJobs.getState().setJobs([job('a', 'running'), job('b', 'done'), job('c', 'failed'), job('d', 'cancelled')])
    expect(Object.keys(useJobs.getState().previews)).toEqual(['a'])
    const kept = useJobs.getState().previews
    expect(kept).not.toBe(before)
    useJobs.getState().setJobs([job('a', 'running')])
    expect(useJobs.getState().previews).toBe(kept)
  })
})

describe('R7 the prompt helper address is saved without trailing slashes', () => {
  it('saves http://x:1234 for http://x:1234/ and nothing when it equals the saved address', async () => {
    const patch = vi.fn(async () => undefined)
    useApp.setState({ patchSettings: patch })
    const saved = useApp.getState().settings!.promptHelper
    ctl.forceDraft = 'http://127.0.0.1:4321//'
    ctl.captured.length = 0
    ctl.nullStates = 0
    html(SettingsPage)
    const box = ctl.captured.at(-1) as { onBlur: () => void }
    expect(box).toBeTruthy()
    box.onBlur()
    await tick()
    expect(patch).toHaveBeenCalledTimes(1)
    expect((patch.mock.calls[0] as unknown[])[0]).toEqual({ promptHelper: { url: 'http://127.0.0.1:4321', model: saved.model } })
    // the same address with a slash: no second save
    patch.mockClear()
    ctl.forceDraft = saved.url + '/'
    ctl.nullStates = 0
    html(SettingsPage)
    ;(ctl.captured.at(-1) as { onBlur: () => void }).onBlur()
    await tick()
    expect(patch).not.toHaveBeenCalled()
  })
})
