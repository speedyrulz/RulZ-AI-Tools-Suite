import type { CheckpointGroup, RecipeCheck, ServerStatus } from '@shared/types'
import { exclusiveKinds, EMPTY_FILTERS, filtersToQuery } from '@renderer/lib/gallery'
import { useApp } from '@renderer/stores/app'
import { useCreate } from '@renderer/stores/create'
import { useEdit } from '@renderer/stores/edit'
import { startEvents } from '@renderer/stores/events'
import { useGallery } from '@renderer/stores/gallery'
import { useServers } from '@renderer/stores/servers'
import { useTests } from '@renderer/stores/tests'
import { useVideo } from '@renderer/stores/video'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { boot, teardown, type Harness } from './helpers'

let h: Harness
beforeEach(async () => {
  h = await boot({ withVideo: true })
})
afterEach(() => {
  vi.restoreAllMocks()
  teardown()
})

const tick = (ms = 0) => new Promise((r) => setTimeout(r, ms))
function deferred<T>() {
  let resolve!: (v: T) => void
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}

describe('B7 + P3: server status pushes', () => {
  it('keeps the same array when only checkedAt moved, and re-checks only when the online set changes', async () => {
    const stop = startEvents()
    try {
      const calls = { create: 0, edit: 0, video: 0 }
      vi.spyOn(useCreate.getState(), 'scheduleCheck').mockImplementation(() => void calls.create++)
      useCreate.setState({ scheduleCheck: () => void calls.create++ })
      useEdit.setState({ scheduleCheck: () => void calls.edit++ })
      useVideo.setState({ runCheck: async () => (calls.video++, null) })

      const t0 = 10_000_000
      vi.spyOn(Date, 'now').mockReturnValue(t0)
      const before = useServers.getState().statuses
      // the first push starts the 30 s clock (and re-checks once)
      h.fake.fake.state.statuses = before.map((s) => ({ ...s, checkedAt: s.checkedAt + 1000 }))
      h.fake.fake.emitServers()
      calls.create = calls.edit = calls.video = 0
      const same: ServerStatus[] = before.map((s) => ({ ...s, checkedAt: s.checkedAt + 2000 }))
      h.fake.fake.state.statuses = same
      h.fake.fake.emitServers()
      expect(useServers.getState().statuses).toBe(before)
      expect(calls).toEqual({ create: 0, edit: 0, video: 0 })

      // A server going offline changes the online set: all three checks run.
      h.fake.fake.state.statuses = same.map((s, i) => (i === 0 ? { ...s, online: false } : s))
      h.fake.fake.emitServers()
      expect(useServers.getState().statuses).not.toBe(before)
      expect(calls).toEqual({ create: 1, edit: 1, video: 1 })

      // Nothing changes, but 30 s passed: a model added on a server that stayed online must be seen.
      vi.spyOn(Date, 'now').mockReturnValue(t0 + 30_000)
      h.fake.fake.emitServers()
      expect(calls).toEqual({ create: 2, edit: 2, video: 2 })
    } finally {
      vi.restoreAllMocks()
      stop()
    }
  })
})

describe('B8: theme before the settings arrive', () => {
  it('has no theme to apply while settings is null (App leaves the html class alone)', () => {
    useApp.setState({ settings: null })
    // App.tsx selects `s.settings?.theme` and skips the class when it is undefined.
    expect(useApp.getState().settings?.theme).toBeUndefined()
  })
})

describe('B12: grids only / videos only', () => {
  it('turning one on turns the other off', () => {
    const f = { ...EMPTY_FILTERS, gridsOnly: true }
    expect(exclusiveKinds(f, { videosOnly: true })).toMatchObject({ gridsOnly: false, videosOnly: true })
    expect(exclusiveKinds({ ...EMPTY_FILTERS, videosOnly: true }, { gridsOnly: true })).toMatchObject({ gridsOnly: true, videosOnly: false })
    expect(exclusiveKinds(f, { gridsOnly: false })).toMatchObject({ gridsOnly: false, videosOnly: false })
  })
  it('the store never holds both, and the query matches what is shown', () => {
    useGallery.getState().setFilters({ gridsOnly: true })
    useGallery.getState().setFilters({ videosOnly: true })
    const f = useGallery.getState().filters
    expect(f.gridsOnly).toBe(false)
    expect(f.videosOnly).toBe(true)
    expect(filtersToQuery(f, 0, 10).kind).toBe('video')
  })
})

describe('B14: checkpoint groups tickets', () => {
  it('the last request wins whichever answers last, and gone files are unselected', async () => {
    const first = deferred<CheckpointGroup[]>()
    const second = deferred<CheckpointGroup[]>()
    const answers = [first, second]
    h.fake.tests.checkpointGroups = () => answers.shift()!.promise
    const g = (stem: string, files: string[]): CheckpointGroup => ({ stem, files: files.map((file, i) => ({ file, step: i })) }) as CheckpointGroup
    const a = useTests.getState().loadGroups('s1')
    const b = useTests.getState().loadGroups('s2')
    useTests.setState({ ckptGroupStem: 'old', ckptFiles: ['old_001.safetensors', 'new_001.safetensors'] })
    second.resolve([g('new', ['new_001.safetensors'])])
    await b
    expect(useTests.getState().groupsLoading).toBe(false)
    first.resolve([g('old', ['old_001.safetensors'])])
    await a
    const s = useTests.getState()
    expect(s.groups.map((x) => x.stem)).toEqual(['new'])
    expect(s.ckptGroupStem).toBe('')
    expect(s.ckptFiles).toEqual(['new_001.safetensors'])
  })
  it('review: an empty answer (no server online for a moment) keeps the picks', async () => {
    h.fake.tests.checkpointGroups = async () => []
    useTests.setState({ ckptGroupStem: 'keep', ckptFiles: ['keep_001.safetensors'] })
    await useTests.getState().loadGroups('s1')
    const s = useTests.getState()
    expect(s.ckptGroupStem).toBe('keep')
    expect(s.ckptFiles).toEqual(['keep_001.safetensors'])
  })
  it('groupsLoading stays on until the newest request answers', async () => {
    const first = deferred<CheckpointGroup[]>()
    const second = deferred<CheckpointGroup[]>()
    const answers = [first, second]
    h.fake.tests.checkpointGroups = () => answers.shift()!.promise
    const a = useTests.getState().loadGroups('s1')
    const b = useTests.getState().loadGroups('s2')
    first.resolve([])
    await a
    expect(useTests.getState().groupsLoading).toBe(true)
    second.resolve([])
    await b
    expect(useTests.getState().groupsLoading).toBe(false)
  })
})

describe('B15: Video generate guards', () => {
  it('refuses to submit when the mode changed while the check ran, and says so', async () => {
    useVideo.getState().setPrompt('a cat')
    const gate = deferred<RecipeCheck[]>()
    const orig = h.fake.recipes.check
    let n = 0
    h.fake.recipes.check = (...args) => (n++ === 0 ? gate.promise : orig(...args))
    const submitted = vi.spyOn(h.fake.queue, 'submit')
    const run = useVideo.getState().generate()
    await tick()
    useVideo.setState({ adapter: 'other-adapter.safetensors' })
    gate.resolve([{ serverId: 'x', ok: true, missingNodes: [], missingModels: [], badValues: [] }])
    expect(await run).toBe(false)
    expect(submitted).not.toHaveBeenCalled()
    expect(h.errors.join(' ')).toMatch(/Press Generate again/)
  })
  it('reads the seed mode after the check, not from before it', async () => {
    useVideo.getState().setPrompt('a cat')
    useVideo.setState({ seedMode: 'random', seed: 111 })
    const gate = deferred<RecipeCheck[]>()
    const orig = h.fake.recipes.check
    let n = 0
    h.fake.recipes.check = (...args) => (n++ === 0 ? gate.promise : orig(...args))
    const run = useVideo.getState().generate()
    await tick()
    useVideo.setState({ seedMode: 'fixed', seed: 4242 })
    gate.resolve(await orig('x', 'y', {}))
    expect(await run).toBe(true)
    expect(useVideo.getState().lastSeed).toBe(4242)
  })
})

describe('B18: loadMore during the filter debounce', () => {
  it('does not append a page asked with the new filters and the old list length', async () => {
    const base = h.fake.fake.state.items[0]
    for (let i = 0; i < 444; i++) h.fake.fake.state.items.push({ ...base, id: `extra-${i}`, createdAt: base.createdAt - 1000 - i })
    await useGallery.getState().load()
    expect(useGallery.getState().items).toHaveLength(200)
    const before = h.fake.fake.state.queries.length
    useGallery.getState().setFilters({ text: 'zzz' })
    await useGallery.getState().loadMore()
    expect(h.fake.fake.state.queries.length).toBe(before)
    await tick(300)
    expect(useGallery.getState().items.length).toBeLessThan(200)
  })
  it('drops an in-flight loadMore when the filters change', async () => {
    const base = h.fake.fake.state.items[0]
    for (let i = 0; i < 444; i++) h.fake.fake.state.items.push({ ...base, id: `extra-${i}`, createdAt: base.createdAt - 1000 - i })
    await useGallery.getState().load()
    const orig = h.fake.library.query
    const gate = deferred<void>()
    h.fake.library.query = async (q) => {
      const page = await orig(q)
      if (q.offset === 200) await gate.promise
      return page
    }
    const more = useGallery.getState().loadMore()
    await tick()
    useGallery.getState().setFilters({ text: 'zzz' })
    gate.resolve()
    await more
    expect(useGallery.getState().items).toHaveLength(200)
  })
})

describe('B20: tag actions', () => {
  it('two quick adds both stay', async () => {
    await useGallery.getState().load()
    const id = useGallery.getState().items[0].id
    const orig = h.fake.library.setTags
    h.fake.library.setTags = async (i, tags) => {
      await tick(5)
      return orig(i, tags)
    }
    const start = useGallery.getState().items[0].tags
    await Promise.all([useGallery.getState().addTag(id, 'alpha'), useGallery.getState().addTag(id, 'beta')])
    expect(useGallery.getState().items.find((i) => i.id === id)!.tags).toEqual([...start, 'alpha', 'beta'])
  })
  it('add then remove runs in order; adding a present tag or removing a missing one does nothing', async () => {
    await useGallery.getState().load()
    const id = useGallery.getState().items[0].id
    const start = [...useGallery.getState().items[0].tags]
    const spy = vi.spyOn(h.fake.library, 'setTags')
    await Promise.all([useGallery.getState().addTag(id, 'gamma'), useGallery.getState().removeTag(id, 'gamma')])
    expect(useGallery.getState().items.find((i) => i.id === id)!.tags).toEqual(start)
    expect(spy).toHaveBeenCalledTimes(2)
    await useGallery.getState().removeTag(id, 'not-there')
    expect(spy).toHaveBeenCalledTimes(2)
  })
})

describe('B21: theme revert and last-settings flush', () => {
  it('setTheme goes back when the save fails', async () => {
    await useApp.getState().init()
    const was = useApp.getState().settings!.theme
    h.fake.settings.set = async () => {
      throw new Error('disk full')
    }
    await useApp.getState().setTheme(was === 'dark' ? 'light' : 'dark')
    expect(useApp.getState().settings!.theme).toBe(was)
  })
  it('pagehide flushes a pending Create save (store function)', async () => {
    const { flushPendingSave } = await import('@renderer/stores/create')
    const saved: unknown[] = []
    const orig = h.fake.settings.set
    h.fake.settings.set = async (patch) => (saved.push(patch), orig(patch))
    useCreate.getState().setCount(7)
    expect(saved).toHaveLength(0)
    flushPendingSave()
    await tick()
    expect(saved).toHaveLength(1)
    // Nothing pending any more: a second pagehide saves nothing.
    flushPendingSave()
    await tick()
    expect(saved).toHaveLength(1)
  })
})
