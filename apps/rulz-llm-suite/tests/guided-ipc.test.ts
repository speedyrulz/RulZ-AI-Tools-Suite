// The guided:* channels (src/main/guided/ipc.ts) on a real Writing store and guided store on a temp folder:
// guided:saveDoc (all checks before any write, the write order, unknown front matter and text outside the form kept,
// retry-safe new entries, what was not saved after a later failure), guided:get with damaged files, which entry belongs
// to which wizard, and the phone's folder checks through the dispatcher.
import { mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
// Disk-heavy: under the full suite's load on Windows the 5 s default is not enough.
vi.setConfig({ testTimeout: 30_000 })
import {
  GUIDED_STALE_MESSAGE,
  PHONE_GUIDED_CHANNELS,
  type GuidedGetResult,
  type GuidedSaveDocResult,
  type GuidedStory
} from '../src/shared/guided'
import type { NovelChange, NovelSaveRequest, ProjectPatch } from '../src/shared/novel'
import type { StreamEvent } from '../src/shared/types'
import { PHONE_EVENTS, PHONE_INVOKE } from '../src/shared/phone'
import { GUIDED_WINDOW_ORIGIN, guidedHandlers } from '../src/main/guided/ipc'
import { GuidedRuns } from '../src/main/guided/runs'
import { GuidedStaleError, GuidedStore } from '../src/main/guided/store'
import { ModelGate } from '../src/main/modelGate'
import { NovelStore, ProjectConflictError } from '../src/main/novel/store'
import { PhoneHandlers } from '../src/main/phone/registry'
import { storeAdapter } from '../src/main/writing/adapters'
import type { WritingChat } from '../src/main/writing/runs'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

/** A chat that never answers on its own (jobs stay running until stopped). */
function silentChat(): WritingChat {
  const handlers = new Map<string, (e: StreamEvent) => void>()
  return {
    countText: async (_m, t) => Math.ceil(t.length / 4),
    countTokens: async () => 100,
    start: async () => undefined,
    abort: (id) => handlers.get(id)?.({ type: 'done', requestId: id, stats: { stopReason: 'stopped' } } as StreamEvent),
    subscribe: (id, h) => {
      handlers.set(id, h)
      return () => void handlers.delete(id)
    }
  }
}

async function setup(opts: { store?: GuidedStore } = {}) {
  const base = mkdtempSync(join(tmpdir(), 'guided-ipc-'))
  dirs.push(base)
  const changes: { change: NovelChange; origin?: string }[] = []
  const novel = new NovelStore({
    rootSetting: () => '',
    documents: () => join(base, 'Documents'),
    trashItem: async (p) => renameSync(p, join(base, `trash-${Date.now()}`)),
    emit: (change, origin) => changes.push({ change, origin }),
    watch: false
  })
  const st = await novel.createProject('Lantern')
  const folder = st.folder
  const store = opts.store ?? new GuidedStore()
  const gate = new ModelGate()
  const runs = new GuidedRuns({
    store: storeAdapter(novel),
    chat: silentChat(),
    models: { list: () => [], ready: () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }), ensure: async () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }) },
    gate,
    holds: (owner, f) => novel.ownersOf(f).includes(owner),
    emit: () => undefined
  })
  const h = guidedHandlers({ novel, store, runs })
  const call = <T>(channel: keyof typeof h, ...args: unknown[]): Promise<T> => h[channel]('window', ...args) as Promise<T>
  const file = (rel: string): string => readFileSync(join(folder, ...rel.split('/')), 'utf8')
  const write = (rel: string, text: string): void => {
    mkdirSync(join(folder, ...rel.split('/').slice(0, -1)), { recursive: true })
    writeFileSync(join(folder, ...rel.split('/')), text)
  }
  const hashOf = async (rel: string): Promise<string> => (await novel.readFile(folder, rel)).hash
  return { novel, folder, store, runs, gate, h, call, file, write, hashOf, changes }
}

const ok = (r: GuidedSaveDocResult): Extract<GuidedSaveDocResult, { ok: true }> => {
  if (!r.ok) throw new Error(`save failed: ${JSON.stringify(r)}`)
  return r
}

describe('guided:start, guided:get, guided:setSetup', () => {
  it('makes a project a guided story, lists the entries that name a wizard, and refuses a stale rev', async () => {
    const t = await setup()
    expect(await t.call<GuidedGetResult>('guided:get', t.folder)).toEqual({ story: null, damaged: null, docs: [], plan: null, planDamaged: null, sceneRanges: true, actsCanon: true, twoModels: true })
    const story = await t.call<GuidedStory>('guided:start', t.folder, { planning: 'full', length: 'short', continuityModelId: null })
    expect(story.rev).toBe(1)
    t.write('bible/vault.md', '---\nname: Vault\nkind: other\ntemplate: item\n---\nOld.\n')
    t.write('bible/mara.md', '---\nname: Mara\nkind: character\n---\nA ferrywoman.\n')
    await t.novel.onExternalChange(t.folder, 'bible/vault.md')
    const got = await t.call<GuidedGetResult>('guided:get', t.folder)
    expect(got.story).toEqual(story)
    expect(got.docs).toEqual([{ entryId: 'vault', template: 'item' }])
    const next = await t.call<GuidedStory>('guided:setSetup', t.folder, 1, { length: 'novel' })
    expect(next.rev).toBe(2)
    await expect(t.call('guided:setSetup', t.folder, 1, { length: 'short' })).rejects.toThrow(GUIDED_STALE_MESSAGE)
  })

  it('a damaged guided.json is reported, never overwritten, and the Editor view keeps working', async () => {
    const t = await setup()
    t.write('.rulz/guided/guided.json', '{ "format": 1, "rev": ')
    const got = await t.call<GuidedGetResult>('guided:get', t.folder)
    expect(got.story).toBeNull()
    expect(got.damaged).toMatch(/^The guided story file is damaged/)
    await expect(t.call('guided:start', t.folder, {})).rejects.toThrow('damaged')
    await expect(t.call('guided:setSetup', t.folder, 1, { length: 'short' })).rejects.toThrow('damaged')
    t.write('bible/story-overview.md', '---\nname: Story overview\nkind: lore\n---\n## Premise\nOld.\n')
    await t.novel.onExternalChange(t.folder, 'bible/story-overview.md')
    const r = await t.call<GuidedSaveDocResult>('guided:saveDoc', {
      folder: t.folder,
      target: { kind: 'entry', id: 'story-overview' },
      before: { premise: 'Old.' },
      values: { premise: 'New.' },
      baseHash: await t.hashOf('bible/story-overview.md'),
      rev: 1,
      setupPatch: { length: 'short' }
    })
    expect(r).toMatchObject({ ok: false, reason: 'error' })
    expect(t.file('bible/story-overview.md')).toContain('Old.')
    expect(t.file('.rulz/guided/guided.json')).toBe('{ "format": 1, "rev": ')
    // The Writing store does not care.
    const style = await t.novel.readFile(t.folder, 'style.md')
    expect((await t.novel.saveFile({ folder: t.folder, path: 'style.md', text: 'Plain.', baseHash: style.hash })).ok).toBe(true)
  })

  it('the planning style is fixed once a scene has text', async () => {
    const t = await setup()
    await t.call('guided:start', t.folder, {})
    const st = await t.novel.projectState(t.folder)
    const rel = `manuscript/${st.outline.chapters[0].scenes[0].file}`
    await t.novel.saveFile({ folder: t.folder, path: rel, text: 'It began.', baseHash: await t.hashOf(rel) })
    await expect(t.call('guided:setSetup', t.folder, 1, { planning: 'full' })).rejects.toThrow('before the first scene is written')
    expect((await t.call<GuidedStory>('guided:setSetup', t.folder, 1, { length: 'short' })).rev).toBe(2)
  })
})

describe('guided:saveDoc', () => {
  it('keeps unknown front matter and every text outside the form; only the changed field moves; adds the template key', async () => {
    const t = await setup()
    const original =
      '---\nname: Mara\nkind: character\nmood: stormy # the author\'s own key\naliases: [Mar]\n---\nA ferrywoman.\n\n## Role\nCaptain\n\n## Secrets\nShe hides a map.\n\n## Look\nTall.\n'
    t.write('bible/mara.md', original)
    await t.novel.onExternalChange(t.folder, 'bible/mara.md')
    const r = ok(
      await t.call<GuidedSaveDocResult>('guided:saveDoc', {
        folder: t.folder,
        target: { kind: 'entry', id: 'mara' },
        before: { summary: 'A ferrywoman.', role: 'Captain', look: 'Tall.' },
        values: { summary: 'A ferrywoman.', role: 'Smuggler', look: 'Tall.' },
        baseHash: await t.hashOf('bible/mara.md')
      })
    )
    expect(r.entryId).toBe('mara')
    expect(r.rev).toBeNull()
    const text = t.file('bible/mara.md')
    expect(text).toContain("mood: stormy # the author's own key")
    expect(text).toContain('template: character')
    expect(text).toContain('A ferrywoman.\n\n## Role\nSmuggler\n\n## Secrets\nShe hides a map.\n\n## Look\nTall.\n')
    expect(r.hash).toBe(await t.hashOf('bible/mara.md'))
  })

  it('a stale file hash is a conflict and nothing is written', async () => {
    const t = await setup()
    t.write('bible/mara.md', '---\nname: Mara\nkind: character\n---\nA ferrywoman.\n')
    await t.novel.onExternalChange(t.folder, 'bible/mara.md')
    const r = await t.call<GuidedSaveDocResult>('guided:saveDoc', { folder: t.folder, target: { kind: 'entry', id: 'mara' }, before: {}, values: { role: 'Hero' }, baseHash: 'old' })
    expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'file', entryId: 'mara', diskText: '---\nname: Mara\nkind: character\n---\nA ferrywoman.\n' })
    expect(t.file('bible/mara.md')).not.toContain('Hero')
  })

  it('a new entry is made in one write with its request id; a retried save reuses it instead of making name-2', async () => {
    const t = await setup()
    const req = {
      folder: t.folder,
      target: { kind: 'new', template: 'place', requestId: 'req-123456' },
      before: {},
      values: { summary: 'A harbour town.', type: 'Town' },
      baseHash: '',
      name: 'Saltmere'
    }
    const first = ok(await t.call<GuidedSaveDocResult>('guided:saveDoc', req))
    expect(first.entryId).toBe('saltmere')
    const text = t.file('bible/saltmere.md')
    expect(text).toContain('guided_request: req-123456')
    expect(text).toContain('template: place')
    expect(text).toContain('kind: place')
    expect(text).toContain('A harbour town.\n\n## Type\nTown\n')
    // The reply was lost: the form sends the same save again (no hash, empty before).
    const again = ok(await t.call<GuidedSaveDocResult>('guided:saveDoc', req))
    expect(again.entryId).toBe('saltmere')
    expect(again.hash).toBe(first.hash)
    const ids = (await t.novel.projectState(t.folder)).bible.map((e) => e.id)
    expect(ids).toEqual(['saltmere'])
    // A different request with the same name gets the next file name.
    const other = ok(await t.call<GuidedSaveDocResult>('guided:saveDoc', { ...req, target: { kind: 'new', template: 'place', requestId: 'req-999999' } }))
    expect(other.entryId).toBe('saltmere-2')
  })

  it('a retry never writes its old values over an entry edited since: same values are done, others a conflict', async () => {
    const t = await setup()
    const req = {
      folder: t.folder,
      target: { kind: 'new', template: 'place', requestId: 'req-retry1' },
      before: {},
      values: { summary: 'A harbour town.', type: 'Town' },
      baseHash: '',
      name: 'Saltmere'
    }
    ok(await t.call<GuidedSaveDocResult>('guided:saveDoc', req))
    // Edited since (another field and a comment line): the retry's values are still there, so it is done, no write.
    const edited = t.file('bible/saltmere.md').replace('---\nA harbour', '# checked\n---\nA harbour') + '\n## Notes\nFoggy.\n'
    t.write('bible/saltmere.md', edited)
    await t.novel.onExternalChange(t.folder, 'bible/saltmere.md')
    const same = ok(await t.call<GuidedSaveDocResult>('guided:saveDoc', req))
    expect(same.entryId).toBe('saltmere')
    expect(same.hash).toBe(await t.hashOf('bible/saltmere.md'))
    expect(t.file('bible/saltmere.md')).toBe(edited)
    // A field the retry sets was changed since: a conflict, and the newer text stays.
    const newer = edited.replace('## Type\nTown', '## Type\nCity')
    t.write('bible/saltmere.md', newer)
    await t.novel.onExternalChange(t.folder, 'bible/saltmere.md')
    const r = await t.call<GuidedSaveDocResult>('guided:saveDoc', req)
    expect(r).toEqual({ ok: false, reason: 'conflict', cause: 'file', entryId: 'saltmere', diskHash: await t.hashOf('bible/saltmere.md'), diskText: newer })
    expect(t.file('bible/saltmere.md')).toBe(newer)
    expect((await t.novel.projectState(t.folder)).bible.map((e) => e.id)).toEqual(['saltmere'])
  })

  it('a retry of an entry renamed since (fields unchanged) is a conflict, not a success under the old name', async () => {
    const t = await setup()
    const req = {
      folder: t.folder,
      target: { kind: 'new', template: 'place', requestId: 'req-rename1' },
      before: {},
      values: { summary: 'A harbour town.' },
      baseHash: '',
      name: 'Saltmere'
    }
    ok(await t.call<GuidedSaveDocResult>('guided:saveDoc', req))
    const renamed = t.file('bible/saltmere.md').replace('name: Saltmere', 'name: Old Saltmere')
    t.write('bible/saltmere.md', renamed)
    await t.novel.onExternalChange(t.folder, 'bible/saltmere.md')
    const r = await t.call<GuidedSaveDocResult>('guided:saveDoc', req)
    expect(r).toEqual({ ok: false, reason: 'conflict', cause: 'file', entryId: 'saltmere', diskHash: await t.hashOf('bible/saltmere.md'), diskText: renamed })
    expect(t.file('bible/saltmere.md')).toBe(renamed)
  })

  it('a title changed elsewhere while the file is being written is not overwritten (checked again inside projectPatch)', async () => {
    const t = await setup()
    await t.call('guided:start', t.folder, {})
    // The Editor changes the title right after the guided file write, before the guided project patch.
    const novel = {
      projectState: (f: string) => t.novel.projectState(f),
      readFile: (f: string, rel: string) => t.novel.readFile(f, rel),
      projectPatch: (f: string, p: ProjectPatch, e?: Partial<Record<'title' | 'povTense', string>>) => t.novel.projectPatch(f, p, e),
      saveFile: async (r: NovelSaveRequest) => {
        const out = await t.novel.saveFile(r)
        await t.novel.projectPatch(t.folder, { title: 'Beacon' })
        return out
      }
    }
    const h = guidedHandlers({ novel, store: t.store, runs: t.runs })
    const r = await h['guided:saveDoc']('window', {
      folder: t.folder,
      target: { kind: 'new', template: 'overview', requestId: 'req-overview' },
      before: { title: 'Lantern' },
      values: { premise: 'P' },
      baseHash: '',
      rev: 1,
      projectPatch: { title: 'The Lamp' },
      setupPatch: { length: 'short' }
    })
    expect(r).toMatchObject({ ok: false, reason: 'error', entryId: 'story-overview', notSaved: ['project', 'setup'], hash: await t.hashOf('bible/story-overview.md') })
    expect((await t.novel.projectState(t.folder)).project.title).toBe('Beacon')
    expect(JSON.parse(t.file('.rulz/guided/guided.json')).rev).toBe(1)
  })

  it('every conflict names the entry it is about: style null, existing overview, project on an existing entry, a write race', async () => {
    const t = await setup()
    await t.call('guided:start', t.folder, {})
    // style.md changed on disk: null.
    t.write('style.md', 'Plain.\n')
    await t.novel.onExternalChange(t.folder, 'style.md')
    const style = await t.call<GuidedSaveDocResult>('guided:saveDoc', { folder: t.folder, target: { kind: 'style' }, before: {}, values: { summary: 'Dry.' }, baseHash: 'old' })
    expect(style).toEqual({ ok: false, reason: 'conflict', cause: 'file', entryId: null, diskHash: await t.hashOf('style.md'), diskText: 'Plain.\n' })
    // A new overview when one exists already: story-overview.
    const overview = '---\nname: Story overview\nkind: lore\ntemplate: overview\n---\n## Premise\nP\n'
    t.write('bible/story-overview.md', overview)
    await t.novel.onExternalChange(t.folder, 'bible/story-overview.md')
    const made = await t.call<GuidedSaveDocResult>('guided:saveDoc', {
      folder: t.folder,
      target: { kind: 'new', template: 'overview', requestId: 'req-overview2' },
      before: {},
      values: { premise: 'Q' },
      baseHash: ''
    })
    expect(made).toEqual({ ok: false, reason: 'conflict', cause: 'file', entryId: 'story-overview', diskHash: await t.hashOf('bible/story-overview.md'), diskText: overview })
    // The title changed elsewhere, on the existing overview: cause project, the entry's id and hash.
    await t.novel.projectPatch(t.folder, { title: 'Beacon' })
    const base = await t.hashOf('bible/story-overview.md')
    const proj = await t.call<GuidedSaveDocResult>('guided:saveDoc', {
      folder: t.folder,
      target: { kind: 'entry', id: 'story-overview' },
      before: { title: 'Lantern' },
      values: { premise: 'Q' },
      baseHash: base,
      projectPatch: { title: 'The Lamp' }
    })
    expect(proj).toEqual({ ok: false, reason: 'conflict', cause: 'project', entryId: 'story-overview', diskHash: base, diskText: overview })
    // The file changes between the checks and the write: saveFile's own conflict, with the entry's id.
    const racing = '---\nname: Story overview\nkind: lore\ntemplate: overview\n---\n## Premise\nRaced.\n'
    const novel = {
      projectState: (f: string) => t.novel.projectState(f),
      readFile: (f: string, rel: string) => t.novel.readFile(f, rel),
      projectPatch: (f: string, p: ProjectPatch, e?: Partial<Record<'title' | 'povTense', string>>) => t.novel.projectPatch(f, p, e),
      saveFile: async (r: NovelSaveRequest) => {
        t.write('bible/story-overview.md', racing)
        await t.novel.onExternalChange(t.folder, 'bible/story-overview.md')
        return t.novel.saveFile(r)
      }
    }
    const h = guidedHandlers({ novel, store: t.store, runs: t.runs })
    const raced = await h['guided:saveDoc']('window', { folder: t.folder, target: { kind: 'entry', id: 'story-overview' }, before: {}, values: { premise: 'Q' }, baseHash: base })
    expect(raced).toMatchObject({ ok: false, reason: 'conflict', cause: 'file', entryId: 'story-overview', diskText: racing })
  })

  it('NovelStore.projectPatch with expect refuses a changed value and writes nothing; without expect it is as before', async () => {
    const t = await setup()
    await expect(t.novel.projectPatch(t.folder, { title: 'X' }, { title: 'Not Lantern' })).rejects.toBeInstanceOf(ProjectConflictError)
    expect((await t.novel.projectState(t.folder)).project.title).toBe('Lantern')
    expect((await t.novel.projectPatch(t.folder, { title: 'X', povTense: 'First' }, { title: 'Lantern', povTense: '' })).title).toBe('X')
    expect((await t.novel.projectPatch(t.folder, { title: 'Y' })).title).toBe('Y')
  })

  it('setSetup waits for a saveDoc in flight on the same project (one queue), so it cannot land between check and write', async () => {
    const t = await setup()
    await t.call('guided:start', t.folder, {})
    const save = t.call<GuidedSaveDocResult>('guided:saveDoc', {
      folder: t.folder,
      target: { kind: 'new', template: 'overview', requestId: 'req-overview' },
      before: {},
      values: { premise: 'P' },
      baseHash: '',
      rev: 1,
      setupPatch: { length: 'novella' }
    })
    const set = t.call('guided:setSetup', t.folder, 1, { length: 'short' })
    expect(ok(await save).rev).toBe(2)
    await expect(set).rejects.toThrow(GUIDED_STALE_MESSAGE)
    expect(JSON.parse(t.file('.rulz/guided/guided.json')).setup.length).toBe('novella')
  })

  it('title and point of view are compare-and-set: changed elsewhere since the form loaded is a conflict, nothing written', async () => {
    const t = await setup()
    await t.call('guided:start', t.folder, {})
    await t.novel.projectPatch(t.folder, { title: 'Beacon' })
    const req = {
      folder: t.folder,
      target: { kind: 'new', template: 'overview', requestId: 'req-overview' },
      before: { title: 'Lantern', povTense: '' },
      values: { premise: 'P' },
      baseHash: '',
      rev: 1,
      projectPatch: { title: 'The Lamp' },
      setupPatch: { length: 'short' }
    }
    expect(await t.call<GuidedSaveDocResult>('guided:saveDoc', req)).toEqual({ ok: false, reason: 'conflict', cause: 'project', entryId: null, diskHash: '', diskText: '' })
    const st = await t.novel.projectState(t.folder)
    expect(st.bible).toEqual([])
    expect(st.project.title).toBe('Beacon')
    expect(JSON.parse(t.file('.rulz/guided/guided.json')).rev).toBe(1)
    // A save that does not say what it was based on is refused too.
    expect(await t.call<GuidedSaveDocResult>('guided:saveDoc', { ...req, before: {} })).toMatchObject({ ok: false, reason: 'error' })
    // Based on the current value: saved.
    ok(await t.call<GuidedSaveDocResult>('guided:saveDoc', { ...req, before: { title: 'Beacon' } }))
    expect((await t.novel.projectState(t.folder)).project.title).toBe('The Lamp')
  })

  it('the window hears about its own guided saves (they are made in main, not by its editor)', async () => {
    const t = await setup()
    t.changes.length = 0
    ok(
      await t.call<GuidedSaveDocResult>('guided:saveDoc', {
        folder: t.folder,
        target: { kind: 'new', template: 'character', requestId: 'req-abcdef' },
        before: {},
        values: { role: 'Hero' },
        baseHash: '',
        name: 'Wren'
      })
    )
    const state = t.changes.find((c) => c.change.kind === 'state')
    expect(state?.origin).toBe(GUIDED_WINDOW_ORIGIN)
    expect(state?.change.kind === 'state' && state.change.state.bible.map((e) => e.id)).toEqual(['wren'])
    expect(t.changes.some((c) => c.change.kind === 'text' && c.origin === GUIDED_WINDOW_ORIGIN)).toBe(true)
  })

  it('the overview writes the file, then project.json, then guided.json with the next rev', async () => {
    const t = await setup()
    await t.call('guided:start', t.folder, {})
    const r = ok(
      await t.call<GuidedSaveDocResult>('guided:saveDoc', {
        folder: t.folder,
        target: { kind: 'new', template: 'overview', requestId: 'req-overview' },
        before: { title: 'Lantern', povTense: '' },
        values: { premise: 'A keeper guards a lamp.' },
        baseHash: '',
        rev: 1,
        projectPatch: { title: 'The Lamp', povTense: 'Close third, past' },
        setupPatch: { length: 'novella', planning: 'full' }
      })
    )
    expect(r).toMatchObject({ entryId: 'story-overview', rev: 2 })
    const text = t.file('bible/story-overview.md')
    expect(text).toContain('name: Story overview')
    expect(text).toContain('priority: 100')
    expect(text).toContain('## Premise\nA keeper guards a lamp.')
    const project = (await t.novel.projectState(t.folder)).project
    expect(project.title).toBe('The Lamp')
    expect(project.povTense).toBe('Close third, past')
    expect(JSON.parse(t.file('.rulz/guided/guided.json')).setup).toMatchObject({ length: 'novella', planning: 'full' })
  })

  it('a stale rev on the overview is refused before anything is written', async () => {
    const t = await setup()
    await t.call('guided:start', t.folder, {})
    await t.call('guided:setSetup', t.folder, 1, { length: 'short' })
    const r = await t.call<GuidedSaveDocResult>('guided:saveDoc', {
      folder: t.folder,
      target: { kind: 'new', template: 'overview', requestId: 'req-overview' },
      before: {},
      values: { premise: 'X' },
      baseHash: '',
      rev: 1,
      projectPatch: { title: 'Other' },
      setupPatch: { length: 'novel' }
    })
    expect(r).toEqual({ ok: false, reason: 'stale', message: GUIDED_STALE_MESSAGE })
    expect((await t.novel.projectState(t.folder)).bible).toEqual([])
    expect((await t.novel.projectState(t.folder)).project.title).toBe('Lantern')
  })

  it('a failure after the file was written returns the new hash and what was not saved', async () => {
    class Failing extends GuidedStore {
      override async setSetup(): Promise<GuidedStory> {
        throw new GuidedStaleError()
      }
    }
    const t = await setup({ store: new Failing() })
    await t.call('guided:start', t.folder, {})
    const r = await t.call<GuidedSaveDocResult>('guided:saveDoc', {
      folder: t.folder,
      target: { kind: 'new', template: 'overview', requestId: 'req-overview' },
      before: { title: 'Lantern' },
      values: { premise: 'P' },
      baseHash: '',
      rev: 1,
      projectPatch: { title: 'The Lamp' },
      setupPatch: { length: 'short' }
    })
    expect(r).toMatchObject({ ok: false, reason: 'error', entryId: 'story-overview', notSaved: ['setup'] })
    expect(r.ok === false && r.reason === 'error' && r.error).toContain(GUIDED_STALE_MESSAGE)
    expect(r.ok === false && r.reason === 'error' && r.hash).toBe(await t.hashOf('bible/story-overview.md'))
    expect((await t.novel.projectState(t.folder)).project.title).toBe('The Lamp')
  })

  it('refuses before writing: an empty title, a "## " line, a rev-less setup, keys of the wrong wizard', async () => {
    const t = await setup()
    await t.call('guided:start', t.folder, {})
    const base = { folder: t.folder, target: { kind: 'new', template: 'overview', requestId: 'req-overview' }, before: {}, values: { premise: 'P' }, baseHash: '', rev: 1 }
    await expect(t.call('guided:saveDoc', { ...base, projectPatch: { title: '  ' } })).rejects.toThrow('The title cannot be empty.')
    await expect(t.call('guided:saveDoc', { ...base, rev: undefined, setupPatch: { length: 'short' } })).rejects.toThrow('which version of the guided story')
    await expect(t.call('guided:saveDoc', { ...base, setupPatch: { length: 'epic' } })).rejects.toThrow('story length')
    await expect(
      t.call('guided:saveDoc', { ...base, target: { kind: 'new', template: 'place', requestId: 'req-place1' }, name: 'X', projectPatch: { title: 'T' } })
    ).rejects.toThrow('Only the story overview sets the title.')
    const r = await t.call<GuidedSaveDocResult>('guided:saveDoc', { ...base, values: { premise: 'Line\n## Heading' } })
    expect(r).toMatchObject({ ok: false, reason: 'error' })
    expect((await t.novel.projectState(t.folder)).bible).toEqual([])
  })

  it('style.md: the whole file is the form; povTense goes to project.json', async () => {
    const t = await setup()
    t.write('style.md', 'Plain and dry.\n\n## Avoid\nAdverbs.\n')
    await t.novel.onExternalChange(t.folder, 'style.md')
    const r = ok(
      await t.call<GuidedSaveDocResult>('guided:saveDoc', {
        folder: t.folder,
        target: { kind: 'style' },
        before: { summary: 'Plain and dry.', avoid: 'Adverbs.', povTense: '' },
        values: { summary: 'Plain and dry.', avoid: 'Adverbs.', tone: 'Wry' },
        baseHash: await t.hashOf('style.md'),
        projectPatch: { povTense: 'First person, present' }
      })
    )
    expect(r.entryId).toBeNull()
    expect(t.file('style.md')).toBe('Plain and dry.\n\n## Tone\nWry\n\n## Avoid\nAdverbs.\n')
    expect((await t.novel.projectState(t.folder)).project.povTense).toBe('First person, present')
  })

  it('a lore entry without a template key needs a chosen wizard, which the save adds', async () => {
    const t = await setup()
    t.write('bible/tides.md', '---\nname: Tides\nkind: lore\n---\nThe sea rises twice a day.\n')
    await t.novel.onExternalChange(t.folder, 'bible/tides.md')
    const req = { folder: t.folder, target: { kind: 'entry', id: 'tides' }, before: {}, values: { rules: 'Never sail at night.' }, baseHash: await t.hashOf('bible/tides.md') }
    expect(await t.call<GuidedSaveDocResult>('guided:saveDoc', req)).toMatchObject({ ok: false, reason: 'error', error: expect.stringContaining('Choose a wizard') })
    ok(await t.call<GuidedSaveDocResult>('guided:saveDoc', { ...req, target: { kind: 'entry', id: 'tides', template: 'world' } }))
    expect(t.file('bible/tides.md')).toContain('template: world')
    const got = await t.call<GuidedGetResult>('guided:get', t.folder)
    expect(got.docs).toEqual([{ entryId: 'tides', template: 'world' }])
    // Now it belongs to World and rules: another wizard is refused.
    const again = { ...req, baseHash: await t.hashOf('bible/tides.md'), target: { kind: 'entry', id: 'tides', template: 'item' } }
    expect(await t.call<GuidedSaveDocResult>('guided:saveDoc', again)).toMatchObject({ ok: false, error: expect.stringContaining('World and rules') })
  })
})

describe('the phone', () => {
  it('has every guided channel and both events in the allowlist', () => {
    for (const c of PHONE_GUIDED_CHANNELS) expect(PHONE_INVOKE.has(c)).toBe(true)
    expect(PHONE_EVENTS.has('guided:job')).toBe(true)
    expect(PHONE_EVENTS.has('guided:changed')).toBe(true)
  })

  it('refuses a folder the phone did not open, on every guided channel, before the handler runs', async () => {
    const t = await setup()
    const phone = new PhoneHandlers({ projectFolders: async () => [t.folder], ownsProject: (owner, f) => t.novel.ownersOf(f).includes(owner) })
    for (const channel of PHONE_GUIDED_CHANNELS) phone.register(channel, ((owner: string, ...args: unknown[]) => t.h[channel](owner, ...args)) as never)
    const calls: [string, unknown[]][] = [
      ['guided:get', [t.folder]],
      ['guided:start', [t.folder, {}]],
      ['guided:setSetup', [t.folder, 1, {}]],
      ['guided:jobs', [t.folder]],
      ['guided:saveDoc', [{ folder: t.folder, target: { kind: 'style' }, before: {}, values: {}, baseHash: '' }]],
      ['guided:assist', [{ folder: t.folder, kind: 'fill', template: 'character', values: {} }]]
    ]
    for (const [channel, args] of calls) await expect(phone.invoke('phone:a', channel, args)).rejects.toThrow('That project is not open on this phone.')
    // A job of that project cannot be stopped or forgotten by the phone either.
    const job = t.runs.assist({ folder: t.folder, kind: 'fill', template: 'character', values: {} })
    await expect(phone.invoke('phone:a', 'guided:abort', [job.id])).rejects.toThrow('That project is not open on this phone.')
    await expect(phone.invoke('phone:a', 'guided:dismiss', [job.id])).rejects.toThrow('That project is not open on this phone.')
    // Once the phone opens the project, it may.
    await t.novel.openProject(t.folder, 'phone:a')
    expect(((await phone.invoke('phone:a', 'guided:get', [t.folder])) as GuidedGetResult).story).toBeNull()
    expect(await phone.invoke('phone:a', 'guided:jobs', [t.folder])).toHaveLength(1)
    await phone.invoke('phone:a', 'guided:abort', [job.id])
    for (let i = 0; i < 500 && t.runs.hasRunning(); i++) await new Promise((r) => setTimeout(r, 5))
    expect(t.gate.heldBy()).toBeNull()
  })
})
