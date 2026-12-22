// Regression tests for the Writing mode's file store: failed writes, outside edits and deletes cut short by a crash.
import { mkdtempSync, promises as fsp, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { basename, join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { NovelStore, type StoreOptions } from '../src/main/novel/store'

const bases: string[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const b of bases.splice(0)) rmSync(b, { recursive: true, force: true })
})

function setup(extra: Partial<StoreOptions> = {}) {
  const base = mkdtempSync(join(tmpdir(), 'rulz-novel-audit-'))
  bases.push(base)
  const make = (): NovelStore =>
    new NovelStore({
      rootSetting: () => '',
      documents: () => join(base, 'Documents'),
      trashItem: async (p) => renameSync(p, join(base, `recycle-${Date.now()}`)),
      emit: () => undefined,
      watch: false,
      ...extra
    })
  return { make, store: make() }
}

/** Every write that would replace `name` fails, as with a full disk. */
function failWritesOf(name: string): void {
  const real = fsp.rename.bind(fsp)
  vi.spyOn(fsp, 'rename').mockImplementation(async (from, to) => {
    if (basename(String(to)) === name) throw Object.assign(new Error('disk full'), { code: 'ENOSPC' })
    return real(from, to)
  })
}

describe('a write that fails', () => {
  it('an outline change that could not be saved is not kept in memory', async () => {
    const { store, make } = setup()
    const st = await store.createProject('Full disk')
    const chapterId = st.outline.chapters[0].id
    failWritesOf('outline.json')
    await expect(store.outlinePatch(st.folder, [{ op: 'addScene', chapterId, sceneId: 's-new111', title: 'Two', index: null }])).rejects.toThrow('disk full')
    vi.restoreAllMocks()
    const inMemory = (await store.projectState(st.folder)).outline.chapters[0].scenes.map((s) => s.title)
    const onDisk = (await make().openProject(st.folder)).outline.chapters[0].scenes.map((s) => s.title)
    expect(inMemory).toEqual(onDisk)
    // Trying the same change again (the user's Add scene, with a new id) gives one new scene, not two.
    const again = await store.outlinePatch(st.folder, [{ op: 'addScene', chapterId, sceneId: 's-new222', title: 'Two', index: null }])
    expect(again.outline.chapters[0].scenes.map((s) => s.title)).toEqual(['Scene 1', 'Two'])
  })

  it('a project setting that could not be saved is not kept in memory', async () => {
    const { store } = setup()
    const st = await store.createProject('Old title')
    failWritesOf('project.json')
    await expect(store.projectPatch(st.folder, { title: 'New title' })).rejects.toThrow('disk full')
    vi.restoreAllMocks()
    expect((await store.projectState(st.folder)).project.title).toBe('Old title')
  })
})

describe('a delete cut short by a crash', () => {
  it('is restorable when the files were moved but the outline was not written', async () => {
    const { store, make } = setup()
    let st = await store.createProject('Crash')
    st = await store.outlinePatch(st.folder, [{ op: 'addScene', chapterId: st.outline.chapters[0].id, sceneId: 's-two222', title: 'Two', index: null }])
    const file = `manuscript/${st.outline.chapters[0].scenes[1].file}`
    writeFileSync(join(st.folder, ...file.split('/')), 'the only copy\n')
    const outlinePath = join(st.folder, 'outline.json')
    const outlineBefore = readFileSync(outlinePath)
    await store.deleteScene(st.folder, 's-two222')
    // The app stopped after the move and before outline.json was replaced.
    writeFileSync(outlinePath, outlineBefore)

    const after = make()
    const opened = await after.openProject(st.folder)
    expect(opened.missing).toEqual([file])
    const [item] = await after.trash(st.folder)
    const restored = await after.restoreTrash(st.folder, item.id)
    expect(readFileSync(join(st.folder, ...file.split('/')), 'utf8')).toBe('the only copy\n')
    expect(restored.missing).toEqual([])
    expect(restored.outline.chapters[0].scenes.map((s) => s.id)).toEqual(st.outline.chapters[0].scenes.map((s) => s.id))
    expect(await after.trash(st.folder)).toEqual([])
  })

  it('is restorable for a whole chapter too, and still refused when the outline uses the id for another file', async () => {
    const { store, make } = setup()
    let st = await store.createProject('Crash')
    st = await store.outlinePatch(st.folder, [{ op: 'addChapter', chapterId: 'c-two222', title: 'Two', index: null, sceneId: 's-two222' }])
    const file = st.outline.chapters[1].scenes[0].file
    const path = join(st.folder, 'manuscript', file)
    writeFileSync(path, 'the only copy\n')
    const outlinePath = join(st.folder, 'outline.json')
    const outlineBefore = readFileSync(outlinePath, 'utf8')
    await store.deleteChapter(st.folder, 'c-two222')
    writeFileSync(outlinePath, outlineBefore.replace(file, 'other.md'))
    const other = make()
    await other.openProject(st.folder)
    const [item] = await other.trash(st.folder)
    await expect(other.restoreTrash(st.folder, item.id)).rejects.toThrow('same id')

    writeFileSync(outlinePath, outlineBefore)
    const after = make()
    await after.openProject(st.folder)
    const restored = await after.restoreTrash(st.folder, item.id)
    expect(readFileSync(path, 'utf8')).toBe('the only copy\n')
    expect(restored.outline).toEqual(st.outline)
    expect(await after.trash(st.folder)).toEqual([])
  })
})

describe('outline.json edited outside while a change is being made', () => {
  it('has the outside version in the history before it is overwritten', async () => {
    let edit: (() => void) | null = null
    // guidedWork is asked in the middle of a removeBlankScene patch: the moment another program saves outline.json.
    const { store } = setup({
      guidedWork: async () => {
        edit?.()
        edit = null
        return { started: new Set(), drafted: new Set() }
      }
    })
    let st = await store.createProject('Outside')
    const chapterId = st.outline.chapters[0].id
    st = await store.outlinePatch(st.folder, [{ op: 'addScene', chapterId, sceneId: 's-two222', title: 'Two', index: null }])
    const outlinePath = join(st.folder, 'outline.json')
    edit = () => {
      const o = JSON.parse(readFileSync(outlinePath, 'utf8'))
      o.chapters[0].title = 'Named outside'
      writeFileSync(outlinePath, JSON.stringify(o))
    }
    const done = await store.outlinePatch(st.folder, [{ op: 'removeBlankScene', sceneId: 's-two222' }])
    expect(done.outline.chapters[0].title).toBe('Named outside')
    const texts = await Promise.all((await store.history(st.folder, 'outline.json')).map((h) => store.readSnapshot(st.folder, h.snapshot)))
    expect(texts.some((t) => t.includes('Named outside'))).toBe(true)
  })
})
