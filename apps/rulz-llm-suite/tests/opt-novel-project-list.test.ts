// The project list counts a scene file again only when it changed, and the checks that need only the folders (the
// phone's guard, a new adventure's world) read no scene at all.
import { promises as fsp, mkdirSync, mkdtempSync, renameSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_SETTINGS } from '../src/shared/defaults'
import { readWorld } from '../src/main/adventure/ipc'
import { NovelStore } from '../src/main/novel/store'
import { createPhoneService } from '../src/main/phone/host'

const dirs: string[] = []
afterEach(() => {
  vi.restoreAllMocks()
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

async function setup() {
  const base = mkdtempSync(join(tmpdir(), 'opt-novel-list-'))
  dirs.push(base)
  const store = new NovelStore({
    rootSetting: () => '',
    documents: () => join(base, 'Documents'),
    trashItem: async (p) => renameSync(p, join(base, `trash-${Math.random().toString(36).slice(2)}`)),
    emit: () => undefined,
    watch: false
  })
  const make = async (title: string, text: string) => {
    const st = await store.createProject(title)
    await store.closeProject(st.folder)
    const file = join(st.folder, 'manuscript', st.outline.chapters[0].scenes[0].file)
    writeFileSync(file, text)
    return { folder: st.folder, file }
  }
  const a = await make('One', 'one two three\n')
  const b = await make('Two', 'one two\n')
  return { store, a, b, root: await store.root() }
}

/** Counts the reads of scene files while `fn` runs. */
async function sceneReads<T>(fn: () => Promise<T>): Promise<{ out: T; n: number }> {
  let n = 0
  const real = fsp.readFile
  const spy = vi.spyOn(fsp, 'readFile').mockImplementation((async (...a: Parameters<typeof fsp.readFile>) => {
    if (/[\\/]manuscript[\\/]/.test(String(a[0]))) n++
    return real(...a)
  }) as never)
  try {
    return { out: await fn(), n }
  } finally {
    spy.mockRestore()
  }
}
const wordsOf = async (store: NovelStore): Promise<Record<string, number>> => Object.fromEntries((await store.listProjects()).map((p) => [p.title, p.words]))

describe('novel:listProjects', () => {
  it('reads each scene file once while it stays the same', async () => {
    const t = await setup()
    expect((await sceneReads(() => wordsOf(t.store))).n).toBe(2)
    const second = await sceneReads(() => wordsOf(t.store))
    expect(second.out).toEqual({ One: 3, Two: 2 })
    expect(second.n).toBe(0)
  })

  it('shows an outside edit, a deleted file and a file that came back; only the changed file is read', async () => {
    const t = await setup()
    await wordsOf(t.store)
    writeFileSync(t.a.file, 'one two three four five\n')
    const edited = await sceneReads(() => wordsOf(t.store))
    expect(edited.out).toEqual({ One: 5, Two: 2 })
    expect(edited.n).toBe(1)
    rmSync(t.a.file)
    expect(await wordsOf(t.store)).toEqual({ One: 0, Two: 2 })
    writeFileSync(t.a.file, 'back\n')
    expect(await wordsOf(t.store)).toEqual({ One: 1, Two: 2 })
  })

  it('does not remember a file that could not be read', async () => {
    const t = await setup()
    const real = fsp.readFile
    const spy = vi.spyOn(fsp, 'readFile').mockImplementation((async (...a: Parameters<typeof fsp.readFile>) => {
      if (String(a[0]) === t.a.file) throw Object.assign(new Error('bad disk'), { code: 'EIO' })
      return real(...a)
    }) as never)
    expect(await wordsOf(t.store)).toEqual({ One: 0, Two: 2 })
    spy.mockRestore()
    expect(await wordsOf(t.store)).toEqual({ One: 3, Two: 2 })
  })

  it('forgets the counts of a project that is gone', async () => {
    const t = await setup()
    await wordsOf(t.store)
    renameSync(t.b.folder, join(t.root, '..', 'aside'))
    expect(await wordsOf(t.store)).toEqual({ One: 3 })
    renameSync(join(t.root, '..', 'aside'), t.b.folder)
    // Counted again, since nothing was kept for it.
    const back = await sceneReads(() => wordsOf(t.store))
    expect(back).toEqual({ out: { One: 3, Two: 2 }, n: 1 })
  })
})

describe('the folders only', () => {
  it('are the same projects as the list, a broken one included', async () => {
    const t = await setup()
    mkdirSync(join(t.root, 'Broken one'))
    writeFileSync(join(t.root, 'Broken one', 'project.json'), '{ nope')
    mkdirSync(join(t.root, 'Not a project'))
    const pick = (l: { folder: string; title: string }[]): string[] => l.map((p) => `${p.folder}|${p.title}`).sort()
    expect(pick(await t.store.listProjectFolders())).toEqual(pick(await t.store.listProjects()))
    expect(await t.store.listProjectFolders()).toHaveLength(3)
  })

  it('the phone guard reads no scene file', async () => {
    const t = await setup()
    const svc = createPhoneService({
      settings: { get: () => ({ ...DEFAULT_SETTINGS }), update: async () => ({ ...DEFAULT_SETTINGS }) },
      novel: t.store,
      version: '1.0.0',
      emitStatus: () => undefined,
      addresses: () => ['127.0.0.1'],
      dnsName: async () => undefined,
      name: 'pc'
    })
    // Refused by the guard, so nothing is opened.
    const { n } = await sceneReads(() => svc.host.invoke('phone:1', 'novel:openProject', [join(t.root, 'elsewhere')]).then(() => 'opened', (e: Error) => e.message))
    expect(n).toBe(0)
    expect(await svc.host.invoke('phone:1', 'novel:openProject', [t.a.folder])).toMatchObject({ folder: t.a.folder })
  })

  it('a new adventure reads only the scenes of its own project', async () => {
    const t = await setup()
    const { out, n } = await sceneReads(() => readWorld(t.store, t.a.folder, 'adventure:x'))
    expect(out).toMatchObject({ folder: t.a.folder, title: 'One' })
    // Opening the project counts its one scene.
    expect(n).toBeLessThanOrEqual(1)
  })
})
