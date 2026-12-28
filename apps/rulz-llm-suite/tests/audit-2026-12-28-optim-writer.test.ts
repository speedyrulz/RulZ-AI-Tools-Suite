// Optimization audit of 2026-12-28, what RulZ Writer for Android asks of this app and shares with it: the story bible's
// name search, and reads of files the phone has already.
import { mkdtempSync, promises as fs, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { BibleEntry, NovelScene } from '@shared/novel'
import { matchEntries } from '@shared/novelTriggers'
import { NovelStore } from '../src/main/novel/store'
import { novelPhoneHandlers } from '../src/main/phone/novelHandlers'
import { PhoneHandlers } from '../src/main/phone/registry'

const entry = (id: string, name: string, more: Partial<BibleEntry> = {}): BibleEntry => ({ id, name, kind: 'character', aliases: [], triggers: [], priority: 50, always: false, body: '', problems: [], ...more })
const scene = (more: Partial<NovelScene> = {}): NovelScene => ({ id: 's1', title: 'One', file: 'a.md', beats: '', summary: '', summaryOf: '', status: 'draft', pov: null, present: [], sticky: [], targetWords: null, ...more })

describe('the names of a big story bible', () => {
  /** 300 entries with 4 phrases each, some of which are in the text, and each naming two others in its own text. */
  const bible = Array.from({ length: 300 }, (_, i) =>
    entry(`e${i}`, `Person${i}`, {
      aliases: [`the Keeper of gate ${i}`, `Old${i}`],
      triggers: [`lantern${i}`],
      priority: i % 7,
      always: i % 50 === 3,
      body: `A friend of Person${(i * 7 + 1) % 300} and Old${(i * 13 + 5) % 300}.`
    })
  )
  const text = Array.from({ length: 40 }, (_, i) => `Then Person${i * 5} spoke, and the Keeper\nof gate ${i * 7} left.`).join(' ')
  const here = scene({ pov: 'e1', present: ['e2', 'gone'], sticky: ['e4'] })

  afterEach(() => vi.unstubAllGlobals())

  it('are made into search patterns once, not for every request again', () => {
    const first = matchEntries(bible, text, here)
    let made = 0
    const Real = RegExp
    vi.stubGlobal(
      'RegExp',
      class extends Real {
        constructor(pattern: string | RegExp, flags?: string) {
          super(pattern, flags)
          made++
        }
      }
    )
    const again = matchEntries(bible, text, here)
    expect(made).toBe(0)
    expect(again).toEqual(first)
  })

  it('without links: the same entries in the same order, less the "via:" ones, and no entry’s own text is looked at', () => {
    for (const s of [here, null, scene({ sticky: ['e7', 'e9'] })]) {
      const all = matchEntries(bible, text, s)
      const direct = all.filter((m) => !m.reason.startsWith('via:'))
      expect(direct.length).toBeGreaterThan(10)
      expect(all.length).toBeGreaterThan(direct.length)
      expect(matchEntries(bible, text, s, false)).toEqual(direct)
    }
    let looked = 0
    const watched = bible.map((e) => Object.defineProperty({ ...e }, 'body', { get: () => (looked++, e.body) }))
    matchEntries(watched, text, here, false)
    expect(looked).toBe(0)
  })
})

describe('a phone that reads a file it has already', () => {
  let root: string
  let store: NovelStore
  let handlers: PhoneHandlers
  let folder: string
  let path: string
  const PHONE = 'phone:1'
  const read = (...known: unknown[]): Promise<unknown> => handlers.invoke(PHONE, 'novel:readFile', [folder, path, ...known])
  const save = async (text: string): Promise<string> => {
    const { hash } = await store.readFile(folder, path)
    const done = await store.saveFile({ folder, path, text, baseHash: hash })
    if (!done.ok) throw new Error(done.reason)
    return done.hash
  }

  beforeEach(async () => {
    root = mkdtempSync(join(tmpdir(), 'rulz-optim-writer-'))
    store = new NovelStore({ rootSetting: () => '', documents: () => join(root, 'Documents'), trashItem: async () => undefined, emit: () => undefined, watch: false })
    handlers = new PhoneHandlers({ projectFolders: async () => (await store.listProjects()).map((p) => p.folder), ownsProject: (owner, f) => store.ownersOf(f).includes(owner) })
    handlers.registerAll(novelPhoneHandlers(store))
    folder = (await store.createProject('Book')).folder
    await handlers.invoke(PHONE, 'novel:openProject', [folder])
    const { outline } = await store.openProject(folder)
    path = `manuscript/${outline.chapters[0].scenes[0].file}`
  })
  afterEach(async () => {
    await store.closeProject(folder, PHONE)
    await store.closeProject(folder)
    rmSync(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 })
  })

  it('is told that it is still the same, without the text', async () => {
    const hash = await save('The ferry was late.\n')
    const answer = await read(hash)
    // No text at all: an empty one could be taken for an emptied file.
    expect(answer).toEqual({ path, hash, same: true })
    expect(JSON.stringify(answer)).not.toContain('text')
  })

  it('gets the whole file when it names no hash (an older phone), another one, or something that is none', async () => {
    const old = await save('The ferry was late.\n')
    const hash = await save('The ferry was early.\n')
    for (const known of [[], [old], [''], [null], [true], [[hash]], [{ hash }]]) {
      expect(await read(...known)).toEqual({ path, text: 'The ferry was early.\n', hash, meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })
    }
  })

  it('gets a file changed outside the app, one that was emptied, and one that is gone', async () => {
    const hash = await save('The ferry was late.\n')
    const file = join(folder, ...path.split('/'))
    await fs.writeFile(file, 'The ferry sank.\n')
    expect(await read(hash)).toMatchObject({ text: 'The ferry sank.\n' })
    await fs.writeFile(file, '')
    const empty = (await read(hash)) as { text: string; hash: string }
    expect(empty).toMatchObject({ text: '', hash: expect.stringMatching(/^[0-9a-f]{64}$/) })
    await fs.rm(file)
    expect(await read(empty.hash)).toMatchObject({ text: '', hash: '' })
    // A missing file has no hash, so there is nothing that could be the same.
    expect(await read('')).toMatchObject({ text: '', hash: '' })
    expect(await read('')).not.toHaveProperty('same')
  })

  it('is still refused a project it has not opened', async () => {
    const hash = await save('The ferry was late.\n')
    await handlers.invoke(PHONE, 'novel:closeProject', [folder])
    await expect(read(hash)).rejects.toThrow('not open on this phone')
  })
})
