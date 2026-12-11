// S4 phase 2 (docs/guided-writing-design.md 12.7, 12.3): the book channels on the real stores. guided:book's preview
// (headings, sources, the journal flag, problems), exportBook and bookText (the author / language save first, `saved`
// and one guided:changed after a save, stale / notReady / settings answers, the phone's Exports rule and share limit),
// and the Writing store's watcher ignoring Exports/.
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, symlinkSync, unlinkSync, writeFileSync } from 'node:fs'
import { BOOK_MAX_CHARS, BOOK_TOO_LONG_MESSAGE } from '../src/shared/guidedBook'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
vi.setConfig({ testTimeout: 30_000 })
import {
  GUIDED_PHONE_EXPORT_FOLDER_MESSAGE,
  GUIDED_STALE_MESSAGE,
  type GuidedBookPreview,
  type GuidedBookResult,
  type GuidedBookShown,
  type GuidedBookTextResult,
  type GuidedChange,
  type GuidedStory
} from '../src/shared/guided'
import { guidedTextHash, newSceneIndex } from '../src/shared/guidedScene'
import type { NovelChange } from '../src/shared/novel'
import { GUIDED_BOOK_SHARE_LIMIT, GUIDED_BOOK_STALE_MESSAGE } from '../src/main/guided/book'
import type { BookFilesHooks } from '../src/main/guided/bookFiles'
import { guidedHandlers } from '../src/main/guided/ipc'
import { GuidedRuns } from '../src/main/guided/runs'
import { GuidedStore } from '../src/main/guided/store'
import { ModelGate } from '../src/main/modelGate'
import { sha256 } from '../src/main/novel/files'
import { writeJournal } from '../src/main/novel/journal'
import { NovelStore } from '../src/main/novel/store'
import { PhoneHandlers } from '../src/main/phone/registry'
import { storeAdapter } from '../src/main/writing/adapters'
import type { WritingChat } from '../src/main/writing/runs'

const dirs: string[] = []
afterEach(() => {
  for (const d of dirs.splice(0)) rmSync(d, { recursive: true, force: true })
})

function silentChat(): WritingChat {
  return { countText: async (_m, t) => Math.ceil(t.length / 4), countTokens: async () => 100, start: async () => undefined, abort: () => undefined, subscribe: () => () => undefined }
}

const TEXT_A = 'Mara rowed out at dawn.\n\nThe fog **lifted** over the strait.\n'
const TEXT_B = 'The lamp went dark.\n'
const TEXT_C = 'Night fell on the crossing.\n'

async function setup(opts: { hooks?: BookFilesHooks } = {}) {
  const base = mkdtempSync(join(tmpdir(), 'guided-book-'))
  dirs.push(base)
  const novelChanges: NovelChange[] = []
  const novel = new NovelStore({
    rootSetting: () => '',
    documents: () => join(base, 'Documents'),
    trashItem: async (p) => renameSync(p, join(base, `trash-${Date.now()}-${Math.random().toString(36).slice(2)}`)),
    emit: (change) => novelChanges.push(change),
    watch: false
  })
  const changes: GuidedChange[] = []
  const store = new GuidedStore({ withScene: (f, id, fn) => novel.withScene(f, id, fn), emit: (c) => changes.push(c) })
  const runs = new GuidedRuns({
    store: storeAdapter(novel),
    chat: silentChat(),
    models: { list: () => [], ready: () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }), ensure: async () => ({ modelId: 'm1', instanceId: 'i1', contextLength: 8192 }) },
    gate: new ModelGate(),
    holds: () => true,
    emit: () => undefined
  })
  const h = guidedHandlers({ novel, store, runs, ...(opts.hooks ? { bookFileHooks: opts.hooks } : {}) })
  const call = <T>(channel: keyof typeof h, ...args: unknown[]): Promise<T> => h[channel]('window', ...args) as Promise<T>
  const phoneCall = <T>(channel: keyof typeof h, ...args: unknown[]): Promise<T> => h[channel]('phone:p1', ...args) as Promise<T>

  let st = await novel.createProject('Lantern')
  const folder = st.folder
  const c1 = st.outline.chapters[0].id
  st = await novel.outlinePatch(folder, [
    { op: 'addScene', chapterId: c1, sceneId: 's-bbbbbbbbb', title: 'B', index: null },
    { op: 'addChapter', chapterId: 'c-two222222', sceneId: 's-ccccccccc', title: 'Night crossing', index: null }
  ])
  const A = st.outline.chapters[0].scenes[0]
  const B = st.outline.chapters[0].scenes[1]
  const C = st.outline.chapters[1].scenes[0]
  const fileOf = (s: { file: string }): string => join(folder, 'manuscript', s.file)
  const story = await call<GuidedStory>('guided:start', folder, {})
  changes.length = 0

  /** Writes the scene file and an approval of exactly that text (as Approve leaves it). */
  const approve = async (s: { id: string; file: string }, text: string, n: number): Promise<void> => {
    writeFileSync(fileOf(s), text)
    const versionId = `v-000000000${n}`
    const textHash = guidedTextHash(text)
    await store.scene(folder, s.id, async (tx) => {
      const now = tx.now()
      await tx.writeVersion(versionId, text)
      await tx.writeIndex({
        ...newSceneIndex(s.id, 'approved', now),
        versions: [{ id: versionId, from: 'draft', parent: null, planId: null, note: '', modelId: 'm1', at: now, finish: 'done', words: 3, textHash, beats: null }],
        activeVersion: versionId,
        approved: { id: `a-000000000${n}`, versionId, textHash, fileHash: sha256(readFileSync(fileOf(s))), at: now }
      })
    })
    await novel.onExternalChange(folder, `manuscript/${s.file}`)
  }
  await approve(A, TEXT_A, 1)
  await approve(B, TEXT_B, 2)
  await approve(C, TEXT_C, 3)
  const out = join(base, 'out')
  mkdirSync(out)
  return { base, folder, novel, store, h, call, phoneCall, changes, novelChanges, story, A, B, C, fileOf, approve, out }
}
type T = Awaited<ReturnType<typeof setup>>

const shownOf = (p: GuidedBookPreview): GuidedBookShown =>
  Object.fromEntries(p.chapters.flatMap((c) => c.scenes.map((s) => [s.sceneId, { approvalId: s.approvalId, fileHash: s.fileHash }])))

async function req(t: T, extra: Record<string, unknown> = {}): Promise<Record<string, unknown>> {
  const p = await t.call<GuidedBookPreview>('guided:book', t.folder)
  const g = await t.store.read(t.folder)
  return { folder: t.folder, changed: 'approved', shown: shownOf(p), author: null, language: 'en', rev: g.story!.rev, ...extra }
}

describe('guided:book (the preview)', () => {
  it('headings, labels, sources, words; nothing written', async () => {
    const t = await setup()
    const p = await t.call<GuidedBookPreview>('guided:book', t.folder)
    expect(p.finished).toBe(true)
    expect(p.problems).toEqual([])
    expect(p.title).toBe('Lantern')
    expect(p.chapters.map((c) => c.heading)).toEqual(['Chapter 1', 'Chapter 2: Night crossing'])
    expect(p.chapters.flatMap((c) => c.scenes.map((s) => [s.label, s.source, s.journal]))).toEqual([
      ['Chapter 1, Scene 1', 'approved', false],
      ['Chapter 1, Scene 2', 'approved', false],
      ['Chapter 2, Scene 1', 'approved', false]
    ])
    expect(p.chapters[0].scenes[0]).toMatchObject({ approvalId: 'a-0000000001', fileHash: sha256(readFileSync(t.fileOf(t.A))) })
    expect(p.words).toBe(p.chapters.flatMap((c) => c.scenes).reduce((n, s) => n + s.words, 0))
    expect(p.chars).toBe(TEXT_A.length + TEXT_B.length + TEXT_C.length)
    expect(t.changes).toEqual([])
  })

  it('changed, unreadable, the journal flag, and a scene that is not approved', async () => {
    const t = await setup()
    writeFileSync(t.fileOf(t.A), 'Edited in the Editor.\n')
    unlinkSync(join(t.folder, '.rulz', 'guided', 'scenes', t.B.id, 'versions', 'v-0000000002.md'))
    await writeJournal(t.folder, `manuscript/${t.C.file}`, 'Unsaved words.\n', sha256(readFileSync(t.fileOf(t.C))))
    let p = await t.call<GuidedBookPreview>('guided:book', t.folder)
    expect(p.chapters.flatMap((c) => c.scenes.map((s) => [s.source, s.journal]))).toEqual([
      ['changed', false],
      ['unreadable', false],
      ['approved', true]
    ])
    expect(p.problems).toEqual([])
    // a scene that is not approved (its index at review) is a problem; Export is off
    await t.store.scene(t.folder, t.C.id, async (tx) => {
      const ix = (await tx.read()).index!
      await tx.writeIndex({ ...ix, step: 'review', approved: null })
    })
    p = await t.call<GuidedBookPreview>('guided:book', t.folder)
    expect(p.problems).toEqual(['Chapter 2, Scene 1 is not approved.'])
    expect(p.finished).toBe(false)
  })
})

describe('guided:exportBook', () => {
  it('writes the four formats into a chosen folder; saves author and language first, with saved and one guided:changed', async () => {
    const t = await setup()
    const r = await t.call<GuidedBookResult>('guided:exportBook', { ...(await req(t, { author: 'Ada Lind', language: 'de' })), formats: ['markdown', 'docx', 'epub', 'text'], to: { kind: 'folder', path: t.out } })
    expect(r.ok, JSON.stringify(r)).toBe(true)
    if (!r.ok) return
    expect(r.files).toEqual(['lantern.md', 'lantern.docx', 'lantern.epub', 'lantern.txt'])
    expect(readdirSync(t.out).sort()).toEqual(['lantern.docx', 'lantern.epub', 'lantern.md', 'lantern.txt'])
    const md = readFileSync(join(t.out, 'lantern.md'), 'utf8')
    expect(md).toContain('# Lantern\nby Ada Lind')
    expect(md).toContain('## Chapter 2: Night crossing')
    expect(r.saved).toMatchObject({ rev: t.story.rev + 1, setup: { bookAuthor: 'Ada Lind', bookLanguage: 'de' } })
    expect(t.changes).toHaveLength(1)
    expect(t.changes[0].story).toEqual(r.saved)
    expect(t.changes[0].kind ?? 'story').toBe('story')
    // the same fields again: nothing saved, no event, saved null; the set moves to the next suffix
    const r2 = await t.call<GuidedBookResult>('guided:exportBook', { ...(await req(t, { author: 'Ada Lind', language: 'de' })), formats: ['markdown'], to: { kind: 'folder', path: t.out } })
    expect(r2).toMatchObject({ ok: true, files: ['lantern (2).md'], saved: null })
    expect(t.changes).toHaveLength(1)
  })

  it('which text: the approved text, or the file text for a changed scene when asked', async () => {
    const t = await setup()
    writeFileSync(t.fileOf(t.A), 'Edited in the Editor.\n')
    const a = await t.call<GuidedBookTextResult>('guided:bookText', { ...(await req(t)), format: 'markdown' })
    expect(a.ok && a.text).toContain('The fog **lifted**')
    const f = await t.call<GuidedBookTextResult>('guided:bookText', { ...(await req(t, { changed: 'file' })), format: 'text' })
    expect(f.ok && f.text).toContain('Edited in the Editor.')
    expect(f).toMatchObject({ ok: true, name: 'lantern.txt' })
    // a file that is not valid UTF-8, when its text is asked for: the export fails with the scene's name
    writeFileSync(t.fileOf(t.A), Buffer.from([0x41, 0xff, 0x0a]))
    const bad = await t.call<GuidedBookTextResult>('guided:bookText', { ...(await req(t, { changed: 'file' })), format: 'text' })
    expect(bad).toMatchObject({ ok: false, reason: 'error' })
    if (!bad.ok && bad.reason === 'error') expect(bad.error).toContain('Chapter 1, Scene 1')
  })

  it('stale and notReady carry the preview; a save before them is still in saved, with its event', async () => {
    const t = await setup()
    const base = await req(t, { author: 'Ada Lind' })
    writeFileSync(t.fileOf(t.B), 'Changed after the screen read it.\n')
    const r = await t.call<GuidedBookResult>('guided:exportBook', { ...base, formats: ['markdown'], to: { kind: 'folder', path: t.out } })
    expect(r).toMatchObject({ ok: false, reason: 'stale', message: GUIDED_BOOK_STALE_MESSAGE })
    if (!r.ok && r.reason === 'stale') expect(r.preview.chapters[0].scenes[1].source).toBe('changed')
    expect(r.saved).toMatchObject({ setup: { bookAuthor: 'Ada Lind' } })
    expect(t.changes).toHaveLength(1)
    expect(readdirSync(t.out)).toEqual([])
    await t.store.scene(t.folder, t.C.id, async (tx) => {
      const ix = (await tx.read()).index!
      await tx.writeIndex({ ...ix, step: 'review', approved: null })
    })
    const n = await t.call<GuidedBookResult>('guided:exportBook', { ...(await req(t, { author: 'Ada Lind' })), formats: ['markdown'], to: { kind: 'folder', path: t.out } })
    expect(n).toMatchObject({ ok: false, reason: 'notReady', message: 'Chapter 2, Scene 1 is not approved.', saved: null })
    expect(readdirSync(t.out)).toEqual([])
  })

  it('settings: a stale rev answers with the story now; a wrong value with the setup sentence; nothing exported', async () => {
    const t = await setup()
    const stale = await t.call<GuidedBookResult>('guided:exportBook', { ...(await req(t, { author: 'Ada', rev: t.story.rev + 5 })), formats: ['markdown'], to: { kind: 'folder', path: t.out } })
    expect(stale).toMatchObject({ ok: false, reason: 'settings', message: GUIDED_STALE_MESSAGE, saved: null })
    if (!stale.ok && stale.reason === 'settings') expect(stale.story?.rev).toBe(t.story.rev)
    const wrong = await t.call<GuidedBookResult>('guided:exportBook', { ...(await req(t, { language: 'english' })), formats: ['markdown'], to: { kind: 'folder', path: t.out } })
    expect(wrong).toMatchObject({ ok: false, reason: 'settings', story: null, saved: null })
    // a request missing one of the three fields is refused
    const r = await req(t)
    delete r.author
    expect(await t.call<GuidedBookResult>('guided:exportBook', { ...r, formats: ['markdown'], to: { kind: 'folder', path: t.out } })).toMatchObject({ ok: false, reason: 'error' })
    expect(readdirSync(t.out)).toEqual([])
    expect(t.changes).toEqual([])
  })

  it('the file writing fails after the save: saved and the event are still there', async () => {
    const t = await setup({ hooks: { afterPublish: () => { throw new Error('disk full') } } })
    const r = await t.call<GuidedBookResult>('guided:exportBook', { ...(await req(t, { author: 'Ada' })), formats: ['markdown', 'text'], to: { kind: 'folder', path: t.out } })
    expect(r).toMatchObject({ ok: false, reason: 'error' })
    expect(r.saved).toMatchObject({ setup: { bookAuthor: 'Ada' } })
    expect(t.changes).toHaveLength(1)
    expect(readdirSync(t.out)).toEqual([])
  })

  it('bookText saves too: saved and one guided:changed; notReady after a save still carries it', async () => {
    const t = await setup()
    const r = await t.call<GuidedBookTextResult>('guided:bookText', { ...(await req(t, { author: 'Ada', language: 'pt-BR' })), format: 'markdown' })
    expect(r).toMatchObject({ ok: true, saved: { rev: t.story.rev + 1, setup: { bookAuthor: 'Ada', bookLanguage: 'pt-BR' } } })
    expect(r.ok && r.text.startsWith('# Lantern\nby Ada\n')).toBe(true)
    expect(t.changes).toHaveLength(1)
    await t.store.scene(t.folder, t.C.id, async (tx) => {
      const ix = (await tx.read()).index!
      await tx.writeIndex({ ...ix, step: 'review', approved: null })
    })
    const n = await t.call<GuidedBookTextResult>('guided:bookText', { ...(await req(t, { author: 'Ada Lind' })), format: 'text' })
    expect(n).toMatchObject({ ok: false, reason: 'notReady', saved: { setup: { bookAuthor: 'Ada Lind' } } })
    expect(t.changes).toHaveLength(2)
    expect(t.changes[1].story).toEqual(n.saved)
  })

  it('a read-only project (outline.json does not parse) saves nothing, as guided:setSetup', async () => {
    const t = await setup()
    const r0 = await req(t, { author: 'Ada' })
    writeFileSync(join(t.folder, 'outline.json'), '{ not json')
    await t.novel.onExternalChange(t.folder, 'outline.json')
    expect((await t.novel.projectState(t.folder)).blocked).toBeTruthy()
    const r = await t.call<GuidedBookResult>('guided:exportBook', { ...r0, formats: ['markdown'], to: { kind: 'folder', path: t.out } })
    expect(r).toMatchObject({ ok: false, reason: 'error', saved: null })
    expect(t.changes).toEqual([])
    expect((await t.store.read(t.folder)).story?.setup.bookAuthor ?? null).toBeNull()
  })

  it('a folder inside the project (not Exports) is refused before anything is saved', async () => {
    const t = await setup()
    const r = await t.call<GuidedBookResult>('guided:exportBook', { ...(await req(t, { author: 'Ada' })), formats: ['markdown'], to: { kind: 'folder', path: join(t.folder, 'manuscript') } })
    expect(r).toMatchObject({ ok: false, reason: 'error', error: 'Choose a folder outside the project, or its Exports folder.', saved: null })
    expect(t.changes).toEqual([])
  })
})

describe('the phone', () => {
  it('the dispatcher refuses a folder target; Save on the computer writes all four into <project>/Exports', async () => {
    const t = await setup()
    const phone = new PhoneHandlers({ projectFolders: async () => [t.folder], ownsProject: () => true })
    phone.register('guided:exportBook', (owner, r) => t.h['guided:exportBook'](owner, r) as never)
    await expect(phone.invoke('phone:p1', 'guided:exportBook', [{ ...(await req(t)), formats: ['markdown'], to: { kind: 'folder', path: t.out } }])).rejects.toThrow(GUIDED_PHONE_EXPORT_FOLDER_MESSAGE)
    // the handler refuses it too, should a call reach it another way
    expect(await t.phoneCall<GuidedBookResult>('guided:exportBook', { ...(await req(t)), formats: ['markdown'], to: { kind: 'folder', path: t.out } })).toMatchObject({ ok: false, reason: 'error', error: GUIDED_PHONE_EXPORT_FOLDER_MESSAGE })
    expect(existsSync(join(t.folder, 'Exports'))).toBe(false)
    const r = (await phone.invoke('phone:p1', 'guided:exportBook', [{ ...(await req(t)), formats: ['markdown', 'docx', 'epub', 'text'], to: { kind: 'project' } }])) as GuidedBookResult
    expect(r).toMatchObject({ ok: true, files: ['lantern.md', 'lantern.docx', 'lantern.epub', 'lantern.txt'] })
    expect(readdirSync(join(t.folder, 'Exports')).sort()).toEqual(['lantern.docx', 'lantern.epub', 'lantern.md', 'lantern.txt'])
  })

  it('bookText from a phone over the share limit answers tooLong; the window gets the text', async () => {
    const t = await setup()
    // a version holds at most 200,000 characters: three scenes of 110,000 each
    const long = `${'word '.repeat(22_000)}\n`
    await t.approve(t.A, long, 4)
    await t.approve(t.B, long, 5)
    await t.approve(t.C, long, 6)
    const r = await t.phoneCall<GuidedBookTextResult>('guided:bookText', { ...(await req(t)), format: 'text' })
    expect(r).toMatchObject({ ok: false, reason: 'tooLong' })
    if (!r.ok && r.reason === 'tooLong') {
      expect(r.chars).toBeGreaterThan(GUIDED_BOOK_SHARE_LIMIT)
      expect(r.message).toMatch(/^The book is too long to share from the phone \([\d,]+ characters\)\. Save it on the computer instead\.$/)
    }
    const w = await t.call<GuidedBookTextResult>('guided:bookText', { ...(await req(t)), format: 'text' })
    expect(w.ok).toBe(true)
  })
})

describe('limits and the Exports target', () => {
  it('a book surely over 20,000,000 characters by its file sizes is refused before any text is read', async () => {
    const t = await setup()
    // A's approved version, grown on disk past 3 x the limit in bytes (no text read: its hash is never checked)
    const v = join(t.folder, '.rulz', 'guided', 'scenes', t.A.id, 'versions', 'v-0000000001.md')
    writeFileSync(v, Buffer.alloc(3 * BOOK_MAX_CHARS + 1, 0x61))
    const p = await t.call<GuidedBookPreview>('guided:book', t.folder)
    expect(p.problems).toEqual([BOOK_TOO_LONG_MESSAGE])
    expect(p.chapters.flatMap((c) => c.scenes).every((s) => s.words === 0)).toBe(true)
    const r = await t.call<GuidedBookResult>('guided:exportBook', { folder: t.folder, changed: 'approved', shown: shownOf(p), author: null, language: 'en', rev: t.story.rev, formats: ['markdown'], to: { kind: 'folder', path: t.out } })
    expect(r).toMatchObject({ ok: false, reason: 'notReady', message: BOOK_TOO_LONG_MESSAGE })
  })

  it('a small approved version but a manuscript file grown past the budget outside the app: refused, not read', async () => {
    const t = await setup()
    writeFileSync(t.fileOf(t.B), Buffer.alloc(3 * BOOK_MAX_CHARS + 1, 0x61))
    const p = await t.call<GuidedBookPreview>('guided:book', t.folder)
    expect(p.problems).toEqual([BOOK_TOO_LONG_MESSAGE])
    expect(p.chars).toBe(0)
    expect(p.chapters.flatMap((c) => c.scenes).every((s) => s.words === 0 && s.fileHash === '')).toBe(true)
    const r = await t.call<GuidedBookTextResult>('guided:bookText', { folder: t.folder, changed: 'file', shown: shownOf(p), author: null, language: 'en', rev: t.story.rev, format: 'text' })
    expect(r).toMatchObject({ ok: false, reason: 'notReady', message: BOOK_TOO_LONG_MESSAGE })
  })

  it('texts stop being read once the running count passes the limit', async () => {
    const t = await setup()
    // three approved scenes of 7,000,000 characters each (under 3 x the limit in bytes, so they are read in turn)
    const big = 'a'.repeat(7_000_000)
    for (const [s, n] of [[t.A, 1], [t.B, 2], [t.C, 3]] as const) {
      writeFileSync(t.fileOf(s), big)
      writeFileSync(join(t.folder, '.rulz', 'guided', 'scenes', s.id, 'versions', `v-000000000${n}.md`), big)
      await t.store.scene(t.folder, s.id, async (tx) => {
        const ix = (await tx.read()).index!
        await tx.writeIndex({ ...ix, approved: { ...ix.approved!, textHash: guidedTextHash(big), fileHash: sha256(readFileSync(t.fileOf(s))) } })
      })
    }
    const p = await t.call<GuidedBookPreview>('guided:book', t.folder)
    expect(p.problems).toEqual([BOOK_TOO_LONG_MESSAGE])
    expect(p.chars).toBe(21_000_000)
  }, 60_000)

  it('the phone: an Exports folder that leads into manuscript/ is refused with the folder sentence, saved kept', async () => {
    const t = await setup()
    symlinkSync(join(t.folder, 'manuscript'), join(t.folder, 'Exports'), 'junction')
    const before = readdirSync(join(t.folder, 'manuscript')).sort()
    const r = await t.phoneCall<GuidedBookResult>('guided:exportBook', { ...(await req(t, { author: 'Ada' })), formats: ['markdown', 'text'], to: { kind: 'project' } })
    expect(r).toMatchObject({ ok: false, reason: 'error', error: 'Choose a folder outside the project, or its Exports folder.' })
    expect(r.saved).toMatchObject({ setup: { bookAuthor: 'Ada' } })
    expect(readdirSync(join(t.folder, 'manuscript')).sort()).toEqual(before)
  })
})

describe('the Writing store and Exports/', () => {
  it('onExternalChange ignores files in Exports/: no entry, no scene, no change event', async () => {
    const t = await setup()
    const before = await t.novel.projectState(t.folder)
    mkdirSync(join(t.folder, 'Exports'), { recursive: true })
    writeFileSync(join(t.folder, 'Exports', 'lantern.md'), '---\nname: Lantern\nkind: character\n---\nNot an entry.\n')
    writeFileSync(join(t.folder, 'Exports', 'lantern.txt'), 'Text.\n')
    t.novelChanges.length = 0
    await t.novel.onExternalChange(t.folder, 'Exports/lantern.md')
    await t.novel.onExternalChange(t.folder, 'Exports/lantern.txt')
    const after = await t.novel.projectState(t.folder)
    expect(t.novelChanges).toEqual([])
    expect(after.bible.map((e) => e.id)).toEqual(before.bible.map((e) => e.id))
    expect(after.outline).toEqual(before.outline)
  })
})
