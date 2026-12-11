// S3 engine phase 1: the guarded NovelStore calls of docs/guided-writing-design.md 11.5 and 11.1 (withScene,
// refuseIfJournal, file OutlineExpect, statePatch guard and expect, deleteEntry guard, createGuidedEntry, started).
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { NovelProjectState, StateFact } from '@shared/novel'
import { OutlineConflictError } from '@shared/novelOutline'
import { sha256 } from '../src/main/novel/files'
import { EntryGuardError, NovelStore, SceneFileChangedError, SceneGoneError, type SceneFileGuard } from '../src/main/novel/store'
import { findTrashOp, readManifest } from '../src/main/novel/trash'

interface Opts {
  started?: Set<string>
  busy?: Set<string>
}

function setup(o: Opts = {}) {
  const base = mkdtempSync(join(tmpdir(), 'rulz-novel-guard-'))
  const recycle = join(base, 'recycle')
  mkdirSync(recycle)
  const started = o.started ?? new Set<string>()
  const store = new NovelStore({
    rootSetting: () => '',
    documents: () => join(base, 'Documents'),
    trashItem: async (p) => renameSync(p, join(recycle, `${Date.now()}-${Math.random().toString(36).slice(2)}`)),
    emit: () => undefined,
    watch: false,
    sceneBusy: (_f, id) => (o.busy?.has(id) ? 'busy' : null),
    guidedWork: async (_f, ids) => ({ started: new Set(ids.filter((id) => started.has(id))), drafted: new Set() })
  })
  return { base, store, started }
}

async function project(o: Opts = {}) {
  const s = setup(o)
  let st = await s.store.createProject('Guards')
  st = await s.store.outlinePatch(st.folder, [{ op: 'addScene', chapterId: st.outline.chapters[0].id, sceneId: 's-two22222', title: 'Two', index: null }])
  const folder = st.folder
  const scene = st.outline.chapters[0].scenes[0]
  const rel = `manuscript/${scene.file}`
  const abs = join(folder, 'manuscript', scene.file)
  writeFileSync(abs, 'Mara opened the door.\n')
  const hash = (): string => (existsSync(abs) ? sha256(readFileSync(abs)) : '')
  const guard = (): SceneFileGuard => ({ file: rel, hash: hash() })
  return { ...s, st, folder, scene, sceneId: scene.id, chapterId: st.outline.chapters[0].id, rel, abs, hash, guard }
}
type P = Awaited<ReturnType<typeof project>>

const fact = (entity: string, from: string, over: Partial<StateFact> = {}): StateFact => ({
  id: 'f00001',
  entity,
  kind: 'carries',
  value: 'the brass key',
  about: null,
  from,
  until: null,
  ...over
})

/** A promise to release later. */
function gate(): { wait: Promise<void>; open: () => void } {
  let open = (): void => undefined
  const wait = new Promise<void>((r) => (open = r))
  return { wait, open }
}

/** Holds the guarded call inside its scene lock: the first checkFileGuard waits for the gate after its check. */
function holdGuard(p: P): { entered: Promise<void>; release: () => void } {
  const g = gate()
  const inside = gate()
  const store = p.store as unknown as { checkFileGuard: (...a: unknown[]) => Promise<void> }
  const orig = store.checkFileGuard.bind(p.store)
  let first = true
  store.checkFileGuard = async (...a: unknown[]) => {
    await orig(...a)
    if (first) {
      first = false
      inside.open()
      await g.wait
    }
  }
  return { entered: inside.wait, release: g.open }
}

/** Holds the next saveFile of the scene inside its file lock (its guard step waits for the gate). */
function holdSave(p: P): { entered: Promise<void>; release: () => void } {
  const g = gate()
  const inside = gate()
  const store = p.store as unknown as { guard: (...a: unknown[]) => Promise<void> }
  const orig = store.guard.bind(p.store)
  let armed = true
  store.guard = async (...a: unknown[]) => {
    await orig(...a)
    if (armed && a[1] === p.abs && a.length === 3) {
      armed = false
      inside.open()
      await g.wait
    }
  }
  return { entered: inside.wait, release: g.open }
}

describe('withScene', () => {
  it('runs on the fresh outline and refuses a scene that is gone, a bad id, and waits for deleteScene', async () => {
    const p = await project()
    const ref = await p.store.withScene(p.folder, p.sceneId, async (r) => r)
    expect(ref).toMatchObject({ sceneId: p.sceneId, chapterId: p.chapterId, file: p.scene.file })
    await expect(p.store.withScene(p.folder, '../x', async () => 1)).rejects.toThrow(/id/)
    const g = gate()
    const order: string[] = []
    const a = p.store.withScene(p.folder, 's-two22222', async () => {
      await g.wait
      order.push('scene step')
    })
    const del = p.store.deleteScene(p.folder, 's-two22222').then(() => order.push('delete'))
    await new Promise((r) => setTimeout(r, 30))
    expect(order).toEqual([])
    g.open()
    await Promise.all([a, del])
    expect(order).toEqual(['scene step', 'delete'])
    await expect(p.store.withScene(p.folder, 's-two22222', async () => 1)).rejects.toBeInstanceOf(SceneGoneError)
  })
})

describe('refuseIfJournal', () => {
  it('refuses over a differing journal, with and without force, and over a journal of a missing file', async () => {
    const p = await project()
    const f = await p.store.readFile(p.folder, p.rel)
    await p.store.journal(p.folder, p.rel, 'Unsaved edit.\n', f.hash)
    const before = readFileSync(p.abs, 'utf8')
    expect(await p.store.saveFile({ folder: p.folder, path: p.rel, text: 'Approved.\n', baseHash: f.hash, refuseIfJournal: true })).toEqual({ ok: false, reason: 'journal' })
    expect(await p.store.saveFile({ folder: p.folder, path: p.rel, text: 'Approved.\n', baseHash: 'x', force: true, refuseIfJournal: true })).toEqual({ ok: false, reason: 'journal' })
    // The same text as the disk: still refused, and the journal is kept (the no-change shortcut would delete it).
    expect(await p.store.saveFile({ folder: p.folder, path: p.rel, text: before, baseHash: f.hash, refuseIfJournal: true })).toEqual({ ok: false, reason: 'journal' })
    expect(readFileSync(p.abs, 'utf8')).toBe(before)
    expect(existsSync(join(p.folder, '.rulz', 'unsaved'))).toBe(true)
    // Missing file with a journal
    renameSync(p.abs, `${p.abs}.away`)
    expect(await p.store.saveFile({ folder: p.folder, path: p.rel, text: 'Approved.\n', baseHash: '', force: true, refuseIfJournal: true })).toEqual({ ok: false, reason: 'journal' })
    expect(existsSync(p.abs)).toBe(false)
    renameSync(`${p.abs}.away`, p.abs)
    // A journal equal to the disk does not refuse; without the flag a journal never refuses.
    await p.store.journal(p.folder, p.rel, before, f.hash)
    expect((await p.store.saveFile({ folder: p.folder, path: p.rel, text: 'Approved.\n', baseHash: f.hash, refuseIfJournal: true })).ok).toBe(true)
    const f2 = await p.store.readFile(p.folder, p.rel)
    await p.store.journal(p.folder, p.rel, 'Other.\n', f2.hash)
    expect((await p.store.saveFile({ folder: p.folder, path: p.rel, text: 'Plain save.\n', baseHash: f2.hash })).ok).toBe(true)
  })
})

describe('file OutlineExpect', () => {
  it('applies when the hash holds and refuses (nothing written) when the file changed', async () => {
    const p = await project()
    const st = await p.store.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.sceneId, field: 'summary', value: 'One.' }], [p.guard()])
    expect(st.outline.chapters[0].scenes[0].summary).toBe('One.')
    const old = p.guard()
    writeFileSync(p.abs, 'Changed elsewhere.\n')
    const err = await p.store.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.sceneId, field: 'summary', value: 'Two.' }], [old]).catch((e) => e)
    expect(err).toBeInstanceOf(SceneFileChangedError)
    expect(err).toBeInstanceOf(OutlineConflictError)
    expect((await p.store.projectState(p.folder)).outline.chapters[0].scenes[0].summary).toBe('One.')
  })

  it('an absent scene file hashes to "", and an empty one does not', async () => {
    const p = await project()
    writeFileSync(p.abs, '')
    await expect(p.store.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.sceneId, field: 'summary', value: 'x' }], [{ file: p.rel, hash: '' }])).rejects.toBeInstanceOf(SceneFileChangedError)
    await p.store.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.sceneId, field: 'summary', value: 'x' }], [{ file: p.rel, hash: sha256(Buffer.alloc(0)) }])
  })

  it('refuses a guarded patch with a removeBlank op, and a guard on a path that is not a scene file', async () => {
    const p = await project()
    await expect(p.store.outlinePatch(p.folder, [{ op: 'removeBlankScene', sceneId: 's-two22222' }], [p.guard()])).rejects.toThrow(/cannot remove blank/)
    await expect(p.store.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.sceneId, field: 'summary', value: 'x' }], [{ file: 'bible/x.md', hash: '' }])).rejects.toThrow(/not a scene file/)
    expect((await p.store.projectState(p.folder)).outline.chapters[0].scenes).toHaveLength(2)
  })
})

describe('statePatch guard and expect', () => {
  it('writes nothing when the scene file changed', async () => {
    const p = await project()
    const mara = (await p.store.createEntry(p.folder, 'Mara', 'character')).id
    const old = p.guard()
    writeFileSync(p.abs, 'Changed.\n')
    await expect(p.store.statePatch(p.folder, [{ op: 'add', fact: fact(mara, p.sceneId) }], old)).rejects.toBeInstanceOf(SceneFileChangedError)
    expect(existsSync(join(p.folder, 'state.json'))).toBe(false)
    const r = await p.store.statePatch(p.folder, [{ op: 'add', fact: fact(mara, p.sceneId) }], p.guard())
    expect(r.rejected).toEqual([])
  })

  it('edit and remove with expect are refused when the fact changed since', async () => {
    const p = await project()
    const mara = (await p.store.createEntry(p.folder, 'Mara', 'character')).id
    await p.store.statePatch(p.folder, [{ op: 'add', fact: fact(mara, p.sceneId) }])
    const edit = await p.store.statePatch(p.folder, [{ op: 'edit', factId: 'f00001', changes: { value: 'a lamp' }, expect: { value: 'a sword' } }])
    expect(edit.rejected).toEqual([{ index: 0, reason: 'That fact was changed since.' }])
    const rm = await p.store.statePatch(p.folder, [{ op: 'remove', factId: 'f00001', expect: { value: 'a sword' } }])
    expect(rm.rejected[0].reason).toBe('That fact was changed since.')
    // null and a missing about are the same
    const ok = await p.store.statePatch(p.folder, [{ op: 'edit', factId: 'f00001', changes: { value: 'a lamp' }, expect: { value: 'the brass key', about: null, until: null } }])
    expect(ok.rejected).toEqual([])
    const ok2 = await p.store.statePatch(p.folder, [{ op: 'remove', factId: 'f00001', expect: { value: 'a lamp' } }])
    expect(ok2.rejected).toEqual([])
    expect(ok2.state.state.facts).toEqual([])
  })
})

describe('deleteEntry guard', () => {
  async function withEntry() {
    const p = await project()
    const e = await p.store.createEntry(p.folder, 'Mara', 'character')
    const path = join(p.folder, 'bible', `${e.id}.md`)
    return { ...p, entryId: e.id, path, entryHash: () => sha256(readFileSync(path)) }
  }

  it('refuses a changed entry and unsaved edits, and records the opId in the manifest', async () => {
    const p = await withEntry()
    const h = p.entryHash()
    await expect(p.store.deleteEntry(p.folder, p.entryId, { hash: 'nope', trashId: 't1' })).rejects.toBeInstanceOf(EntryGuardError)
    await expect(p.store.deleteEntry(p.folder, p.entryId, { hash: 'nope', trashId: 't1' })).rejects.toThrow("Mara's entry was changed since. Open it to edit or delete it.")
    await p.store.journal(p.folder, `bible/${p.entryId}.md`, 'unsaved\n', h)
    await expect(p.store.deleteEntry(p.folder, p.entryId, { hash: h, trashId: 't1' })).rejects.toThrow(/unsaved edits/)
    await p.store.discardJournal(p.folder, `bible/${p.entryId}.md`)
    expect(existsSync(p.path)).toBe(true)
    const trashDir = join(p.folder, '.rulz', 'trash')
    const before = existsSync(trashDir) ? readdirSync(trashDir) : []
    const r = await p.store.deleteEntry(p.folder, p.entryId, { hash: h, trashId: 'undo-k1' })
    expect(r.absent).toBe(false)
    expect(existsSync(p.path)).toBe(false)
    const dirs = readdirSync(trashDir).filter((d) => !before.includes(d))
    expect(dirs).toHaveLength(1)
    expect(dirs[0]).not.toContain('undo-k1')
    const m = await readManifest(p.folder, dirs[0])
    expect(m.opId).toBe('undo-k1')
    expect(m.status).toBeUndefined()
    const op = await findTrashOp(p.folder, 'undo-k1')
    expect(op).toEqual({ id: dirs[0], opId: 'undo-k1', status: 'final', copyHash: h })
    // Absent entry, with that manifest and without one
    expect(await p.store.deleteEntry(p.folder, p.entryId, { hash: h, trashId: 'undo-k1' })).toEqual({ absent: true, op })
    expect(await p.store.deleteEntry(p.folder, p.entryId, { hash: h, trashId: 'other' })).toEqual({ absent: true, op: null })
    // Without a guard an absent entry still throws
    await expect(p.store.deleteEntry(p.folder, p.entryId)).rejects.toThrow(/no longer exists/)
  })

  it('a manifest left at moving (a crash mid-move) is found with its status', async () => {
    const p = await withEntry()
    const h = p.entryHash()
    await p.store.deleteEntry(p.folder, p.entryId, { hash: h, trashId: 'undo-k2' })
    const dir = readdirSync(join(p.folder, '.rulz', 'trash'))[0]
    const mf = join(p.folder, '.rulz', 'trash', dir, 'manifest.json')
    const m = JSON.parse(readFileSync(mf, 'utf8'))
    writeFileSync(mf, JSON.stringify({ ...m, status: 'moving' }))
    expect((await findTrashOp(p.folder, 'undo-k2'))?.status).toBe('moving')
  })
})

describe('createGuidedEntry', () => {
  const text = (item: string, name: string): string => `---\nname: ${name}\nkind: character\nguided_item: ${item}\n---\n${name} is new.\n`

  it('creates in one write, then finds its own marker, and matches a name or alias instead of creating', async () => {
    const p = await project()
    const r = await p.store.createGuidedEntry(p.folder, { itemId: 'k-aaaaaaaaaa', name: 'Oskar Lind', text: text('k-aaaaaaaaaa', 'Oskar Lind') }, p.guard())
    expect(r).toMatchObject({ entryId: 'oskar-lind', created: true, matched: null })
    const file = join(p.folder, 'bible', 'oskar-lind.md')
    expect(readFileSync(file, 'utf8')).toBe(text('k-aaaaaaaaaa', 'Oskar Lind'))
    expect(r.hash).toBe(sha256(readFileSync(file)))
    const again = await p.store.createGuidedEntry(p.folder, { itemId: 'k-aaaaaaaaaa', name: 'Oskar Lind', text: text('k-aaaaaaaaaa', 'Oskar Lind') }, p.guard())
    expect(again).toEqual({ entryId: 'oskar-lind', hash: r.hash, created: false, matched: 'marker' })
    const mara = await p.store.createEntry(p.folder, 'Mara Venn', 'character')
    const byName = await p.store.createGuidedEntry(p.folder, { itemId: 'k-bbbbbbbbbb', name: 'mara venn', text: text('k-bbbbbbbbbb', 'Mara Venn') }, p.guard())
    expect(byName).toMatchObject({ entryId: mara.id, created: false, matched: 'name' })
    expect(readdirSync(join(p.folder, 'bible')).filter((n) => n.endsWith('.md'))).toHaveLength(2)
  })

  it('a marker match gives the hash of what was written, not of an author edit made since (so Undo reads it as changed)', async () => {
    const p = await project()
    const t = text('k-aaaaaaaaaa', 'Oskar Lind')
    const r = await p.store.createGuidedEntry(p.folder, { itemId: 'k-aaaaaaaaaa', name: 'Oskar Lind', text: t }, p.guard())
    const file = join(p.folder, 'bible', 'oskar-lind.md')
    writeFileSync(file, `${t}The author added this.\n`)
    const again = await p.store.createGuidedEntry(p.folder, { itemId: 'k-aaaaaaaaaa', name: 'Oskar Lind', text: t }, p.guard())
    expect(again).toEqual({ entryId: 'oskar-lind', hash: r.hash, created: false, matched: 'marker' })
    expect(again.hash).not.toBe(sha256(readFileSync(file)))
  })

  it('takes the next free name, and creates nothing when the scene file changed or the marker is missing', async () => {
    const p = await project()
    writeFileSync(join(p.folder, 'bible', 'oskar.md'), 'not an entry with that name\n')
    const old = p.guard()
    writeFileSync(p.abs, 'Changed.\n')
    await expect(p.store.createGuidedEntry(p.folder, { itemId: 'k-cccccccccc', name: 'Oskar', text: text('k-cccccccccc', 'Oskar') }, old)).rejects.toBeInstanceOf(SceneFileChangedError)
    await expect(p.store.createGuidedEntry(p.folder, { itemId: 'k-cccccccccc', name: 'Oskar', text: 'no marker' }, p.guard())).rejects.toThrow(/guided_item/)
    expect(readdirSync(join(p.folder, 'bible'))).toEqual(['oskar.md'])
    const r = await p.store.createGuidedEntry(p.folder, { itemId: 'k-cccccccccc', name: 'Oskar Two', text: text('k-cccccccccc', 'Oskar Two') }, p.guard())
    expect(r.created).toBe(true)
  })
})

describe('started scenes are never blank', () => {
  it('removeBlankScene keeps a started placeholder, and deleteScene ifUnwritten refuses it', async () => {
    const p = await project({ started: new Set(['s-two22222']) })
    await expect(p.store.outlinePatch(p.folder, [{ op: 'removeBlankScene', sceneId: 's-two22222' }])).rejects.toThrow()
    await expect(p.store.deleteScene(p.folder, 's-two22222', { ifUnwritten: true })).rejects.toThrow()
    expect((await p.store.projectState(p.folder)).outline.chapters[0].scenes.map((s) => s.id)).toContain('s-two22222')
    p.started.clear()
    await p.store.outlinePatch(p.folder, [{ op: 'removeBlankScene', sceneId: 's-two22222' }])
    expect((await p.store.projectState(p.folder)).outline.chapters[0].scenes.map((s) => s.id)).not.toContain('s-two22222')
  })

  it('deletes of a scene or chapter are refused while a guided job runs for it', async () => {
    const p = await project({ busy: new Set(['s-two22222']) })
    await expect(p.store.deleteScene(p.folder, 's-two22222')).rejects.toThrow(/guided/i)
    await expect(p.store.deleteChapter(p.folder, p.chapterId)).rejects.toThrow(/guided/i)
  })
})

// The five item kinds a continuity apply writes under the scene file's lock (11.5 "Interleaving").
type Kind = 'summary' | 'chapter summary' | 'entry' | 'state add' | 'state end'
const KINDS: Kind[] = ['summary', 'chapter summary', 'entry', 'state add', 'state end']

async function guarded(p: P, kind: Kind, g: SceneFileGuard, mara: string): Promise<unknown> {
  switch (kind) {
    case 'summary':
      return p.store.outlinePatch(p.folder, [{ op: 'setScene', sceneId: p.sceneId, field: 'summary', value: 'Guided.' }], [g])
    case 'chapter summary':
      return p.store.outlinePatch(p.folder, [{ op: 'setChapter', chapterId: p.chapterId, field: 'summary', value: 'Guided.' }], [g])
    case 'entry':
      return p.store.createGuidedEntry(p.folder, { itemId: 'k-dddddddddd', name: 'Oskar', text: '---\nname: Oskar\nguided_item: k-dddddddddd\n---\n' }, g)
    case 'state add':
      return p.store.statePatch(p.folder, [{ op: 'add', fact: fact(mara, p.sceneId, { id: 'f00002', value: 'a lamp' }) }], g)
    case 'state end':
      return p.store.statePatch(p.folder, [{ op: 'end', factId: 'f00001', until: p.sceneId }], g)
  }
}

async function landed(p: P, kind: Kind): Promise<boolean> {
  const st: NovelProjectState = await p.store.projectState(p.folder)
  switch (kind) {
    case 'summary':
      return st.outline.chapters[0].scenes[0].summary === 'Guided.'
    case 'chapter summary':
      return st.outline.chapters[0].summary === 'Guided.'
    case 'entry':
      return existsSync(join(p.folder, 'bible', 'oskar.md'))
    case 'state add':
      return st.state.facts.some((f) => f.id === 'f00002')
    case 'state end':
      return st.state.facts.some((f) => f.id === 'f00001' && f.until === p.sceneId)
  }
}

describe('interleaving with an Editor save of the scene, per item kind', () => {
  for (const kind of KINDS) {
    it(`${kind}: a save started while the guarded call holds the lock lands after it`, async () => {
      const p = await project()
      const mara = (await p.store.createEntry(p.folder, 'Mara', 'character')).id
      await p.store.statePatch(p.folder, [{ op: 'add', fact: fact(mara, p.sceneId) }])
      const base = p.hash()
      const hold = holdGuard(p)
      const call = guarded(p, kind, { file: p.rel, hash: base }, mara)
      await hold.entered
      let saved = false
      const save = p.store.saveFile({ folder: p.folder, path: p.rel, text: 'Editor text.\n', baseHash: base }).then((r) => {
        saved = true
        return r
      })
      await new Promise((r) => setTimeout(r, 30))
      expect(saved).toBe(false)
      expect(readFileSync(p.abs, 'utf8')).toBe('Mara opened the door.\n')
      hold.release()
      const [, s] = await Promise.all([call, save])
      expect(s.ok).toBe(true)
      expect(await landed(p, kind)).toBe(true)
      expect(readFileSync(p.abs, 'utf8')).toBe('Editor text.\n')
    })

    it(`${kind}: a save that wins the lock first makes the guarded call refuse`, async () => {
      const p = await project()
      const mara = (await p.store.createEntry(p.folder, 'Mara', 'character')).id
      await p.store.statePatch(p.folder, [{ op: 'add', fact: fact(mara, p.sceneId) }])
      const base = p.hash()
      const hold = holdSave(p)
      const save = p.store.saveFile({ folder: p.folder, path: p.rel, text: 'Editor text.\n', baseHash: base })
      await hold.entered
      const call = guarded(p, kind, { file: p.rel, hash: base }, mara).then(
        () => null,
        (e) => e
      )
      await new Promise((r) => setTimeout(r, 30))
      hold.release()
      expect((await save).ok).toBe(true)
      expect(await call).toBeInstanceOf(SceneFileChangedError)
      expect(await landed(p, kind)).toBe(false)
    })
  }

  it('a guarded call and deleteScene of the same scene at once do not deadlock', async () => {
    const p = await project()
    const mara = (await p.store.createEntry(p.folder, 'Mara', 'character')).id
    await p.store.statePatch(p.folder, [{ op: 'add', fact: fact(mara, p.sceneId) }])
    const g = p.guard()
    // the second scene, so the first can be deleted
    const results = await Promise.allSettled([
      guarded(p, 'summary', g, mara),
      p.store.deleteScene(p.folder, p.sceneId),
      guarded(p, 'state add', g, mara),
      p.store.saveFile({ folder: p.folder, path: p.rel, text: 'x\n', baseHash: g.hash })
    ])
    expect(results.every((r) => r.status === 'fulfilled' || r.status === 'rejected')).toBe(true)
    expect((await p.store.projectState(p.folder)).outline.chapters[0].scenes.map((s) => s.id)).not.toContain(p.sceneId)
  }, 10_000)
})
