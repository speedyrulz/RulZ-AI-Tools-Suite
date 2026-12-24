// Writing mode while another program holds a file for a moment: the copy of unsaved edits never counts as missing, a new
// bible entry never replaces one or leaves the project, and a finished version is not reported as a failure.
import { promises as fsp } from 'node:fs'
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, symlinkSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { GuidedSceneResult } from '../src/shared/guided'
import { GUIDED_APPROVE_JOURNAL_MESSAGE } from '../src/shared/guidedScene'
import { cleanDirs, indexOf, project, seedReview, wire, type Project } from './helpers/guidedScene'

afterEach(() => {
  vi.restoreAllMocks()
  cleanDirs()
})

/** The next `times` calls of an fs function on a path that `match` accepts fail with EBUSY. */
function locked(name: 'readFile' | 'readdir' | 'rename' | 'rm', match: (path: string) => boolean, times = 1): { stop: () => void; hits: () => number } {
  const real = fsp[name].bind(fsp) as (...a: unknown[]) => Promise<unknown>
  let left = times
  let hits = 0
  vi.spyOn(fsp, name).mockImplementation((async (...a: unknown[]) => {
    if (match(String(a[0])) && left > 0) {
      left--
      hits++
      throw Object.assign(new Error('EBUSY: injected'), { code: 'EBUSY' })
    }
    return real(...a)
  }) as never)
  return { stop: () => void (left = 0), hits: () => hits }
}

const EDITS = 'My unsaved edits.\n'
const TEXT = 'Mara rowed out at dawn.\n\nThe fog lifted.\n'
/** A copy of unsaved edits that is there. */
const isJournal = (p: string): boolean => p.includes('unsaved') && existsSync(p)
const journals = (p: Project): string[] => {
  const dir = join(p.folder, '.rulz', 'unsaved')
  return existsSync(dir) ? readdirSync(dir) : []
}

/** A project with unsaved edits of scene A, opened again as after a crash. */
async function crashedProject() {
  const p = await project()
  const rel = `manuscript/${p.A.file}`
  const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
  await p.w.novel.journal(p.folder, rel, EDITS, p.hashOf(p.A))
  const novel = wire(p.base).novel
  await novel.openProject(p.folder)
  return { p, rel, v, novel }
}

describe('the copy of unsaved edits', () => {
  it('is still offered when it is locked for a moment', async () => {
    const { rel, p, novel } = await crashedProject()
    locked('readFile', isJournal)
    expect((await novel.readFile(p.folder, rel)).journal?.text).toBe(EDITS)
  })

  it('is not taken as missing while it stays locked: the file is not opened, and is once the lock is gone', async () => {
    const { rel, p, novel } = await crashedProject()
    const lock = locked('readFile', isJournal, Infinity)
    await expect(novel.readFile(p.folder, rel)).rejects.toThrow(/unsaved edits kept for .* could not be read.*try again/)
    lock.stop()
    expect(journals(p)).toHaveLength(1)
    expect((await novel.readFile(p.folder, rel)).journal?.text).toBe(EDITS)
  })

  it('a damaged copy still counts as none', async () => {
    const { rel, p, novel } = await crashedProject()
    writeFileSync(join(p.folder, '.rulz', 'unsaved', journals(p)[0]), '{"text":')
    expect((await novel.readFile(p.folder, rel)).journal).toBeNull()
  })

  it.each([1, Infinity])('refuses guided Approve while locked (%s times), and is kept', async (times) => {
    const { p, v } = await crashedProject()
    const before = readFileSync(p.fileOf(p.A), 'utf8')
    locked('readFile', isJournal, times)
    const r = await p.w.call<GuidedSceneResult>('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: true })
    expect(r.ok).toBe(false)
    expect(readFileSync(p.fileOf(p.A), 'utf8')).toBe(before)
    expect(journals(p)).toHaveLength(1)
  })

  it('refuses Update continuity while it stays locked', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT, { fileBase: p.hashOf(p.A) })
    expect((await p.w.call('guided:approve', { folder: p.folder, sceneId: p.A.id, versionId: v.versionId, textHash: v.textHash, force: false })).ok).toBe(true)
    writeFileSync(p.fileOf(p.A), 'Changed in the Editor.\n')
    await p.w.novel.journal(p.folder, `manuscript/${p.A.file}`, EDITS, p.hashOf(p.A))
    locked('readFile', isJournal, Infinity)
    const r = await p.w.call('guided:updateContinuity', { folder: p.folder, sceneId: p.A.id, approvalId: indexOf(p, p.A.id).approved!.id, fileHash: p.hashOf(p.A) })
    expect(r).toMatchObject({ ok: false, reason: 'conflict', cause: 'journal', message: GUIDED_APPROVE_JOURNAL_MESSAGE })
  })
})

describe('a new bible entry', () => {
  const add = (p: Project) => p.w.novel.createEntry(p.folder, 'Oda', 'character')

  it('never replaces an entry of the same name when the folder is locked for a moment', async () => {
    const p = await project()
    const first = await add(p)
    const file = join(p.folder, 'bible', `${first.id}.md`)
    writeFileSync(file, `${readFileSync(file, 'utf8')}long notes\n`)
    locked('readdir', (x) => x === join(p.folder, 'bible'))
    expect((await add(p)).id).toBe(`${first.id}-2`)
    expect(readFileSync(file, 'utf8')).toContain('long notes')
  })

  it('never replaces an entry the folder list did not show', async () => {
    const p = await project()
    const first = await add(p)
    const real = fsp.readdir.bind(fsp) as (...a: unknown[]) => Promise<unknown>
    let once = true
    vi.spyOn(fsp, 'readdir').mockImplementation((async (...a: unknown[]) => {
      if (once && String(a[0]) === join(p.folder, 'bible')) {
        once = false
        return []
      }
      return real(...a)
    }) as never)
    expect((await add(p)).id).toBe(`${first.id}-2`)
  })

  it('is refused when the bible folder is a link that leads out of the project', async () => {
    const p = await project()
    const outside = join(p.base, 'outside')
    mkdirSync(outside)
    renameSync(join(p.folder, 'bible'), join(p.base, 'old-bible'))
    symlinkSync(outside, join(p.folder, 'bible'), 'junction')
    await expect(add(p)).rejects.toThrow('leads outside the project')
    expect(readdirSync(outside)).toEqual([])
  })
})

describe('a scene file locked for a moment', () => {
  it('does not turn a saved version into an error', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT)
    const lock = locked('rename', (x) => x.endsWith('.part'))
    const r = await p.w.call('guided:saveVersion', { folder: p.folder, sceneId: p.A.id, baseVersionId: v.versionId, text: 'Another take.\n' })
    expect(lock.hits()).toBe(1)
    expect(r.ok, JSON.stringify(r)).toBe(true)
    expect(readdirSync(join(p.sceneDir(p.A.id), 'versions')).filter((n) => n.endsWith('.part'))).toEqual([])
  })

  it('does not stop a remove or setting a damaged record aside', async () => {
    const p = await project()
    const v = await seedReview(p, p.A.id, TEXT)
    const dir = p.sceneDir(p.A.id)
    writeFileSync(join(dir, 'continuity.json'), '{bad')
    const rename = locked('rename', (x) => x.endsWith('continuity.json'))
    const rm = locked('rm', (x) => x.endsWith(`${v.versionId}.md`))
    await p.w.store.scene(p.folder, p.A.id, async (tx) => {
      expect(await tx.setDamagedContinuityAside()).toMatch(/^continuity\.damaged-/)
      await tx.remove(`versions/${v.versionId}.md`)
    })
    expect([rename.hits(), rm.hits()]).toEqual([1, 1])
    expect(existsSync(join(dir, 'continuity.json'))).toBe(false)
    expect(existsSync(join(dir, 'versions', `${v.versionId}.md`))).toBe(false)
  })
})
