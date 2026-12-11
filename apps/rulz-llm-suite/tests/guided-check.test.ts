// S4 engine phase 1: Check before approve (docs/guided-writing-design.md 12.6): the Writing consistency check on the
// version text (not the file), stored in index.json `check` with its version and hash; Stop, a bad reply and a refusal
// store nothing; a Fix is a part change that keeps its finding's key ("Fix waiting").
import { readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import type { GuidedSceneIndex, GuidedSceneView } from '../src/shared/guidedScene'
import { GUIDED_DECLINED } from '../src/shared/guidedScenePrompts'
import { findingKey } from '../src/shared/novelChecks'
import { cleanDirs } from './helpers/guidedScene'
import { jobEnd, jobOf, jobsProject, json, seedVersion, type JobsProject } from './helpers/guidedJobs'

afterEach(cleanDirs)

const TEXT = 'Mara rowed out at dawn.\n\nShe was in the lighthouse already.\n'
const indexOf = (p: JobsProject, id: string): GuidedSceneIndex => JSON.parse(readFileSync(join(p.sceneDir(id), 'index.json'), 'utf8')) as GuidedSceneIndex
const view = (p: JobsProject, id: string): Promise<GuidedSceneView> => p.w.call<GuidedSceneView>('guided:scene', p.folder, id)
const finding = { type: 'continuity', quote: 'She was in the lighthouse already.', problem: 'She was rowing a moment ago.', conflictsWith: 'Mara rowed out.', suggestion: 'Have her arrive first.' }
const check = (p: JobsProject, v: { versionId: string; textHash: string }) => p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'check', versionId: v.versionId, textHash: v.textHash })

describe('Check before approve', () => {
  it('checks the version text, not the scene file, and stores the findings with the version and its hash', async () => {
    const p = await jobsProject([json({ findings: [finding, finding] })])
    const v = await seedVersion(p, p.A.id, TEXT)
    writeFileSync(p.fileOf(p.A), 'Only the file says this.\n')
    const end = await jobEnd(p.w, jobOf(await check(p, v)).id)
    expect(end.status, JSON.stringify(end)).toBe('done')
    const sent = JSON.stringify(p.w.script.requests[0].messages)
    expect(sent).toContain('She was in the lighthouse already.')
    expect(sent).not.toContain('Only the file says this.')
    const c = indexOf(p, p.A.id).check!
    expect(c).toMatchObject({ versionId: v.versionId, textHash: v.textHash, modelId: 'm1' })
    expect(c.id).toMatch(/^c-/)
    // duplicates folded; each finding carries the key checks.json dismisses
    expect(c.findings).toHaveLength(1)
    expect(c.findings[0]).toMatchObject({ ...finding, key: findingKey(finding as never) })
    expect(indexOf(p, p.A.id).step).toBe('review')
  })

  it('a stale version id or hash is refused and starts nothing', async () => {
    const p = await jobsProject([])
    const v = await seedVersion(p, p.A.id, TEXT)
    expect(await check(p, { versionId: v.versionId, textHash: 'nope' })).toMatchObject({ ok: false, reason: 'stale' })
    expect(p.w.script.requests).toHaveLength(0)
  })

  it('a bad reply and a refusal store nothing', async () => {
    const p = await jobsProject(['not json', "I'm sorry, but I can't help with that."])
    const v = await seedVersion(p, p.A.id, TEXT)
    const bad = await jobEnd(p.w, jobOf(await check(p, v)).id)
    expect(bad.status).toBe('error')
    const no = await jobEnd(p.w, jobOf(await check(p, v)).id)
    expect(no).toMatchObject({ status: 'error', error: GUIDED_DECLINED.check })
    expect(indexOf(p, p.A.id).check ?? null).toBeNull()
  })

  it('Stop stores nothing', async () => {
    let release: () => void = () => undefined
    const hold = new Promise<void>((r) => (release = r))
    const p = await jobsProject([{ text: json({ findings: [finding] }), hold }])
    const v = await seedVersion(p, p.A.id, TEXT)
    const j = jobOf(await check(p, v))
    await p.w.call('guided:abort', j.id)
    release()
    const end = await jobEnd(p.w, j.id)
    expect(end.status).toBe('stopped')
    expect(indexOf(p, p.A.id).check ?? null).toBeNull()
  })

  it('a Fix is a part change with the suggestion as the note, and the change file keeps the finding key', async () => {
    const p = await jobsProject([json({ findings: [finding] }), 'She reached the lighthouse soon after.'])
    const v = await seedVersion(p, p.A.id, TEXT)
    await jobEnd(p.w, jobOf(await check(p, v)).id)
    const key = indexOf(p, p.A.id).check!.findings[0].key
    const from = TEXT.indexOf(finding.quote)
    const fix = jobOf(
      await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: v.versionId, textHash: v.textHash, scope: 'part', note: finding.suggestion, range: { from, to: from + finding.quote.length }, findingKey: key })
    )
    expect((await jobEnd(p.w, fix.id)).status).toBe('done')
    const vw = await view(p, p.A.id)
    expect(vw.change).toMatchObject({ kind: 'part', note: finding.suggestion, findingKey: key })
    expect(JSON.stringify(p.w.script.requests[1].messages)).toContain(finding.suggestion)
  })

  it('a bad finding key is refused', async () => {
    const p = await jobsProject([])
    const v = await seedVersion(p, p.A.id, TEXT)
    const r = await p.w.call('guided:sceneJob', { folder: p.folder, sceneId: p.A.id, kind: 'change', versionId: v.versionId, textHash: v.textHash, scope: 'part', note: 'x', range: { from: 0, to: 4 }, findingKey: 'x'.repeat(65) }).catch((e) => ({ ok: false, error: String(e) }))
    expect(r).toMatchObject({ ok: false })
  })
})
