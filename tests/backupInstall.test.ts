import { describe, expect, it } from 'vitest'
import {
  answeredHeld,
  batchPlan,
  batchSummary,
  canCheckAgain,
  canStartInstall,
  heldAnswers,
  heldAsks,
  installButtonText,
  installOrder,
  installPlan,
  isTicked,
  restoreList,
  waitingText,
  type HeldAnswers,
  type PlanInput
} from '../src/shared/backupInstall'
import { CATALOG } from '../src/shared/catalog'
import type { BackupInstall, RestoreAppView } from '../src/shared/settingsBackup'
import type { AppView, InstalledInfo, JobState, RequirementStatus } from '../src/shared/types'
import { findHeld } from '../src/shared/versions'

// Pure functions only: nothing here reaches a file, a window or the network.

const info = (more: Partial<InstalledInfo> = {}): InstalledInfo => ({
  dir: 'D:\\x',
  launchPath: 'D:\\x\\a.exe',
  launchArgs: [],
  version: 'v1.0.0',
  method: 'zip',
  managed: true,
  installedAt: '2026-12-01T00:00:00.000Z',
  shortcuts: { desktop: null, startMenu: null },
  components: [],
  needsSetup: false,
  ...more
})
const views = (installed: Record<string, InstalledInfo> = {}, missing: string[] = []): AppView[] =>
  CATALOG.map((app) => ({ app, installed: installed[app.id] ?? null, missing: missing.includes(app.id), job: null }) as unknown as AppView)
const backup = (id: string, more: Partial<BackupInstall> = {}): BackupInstall => ({
  id,
  version: 'v1.0.0',
  managed: true,
  components: [],
  shortcuts: { desktop: false, startMenu: false },
  ...more
})
const input = (installs: BackupInstall[], more: Partial<PlanInput> = {}): PlanInput => ({ installs, unknownInstalls: [], apps: views(), jobs: {}, requirements: [], held: {}, ...more })
const exact = (version: string, onlyHold = false, commitsAfter = false) => ({ found: 'exact' as const, tag: `t-${version}`, version, sha: null, onlyHold, commitsAfter })
const texts = (installs: BackupInstall[], held: HeldAnswers = {}) => installPlan(input(installs, { held })).rows[0].lines.join(' ')

describe('which release a saved version is', () => {
  const offer = (version: string, installed = false, newest = false) => ({ tag: `p-v${version}`, version: `v${version}`, date: null, line: '', installed, newest, direction: 'unknown' as const })
  const find = (saved: string, truncated: boolean) =>
    findHeld({ source: false, saved: { version: saved }, offers: [offer('1.3.0', false, true), offer('1.2.0')], sourceTags: null, prefix: 'p-v', truncated, latest: null, compare: (a, b) => a.localeCompare(b) })

  it('does not say "none" of a list that was not read to its end', () => {
    expect(find('v1.0.0', true)).toEqual({ found: 'unknown' })
    expect(find('v1.0.0', false)).toEqual({ found: 'none' })
    // What was read is the newest end of the list, so a nearest older one found in it is the nearest.
    expect(find('v1.2.5', true)).toMatchObject({ found: 'older', version: 'v1.2.0' })
  })
})

describe('the rows', () => {
  it('are the apps of the list that are not installed here, ticked unless added by hand', () => {
    const plan = installPlan(input([backup('image-organizer'), backup('image-grid', { managed: false }), backup('pose-match')], { apps: views({ 'pose-match': info() }), unknownInstalls: ['old-app'] }))
    expect(plan.rows.map((r) => [r.appId, r.ticked, r.status.word])).toEqual([['image-organizer', true, 'Newest version'], ['image-grid', false, 'Added by hand']])
    expect(plan.rows[1].lines.join(' ')).toContain('added by hand')
    expect(plan.unknown).toEqual(['old-app'])
    expect(plan.notAtSaved).toEqual([])
  })
  it('leave an app that is being installed to that, also one that has its record before its setup', () => {
    const job = { appId: 'pose-match', action: 'install', phase: 'setup', label: '', progress: null } as JobState
    const plan = installPlan(input([backup('pose-match'), backup('image-grid')], { apps: views({ 'pose-match': info({ needsSetup: true }) }), jobs: { 'pose-match': job, 'image-grid': { ...job, phase: 'error' } } }))
    expect(plan.installing.map((a) => a.appId)).toEqual(['pose-match'])
    expect(plan.finishSetup).toEqual([])
    expect(plan.rows.map((r) => r.appId)).toEqual(['image-grid'])
  })
  it('keep an app whose setup is being finished under Finish setup', () => {
    const job = { appId: 'pose-match', action: 'repair', phase: 'setup', label: '', progress: null } as JobState
    const plan = installPlan(input([backup('pose-match')], { apps: views({ 'pose-match': info({ needsSetup: true }) }), jobs: { 'pose-match': job } }))
    expect([plan.finishSetup.map((a) => a.appId), plan.installing]).toEqual([['pose-match'], []])
  })
  it('name the installed apps with an unfinished setup, missing files or another version than the held one', () => {
    const apps = views(
      {
        'pose-match': info({ needsSetup: true }),
        'image-grid': info(),
        'image-preparer': info({ managed: false }),
        'image-organizer': info({ version: 'v2.0.0' }),
        'image-tournament': info({ held: true })
      },
      ['image-grid', 'image-preparer']
    )
    const plan = installPlan(input(['pose-match', 'image-grid', 'image-preparer', 'image-organizer', 'image-tournament'].map((id) => backup(id, { held: true })), { apps }))
    expect(plan.rows).toEqual([])
    expect(plan.finishSetup.map((a) => a.appId)).toEqual(['pose-match'])
    expect(plan.filesMissing.map((a) => [a.appId, a.text.includes('Locate')])).toEqual([['image-grid', false], ['image-preparer', true]])
    // Held and at its version: nothing to say.
    expect(plan.notAtSaved.map((a) => a.appId)).toEqual(['image-organizer'])
    expect(plan.notAtSaved[0].text).toContain('installed at v2.0.0, not held')
  })
  it('say before anything is installed what happens to a held app', () => {
    const held = backup('image-organizer', { held: true })
    expect(heldAsks([held, backup('image-grid')])).toEqual([{ appId: 'image-organizer', version: 'v1.0.0' }])
    const looking = installPlan(input([held])).rows[0]
    expect(looking).toMatchObject({ looking: true, ticked: true })
    expect(canStartInstall({ rows: [looking] }, {})).toBe(false)

    const answers = heldAnswers([{ appId: 'image-organizer', ...exact('v1.0.0') }])
    expect(texts([held], answers)).toBe('Installs the newest version, then v1.0.0, and holds it.')
    expect(texts([held], { 'image-organizer': exact('v1.0.0', true) })).toBe('Installs v1.0.0, the newest version, and holds it.')
    expect(texts([backup('rulz-trainer', { held: true, version: 'a'.repeat(40), label: 'v1.2.0 + 3 commits' })], { 'rulz-trainer': exact('v1.2.0', false, true) })).toContain('The commits after v1.2.0 are not in that release.')
    expect(texts([held], { 'image-organizer': { ...exact('v0.9.0'), found: 'older' } })).toContain('Your held version (v1.0.0) is not available any more. v0.9.0, the nearest older release, is offered instead.')
    for (const [found, words] of [['none', 'was not found'], ['unknown', 'could not be looked up']] as const) {
      const row = installPlan(input([held], { held: { 'image-organizer': { found } } })).rows[0]
      expect(row).toMatchObject({ ticked: false, looking: false })
      expect(row.lines.join(' ')).toContain(`${words}. If you tick it, the newest version is installed and not held.`)
      expect(isTicked(row, { 'image-organizer': true })).toBe(true)
    }
  })
  it('name what must be installed by hand, and a needed app', () => {
    const requirements: RequirementStatus[] = [
      { id: 'dotnet-fx', label: '.NET Framework 4.8', ok: false, detail: '', canInstall: false, helpUrl: '' },
      { id: 'python', label: 'Python 3.10+', ok: false, detail: '', canInstall: true, helpUrl: '' }
    ]
    const lines = (id: string, more: BackupInstall[] = []) => installPlan(input([backup(id), ...more], { requirements })).rows[0].lines.join(' ')
    expect(lines('image-grid')).toContain('.NET Framework 4.8 needs to be installed by hand first.')
    expect(lines('pose-match')).not.toContain('by hand')
    expect(lines('coding-agent')).toContain('which is not installed. Installing this app does not install it.')
    expect(lines('coding-agent', [backup('llm-suite')])).toContain('is installed first.')
  })
})

describe('the batch', () => {
  it('puts an app that others of it need first, and otherwise keeps the order', () => {
    const items = ['image-grid', 'coding-agent', 'pose-match', 'llm-suite'].map((appId) => ({ appId }))
    expect(installOrder(items, views()).map((i) => i.appId)).toEqual(['image-grid', 'llm-suite', 'coding-agent', 'pose-match'])
    expect(installOrder(items.slice(0, 3), views()).map((i) => i.appId)).toEqual(['image-grid', 'coding-agent', 'pose-match'])
  })
  it('takes the saved shortcuts and only parts the catalog has, and says what is left out', () => {
    const installs = [
      backup('training-captioner', { components: ['llama-cpp', 'nope'], shortcuts: { desktop: true, startMenu: false } }),
      backup('image-grid', { managed: false }),
      backup('image-organizer', { held: true }),
      backup('image-tournament', { held: true })
    ]
    const held: HeldAnswers = { 'image-organizer': { found: 'none' }, 'image-tournament': { ...exact('v0.9.0'), found: 'older' } }
    const plan = installPlan(input(installs, { held, unknownInstalls: ['old-app'] }))
    const { items, left } = batchPlan({ plan, picks: {}, installs, apps: views(), held })
    expect(items.map((i) => [i.appId, i.components, i.shortcuts, i.target?.tag ?? null])).toEqual([
      ['training-captioner', ['llama-cpp'], { desktop: true, startMenu: false }, null],
      ['image-tournament', [], { desktop: false, startMenu: false }, 't-v0.9.0']
    ])
    expect(items[1].note).toContain('Installed at v0.9.0 and held.')
    expect(left.map((l) => [l.appId, l.outcome, l.reason])).toEqual([
      ['image-grid', 'leftOut', 'Not ticked. It was found or added by hand.'],
      ['image-organizer', 'leftOut', 'Not ticked. Your held version (v1.0.0) was not found.'],
      ['old-app', 'notInstalled', 'This launcher does not know it.']
    ])
    // Ticked all the same: the newest, without a hold, and it says so.
    const all = batchPlan({ plan, picks: { 'image-organizer': true }, installs, apps: views(), held })
    expect(all.items.find((i) => i.appId === 'image-organizer')).toMatchObject({ target: null, note: expect.stringContaining('not held') })
    expect([installButtonText(0), installButtonText(1), installButtonText(3)]).toEqual(['Install', 'Install 1 app', 'Install 3 apps'])
  })
  it('sums up every app that was not installed, or not at its saved version', () => {
    const r = (appId: string, outcome: 'done' | 'offSaved' | 'notInstalled' | 'setup' | 'leftOut', reason: string | null, tried = true) => ({ appId, name: appId.toUpperCase(), outcome, tried, reason })
    const s = batchSummary([r('a', 'done', null), r('b', 'offSaved', 'Not held'), r('c', 'notInstalled', 'No space.'), r('d', 'setup', 'Failed'), r('e', 'leftOut', 'Not ticked.', false)])
    expect(s.headline).toBe('Installed 2 of 4 apps.')
    expect(s.lines.map((l) => [l.word, l.text])).toEqual([
      ['Not at its saved version', 'B: Not held.'],
      ['Not installed', 'C: No space.'],
      ['Setup not finished', 'D: Failed.'],
      ['Left out', 'E: Not ticked.']
    ])
    // What was there before the batch is named, but not counted as installed by it.
    expect(batchSummary([r('a', 'done', null), r('b', 'offSaved', 'Other version', false), r('c', 'notInstalled', 'Not known', false)]).headline).toBe('Installed 1 of 1 app.')
    expect(batchSummary([]).headline).toBe('Nothing was installed.')
  })
})

describe('beside the restore list', () => {
  const restoreApp = (appId: string, state: RestoreAppView['state'], neverStarted = false) => ({ appId, state, neverStarted }) as RestoreAppView

  it('takes out the apps that are offered for installing, and says how many wait', () => {
    const rows = installPlan(input([backup('image-grid')])).rows
    const list = restoreList([restoreApp('image-grid', 'notInstalled'), restoreApp('pose-match', 'notInstalled'), restoreApp('llm-suite', 'ready')], rows)
    expect([list.apps.map((a) => a.appId), list.waiting]).toEqual([['pose-match', 'llm-suite'], 1])
    expect(waitingText(1)).toBe('The settings of 1 app to install can be restored once it is installed.')
    expect(waitingText(2)).toBe('The settings of 2 apps to install can be restored once they are installed.')
  })
  it('offers Check again for what can change: a running or never started app, or one that is here by now', () => {
    const can = (a: RestoreAppView, installed: Record<string, InstalledInfo> = {}, missing: string[] = []) => canCheckAgain([a], views(installed, missing))
    expect(can(restoreApp('image-grid', 'running'))).toBe(true)
    expect(can(restoreApp('image-grid', 'cantTell'))).toBe(true)
    expect(can(restoreApp('image-grid', 'blocked', true))).toBe(true)
    expect(can(restoreApp('image-grid', 'blocked'))).toBe(false)
    expect(can(restoreApp('image-grid', 'ready'))).toBe(false)
    expect(can(restoreApp('image-grid', 'notInstalled'))).toBe(false)
    expect(can(restoreApp('image-grid', 'notInstalled'), { 'image-grid': info() })).toBe(true)
    expect(can(restoreApp('image-grid', 'notInstalled'), { 'image-grid': info() }, ['image-grid'])).toBe(false)
  })
  it('counts an app the lookup left out as not looked up, so its row does not wait for ever', () => {
    const asks = [{ appId: 'image-grid', version: 'v1.0.0' }, { appId: 'pose-match', version: null }]
    expect(answeredHeld(asks, [{ appId: 'image-grid', found: 'none' }])).toEqual({ 'image-grid': { found: 'none' }, 'pose-match': { found: 'unknown' } })
  })
})
