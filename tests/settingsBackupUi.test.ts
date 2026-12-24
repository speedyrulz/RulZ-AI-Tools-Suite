import { describe, expect, it } from 'vitest'
import type { RestoreAppView, RestorePreview, RestoreState, SavedApp, UndoView } from '../src/shared/settingsBackup'
import {
  buildChoices,
  canTick,
  changesText,
  dateText,
  defaultPick,
  endSentence,
  failedMessage,
  groupApps,
  included,
  initialPicks,
  isCut,
  keepPicks,
  keepUndoClosed,
  listOnlyText,
  nameList,
  notedLine,
  plural,
  quietLine,
  restoreButtonText,
  restoredLine,
  restoreHeadline,
  rowAria,
  savedAppLine,
  savedHeadline,
  savedLines,
  savedView,
  setClosed,
  setNewerOk,
  setOn,
  shortText,
  stateHelp,
  stateInfo,
  toggleRow,
  undoCanTick,
  undoClosedIds,
  undoCount,
  undoHeadline,
  undoLine,
  undoneLine,
  valueText,
  versionLine,
  type Picks
} from '../src/shared/settingsBackupText'

// Pure functions only: nothing here reaches a file, a window or a clock.

const row = (id: string, over: Partial<RestoreAppView['rows'][number]> = {}): RestoreAppView['rows'][number] => ({
  id,
  label: `Row ${id}`,
  current: '1',
  next: '2',
  mark: 'm',
  ...over
})
const view = (appId: string, state: RestoreState, over: Partial<RestoreAppView> = {}): RestoreAppView => ({
  appId,
  name: appId.toUpperCase(),
  state,
  reason: null,
  neverStarted: false,
  backupVersion: '1.0.0',
  installedVersion: '1.0.0',
  newer: false,
  versionUnknown: false,
  changes: 3,
  rows: [],
  skipped: [],
  ...over
})
const preview = (apps: RestoreAppView[]): RestorePreview => ({ confirmId: 'c1', backupId: 'b1', fileName: 'RulZ settings.json', createdAt: null, launcher: null, apps, installs: [], unknownInstalls: [] })

describe('small text helpers', () => {
  it('plural picks by count', () => {
    expect(plural(1, 'app', 'apps')).toBe('app')
    expect(plural(0, 'app', 'apps')).toBe('apps')
    expect(plural(2, 'app', 'apps')).toBe('apps')
  })
  it('endSentence adds one full stop and no more', () => {
    expect(endSentence('It is closed')).toBe('It is closed.')
    expect(endSentence('Done.')).toBe('Done.')
    expect(endSentence('Really?')).toBe('Really?')
    expect(endSentence('  ')).toBe('')
  })
  it('shortText puts text on one line and cuts a long one', () => {
    expect(shortText('a\n  b\tc')).toBe('a b c')
    const cut = shortText('x'.repeat(200), 20)
    expect(cut.length).toBe(20)
    expect(cut.endsWith('…')).toBe(true)
  })
  it('nameList joins names and counts the rest', () => {
    expect(nameList([])).toBe('none')
    expect(nameList(['A'])).toBe('A')
    expect(nameList(['A', 'B'])).toBe('A and B')
    expect(nameList(['A', 'B', 'C'])).toBe('A, B and C')
    expect(nameList(['1', '2', '3', '4', '5'], 3)).toBe('1, 2 and 3 more')
  })
  it('dateText never shows Invalid Date', () => {
    expect(dateText(null)).toBe('an unknown date')
    expect(dateText('not a date')).toBe('an unknown date')
    expect(dateText('2026-12-15T10:20:00Z', 'en-US')).toContain('2026')
  })
  it('isCut says when a value is not shown whole, also when only its line breaks are gone', () => {
    expect(isCut('127.0.0.1:8080')).toBe(false)
    expect(isCut('')).toBe(false)
    expect(isCut('x'.repeat(90))).toBe(false)
    expect(isCut('x'.repeat(91))).toBe(true)
    expect(isCut('one\ntwo')).toBe(true)
  })

  it('valueText shows an empty value in words', () => {
    expect(valueText('')).toBe('(empty)')
    expect(valueText('  ')).toBe('(empty)')
    expect(valueText('127.0.0.1:8080')).toBe('127.0.0.1:8080')
  })
})

describe('saving', () => {
  const app = (over: Partial<SavedApp> = {}): SavedApp => ({ appId: 'a', name: 'App A', fields: 5, leftOut: [], problem: null, ...over })
  it('counts only apps that were saved', () => {
    const apps = [app(), app({ appId: 'b', problem: 'It was never started' }), app({ appId: 'c', fields: 0 })]
    expect(savedHeadline(apps)).toBe('Saved the settings of 1 app.')
    expect(savedHeadline([app(), app({ appId: 'b' })])).toBe('Saved the settings of 2 apps.')
    expect(savedHeadline([])).toBe('No settings could be saved.')
  })
  it('gives one plain line only to an app with a problem or left-out values', () => {
    expect(savedAppLine(app())).toBeNull()
    expect(savedAppLine(app({ problem: 'Its file is damaged' }))).toBe('App A: nothing saved. Its file is damaged.')
    expect(savedAppLine(app({ leftOut: ['Server address'] }))).toBe('App A: saved, but left out Server address. It could not be saved safely.')
    expect(savedAppLine(app({ leftOut: ['A', 'B'] }))).toContain('They could not')
    expect(savedAppLine(app({ fields: 0 }))).toContain('Start the app once')
  })
  it('lists the problem apps with a tone', () => {
    const lines = savedLines([app(), app({ appId: 'b', problem: 'x' }), app({ appId: 'c', leftOut: ['Y'] })])
    expect(lines.map((l) => [l.appId, l.tone])).toEqual([
      ['b', 'danger'],
      ['c', 'warn']
    ])
  })
  it('says how many installed apps were noted, for none, one and many', () => {
    expect(savedHeadline([app()], 14)).toBe('Saved the settings of 1 app.')
    expect(notedLine([app()], 0)).toBeNull()
    expect(notedLine([app()], 1)).toBe('Also noted: 1 installed app.')
    expect(notedLine([app()], 14)).toBe('Also noted: 14 installed apps.')
  })
  it('does not read as a failure when only the list was saved, and says it once', () => {
    const none = [app({ fields: 0, problem: 'It was never started' })]
    expect(savedHeadline(none, 0)).toBe('No settings could be saved.')
    expect(savedHeadline(none, 1)).toBe('Noted your installed app. No settings were saved.')
    expect(savedHeadline([], 14)).toBe('Noted your 14 installed apps. No settings were saved.')
    expect(notedLine(none, 14)).toBeNull()
    expect(savedView({ ok: true, file: 'f', apps: [app()], installs: 14 }).noted).toBe('Also noted: 14 installed apps.')
  })
  it('tells a backup with only the list from any other', () => {
    const one = { id: 'a', version: null, managed: true, components: [], shortcuts: { desktop: false, startMenu: false } }
    expect(listOnlyText(preview([]))).toBeNull()
    expect(listOnlyText({ apps: [view('a', 'ready')], installs: [one] })).toBeNull()
    expect(listOnlyText({ apps: [], installs: [one] })).toContain('holds no settings, only a list of 1 installed app.')
  })
  it('says nothing when the owner only closed the file window', () => {
    expect(failedMessage({ ok: false, cancelled: true, message: 'Cancelled' })).toBeNull()
    expect(failedMessage({ ok: false, cancelled: false, message: 'The folder is read only' })).toBe('The folder is read only.')
    expect(failedMessage({ ok: false, cancelled: false, message: '' })).toBe('It did not work.')
  })
})

describe('states', () => {
  it('every state has an icon tone and a word', () => {
    const states: RestoreState[] = ['ready', 'running', 'cantTell', 'notInstalled', 'unknownApp', 'blocked', 'same']
    for (const s of states) expect(stateInfo(s).word.length).toBeGreaterThan(2)
    expect(stateInfo('ready').tone).toBe('ok')
    expect(stateInfo('blocked').tone).toBe('danger')
    expect(stateInfo('running').tone).toBe('warn')
  })
  it('tells what to do about a stop', () => {
    expect(stateHelp({ state: 'running', reason: null })).toContain('Check again')
    expect(stateHelp({ state: 'cantTell', reason: null })).toContain('tick the box')
    expect(stateHelp({ state: 'blocked', reason: 'Its file is a link' })).toBe('Its file is a link.')
    expect(stateHelp({ state: 'ready', reason: null })).toBeNull()
  })
  it('changes and versions read in plain words', () => {
    expect(changesText({ changes: 0, rows: [] })).toBe('No settings change')
    expect(changesText({ changes: 0, rows: [row('r')] })).toBe('No settings change without a question')
    expect(changesText({ changes: 1, rows: [] })).toBe('1 setting changes')
    expect(changesText({ changes: 4, rows: [] })).toBe('4 settings change')
    expect(versionLine(view('a', 'ready'))).toBeNull()
    expect(versionLine(view('a', 'ready', { newer: true, backupVersion: '2.0.0' }))).toContain('newer version (2.0.0)')
    expect(versionLine(view('a', 'ready', { versionUnknown: true }))).toContain("can't be compared")
  })
  it('a confirm row reads with both values for a screen reader', () => {
    expect(rowAria(row('r', { label: 'Port', current: '8000', next: '' }))).toBe('Port: now 8000, would become (empty)')
  })
})

describe('what may be ticked', () => {
  it('only ready apps start ticked, never a newer one, never a row', () => {
    const p = preview([
      view('a', 'ready'),
      view('b', 'running'),
      view('c', 'cantTell'),
      view('d', 'ready', { newer: true }),
      view('e', 'blocked'),
      view('f', 'ready', { rows: [row('r1')] })
    ])
    const picks = initialPicks(p)
    expect(Object.fromEntries(Object.entries(picks).map(([k, v]) => [k, v.on]))).toEqual({ a: true, b: false, c: false, d: false, e: false, f: true })
    expect(picks.f.rows).toEqual([])
  })
  it('a running, blocked or left-out app can never be ticked', () => {
    for (const s of ['running', 'blocked', 'same', 'notInstalled', 'unknownApp'] as RestoreState[]) {
      const v = view('a', s)
      const pick = { on: true, rows: [], closed: true, newerOk: true }
      expect(canTick(v, pick)).toBe(false)
      expect(setOn(v, pick, true).on).toBe(false)
      expect(included(v, pick)).toBe(false)
    }
  })
  it('a "cannot tell" app needs its own "I closed it"', () => {
    const v = view('a', 'cantTell')
    const start = defaultPick(v)
    expect(setOn(v, start, true).on).toBe(false)
    const closed = setClosed(v, start, true)
    expect(closed).toMatchObject({ closed: true, on: true })
    expect(setClosed(v, closed, false)).toMatchObject({ closed: false, on: false })
  })
  it('a newer backup needs "Restore anyway", and taking it back unticks the app', () => {
    const v = view('a', 'ready', { newer: true })
    const start = defaultPick(v)
    expect(setOn(v, start, true).on).toBe(false)
    const ok = setNewerOk(v, start, true)
    expect(ok).toMatchObject({ newerOk: true, on: true })
    expect(setNewerOk(v, ok, false)).toMatchObject({ newerOk: false, on: false })
  })
  it('a newer "cannot tell" app needs both ticks', () => {
    const v = view('a', 'cantTell', { newer: true })
    let pick = defaultPick(v)
    pick = setClosed(v, pick, true)
    expect(pick.on).toBe(false)
    pick = setNewerOk(v, pick, true)
    expect(pick.on).toBe(true)
  })
  it('rows toggle on and off without duplicates', () => {
    let pick = defaultPick(view('a', 'ready'))
    pick = toggleRow(toggleRow(pick, 'r1', true), 'r1', true)
    expect(pick.rows).toEqual(['r1'])
    pick = toggleRow(pick, 'r1', false)
    expect(pick.rows).toEqual([])
  })
})

describe('what is sent', () => {
  const p = preview([
    view('a', 'ready', { rows: [row('r1'), row('r2')] }),
    view('b', 'cantTell', { rows: [row('r3')] }),
    view('c', 'ready', { newer: true }),
    view('d', 'running'),
    view('e', 'same')
  ])
  it('sends the ready apps with no row ticked', () => {
    expect(buildChoices(p, initialPicks(p))).toEqual([{ appId: 'a', rows: [], newerOk: false, closedByOwner: false }])
  })
  it('sends only the ticked rows of a ticked app, in the order of the page', () => {
    const picks = initialPicks(p)
    picks.a = toggleRow(toggleRow(picks.a, 'r2', true), 'r1', true)
    expect(buildChoices(p, picks)[0].rows).toEqual(['r1', 'r2'])
  })
  it('drops the rows of an app that is not ticked and rows that do not exist', () => {
    const picks = initialPicks(p)
    picks.a = { ...toggleRow(picks.a, 'r1', true), on: false }
    expect(buildChoices(p, picks)).toEqual([])
    picks.a = { ...picks.a, on: true, rows: ['r1', 'nope'] }
    expect(buildChoices(p, picks)[0].rows).toEqual(['r1'])
  })
  it('sends the owner\'s own yes for a "cannot tell" app and for a newer one', () => {
    let picks = initialPicks(p)
    picks.b = setClosed(p.apps[1], picks.b, true)
    picks.c = setNewerOk(p.apps[2], picks.c, true)
    expect(buildChoices(p, picks)).toEqual([
      { appId: 'a', rows: [], newerOk: false, closedByOwner: false },
      { appId: 'b', rows: [], newerOk: false, closedByOwner: true },
      { appId: 'c', rows: [], newerOk: true, closedByOwner: false }
    ])
  })
  it('never sends a running or left-out app, even if its pick says on', () => {
    const picks: Picks = { ...initialPicks(p), d: { on: true, rows: [], closed: true, newerOk: true }, e: { on: true, rows: [], closed: true, newerOk: true } }
    expect(buildChoices(p, picks).map((c) => c.appId)).toEqual(['a'])
  })
  it('a pick that is missing sends nothing for that app', () => {
    expect(buildChoices(p, {})).toEqual([])
  })
  it('the button names the count', () => {
    expect(restoreButtonText(0)).toBe('Restore')
    expect(restoreButtonText(1)).toBe('Restore 1 app')
    expect(restoreButtonText(3)).toBe('Restore 3 apps')
  })
})

describe('Check again keeps the ticks', () => {
  it('keeps an unticked ready app unticked and a ticked row ticked', () => {
    const before = preview([view('a', 'ready', { rows: [row('r1'), row('r2')] }), view('b', 'ready'), view('c', 'running')])
    let picks = initialPicks(before)
    picks.a = toggleRow(picks.a, 'r2', true)
    picks.b = setOn(before.apps[1], picks.b, false)
    const after = preview([view('a', 'ready', { rows: [row('r1'), row('r2')] }), view('b', 'ready'), view('c', 'running')])
    picks = keepPicks(before, picks, after)
    expect(picks.a).toMatchObject({ on: true, rows: ['r2'] })
    expect(picks.b.on).toBe(false)
    expect(picks.c.on).toBe(false)
  })
  it('a row that says something else now needs a new tick', () => {
    const before = preview([view('a', 'ready', { rows: [row('r1'), row('r2')] })])
    let picks = initialPicks(before)
    for (const id of ['r1', 'r2']) picks = { a: toggleRow(picks.a, id, true) }
    const after = preview([view('a', 'ready', { rows: [{ ...row('r1'), current: 'changed meanwhile' }, row('r2')] })])
    expect(keepPicks(before, picks, after).a.rows).toEqual(['r2'])
    // Also when the part that changed is not shown.
    const hidden = preview([view('a', 'ready', { rows: [row('r1'), { ...row('r2'), mark: 'another' }] })])
    expect(keepPicks(before, picks, hidden).a.rows).toEqual(['r1'])
  })
  it('"I closed it" is only kept in the same list, not in a new one made hours later', () => {
    const before = { ...preview([view('x', 'cantTell')]), confirmId: 'one' }
    const picks: Picks = { x: { on: true, rows: [], closed: true, newerOk: false } }
    expect(keepPicks(before, picks, { ...before }).x).toMatchObject({ on: true, closed: true })
    expect(keepPicks(before, picks, { ...before, confirmId: 'two' }).x).toMatchObject({ on: false, closed: false })
  })
  it('an app that was running and is closed now starts ticked', () => {
    const before = preview([view('c', 'running')])
    const after = preview([view('c', 'ready')])
    expect(keepPicks(before, initialPicks(before), after).c.on).toBe(true)
  })
  it('an app that is running now loses its tick', () => {
    const before = preview([view('a', 'ready')])
    const after = preview([view('a', 'running')])
    expect(keepPicks(before, initialPicks(before), after).a.on).toBe(false)
  })
  it('keeps "I closed it" and its tick while the app is still unsure', () => {
    const before = preview([view('a', 'cantTell')])
    const picks = { a: setClosed(before.apps[0], defaultPick(before.apps[0]), true) }
    expect(keepPicks(before, picks, preview([view('a', 'cantTell')])).a).toMatchObject({ closed: true, on: true })
  })
  it('drops "I closed it" once the app can be told, and rows that are gone', () => {
    const before = preview([view('a', 'cantTell', { rows: [row('r1')] })])
    let picks: Picks = { a: setClosed(before.apps[0], defaultPick(before.apps[0]), true) }
    picks = { a: toggleRow(picks.a, 'r1', true) }
    const after = preview([view('a', 'ready', { rows: [row('r9')] })])
    const kept = keepPicks(before, picks, after).a
    expect(kept.closed).toBe(false)
    expect(kept.rows).toEqual([])
    expect(kept.on).toBe(true)
  })
  it('keeps "Restore anyway" only while the backup is still newer', () => {
    const before = preview([view('a', 'ready', { newer: true })])
    const picks = { a: setNewerOk(before.apps[0], defaultPick(before.apps[0]), true) }
    expect(keepPicks(before, picks, preview([view('a', 'ready', { newer: true })])).a).toMatchObject({ newerOk: true, on: true })
    expect(keepPicks(before, picks, preview([view('a', 'ready')])).a.newerOk).toBe(false)
  })
  it('a new app gets the default and a gone app is forgotten', () => {
    const before = preview([view('a', 'ready')])
    const after = preview([view('z', 'ready')])
    const kept = keepPicks(before, initialPicks(before), after)
    expect(Object.keys(kept)).toEqual(['z'])
    expect(kept.z.on).toBe(true)
  })
})

describe('grouping', () => {
  it('puts the quiet states together at the end, one line each', () => {
    const g = groupApps(preview([view('s1', 'same'), view('r', 'running'), view('n1', 'notInstalled'), view('a', 'ready'), view('s2', 'same'), view('u', 'unknownApp'), view('b', 'blocked'), view('c', 'cantTell')]))
    expect(g.main.map((v) => v.appId)).toEqual(['a', 'c', 'r', 'b'])
    expect(g.quiet.map((q) => [q.kind, q.names])).toEqual([
      ['same', ['S1', 'S2']],
      ['notInstalled', ['N1']],
      ['unknownApp', ['U']]
    ])
    expect(quietLine('same', ['S1', 'S2'])).toBe('Already set like this, nothing to do: S1 and S2.')
    expect(quietLine('notInstalled', ['N1'])).toBe('Not installed, so skipped: N1.')
    expect(quietLine('unknownApp', ['U'])).toBe('Not known to this launcher, so skipped: U.')
  })
  it('leaves out a quiet group with no app', () => {
    expect(groupApps(preview([view('a', 'ready')])).quiet).toEqual([])
  })
  it('keeps the file order inside one state', () => {
    expect(groupApps(preview([view('b', 'ready'), view('a', 'ready')])).main.map((v) => v.appId)).toEqual(['b', 'a'])
  })
})

describe('results', () => {
  it('counts the apps that worked', () => {
    expect(restoreHeadline({ error: null, apps: [] })).toBe('Nothing was restored.')
    expect(
      restoreHeadline({
        error: null,
        apps: [
          { appId: 'a', name: 'A', ok: true, changed: 2, message: null },
          { appId: 'b', name: 'B', ok: false, changed: 0, message: 'Its file is a link' }
        ]
      })
    ).toBe('Restored 1 of 2 apps.')
    expect(restoreHeadline({ error: 'An install is running', apps: [] })).toBe('An install is running.')
  })
  it('gives each app a word and a plain line', () => {
    expect(restoredLine({ appId: 'a', name: 'A', ok: true, changed: 1, message: null })).toEqual({ tone: 'ok', word: 'Done', text: 'A: 1 setting restored.' })
    expect(restoredLine({ appId: 'a', name: 'A', ok: true, changed: 2, message: 'One folder was missing' })).toMatchObject({
      tone: 'warn',
      text: 'A: 2 settings restored. One folder was missing.'
    })
    expect(restoredLine({ appId: 'a', name: 'A', ok: false, changed: 0, message: 'It is running' })).toMatchObject({
      tone: 'danger',
      word: 'Not restored',
      text: 'A: nothing was changed. It is running.'
    })
    expect(restoredLine({ appId: 'a', name: 'A', ok: false, changed: 0, message: null }).text).toContain('No reason was given.')
    // One of its files was written and another failed: "Not restored" would be wrong.
    expect(restoredLine({ appId: 'a', name: 'A', ok: false, changed: 3, message: 'One file failed' })).toMatchObject({ word: 'Only partly restored', text: 'A: 3 settings restored, then it stopped. One file failed.' })
  })
})

describe('undo', () => {
  const undo: UndoView = {
    confirmId: 'u1',
    restoredAt: '2026-12-15T10:20:00Z',
    apps: [
      { appId: 'a', name: 'App A', state: 'ready', reason: null, changes: 2 },
      { appId: 'b', name: 'App B', state: 'cantTell', reason: null, changes: 1 },
      { appId: 'c', name: 'App C', state: 'running', reason: null, changes: 4 }
    ]
  }
  it('names the apps of the last restore', () => {
    expect(undoLine(undo)).toMatch(/^Restored .*2026.*: App A, App B and App C\.$/)
  })
  it('only a closed app can be undone, and a "cannot tell" one after its own tick', () => {
    expect(undoCanTick(undo.apps[0], false)).toBe(true)
    expect(undoCanTick(undo.apps[1], false)).toBe(false)
    expect(undoCanTick(undo.apps[1], true)).toBe(true)
    expect(undoCanTick(undo.apps[2], true)).toBe(false)
    expect(undoCount(undo, {})).toBe(1)
    expect(undoCount(undo, { b: true, c: true })).toBe(2)
  })
  it('sends the owner\'s yes only for apps that need it', () => {
    expect(undoClosedIds(undo, { a: true, b: true, c: true })).toEqual(['b'])
    expect(undoClosedIds(undo, {})).toEqual([])
  })
  it('keeps "I closed it" after a new look only where it still applies', () => {
    const after: UndoView = { ...undo, apps: [{ ...undo.apps[0] }, { ...undo.apps[1] }, { ...undo.apps[2], state: 'cantTell' }] }
    expect(keepUndoClosed(after, { a: true, b: true })).toEqual({ b: true })
    expect(keepUndoClosed({ ...undo, apps: [{ ...undo.apps[1], state: 'ready' }] }, { b: true })).toEqual({})
  })
  it('says what was kept because it changed since the restore', () => {
    expect(undoneLine({ appId: 'a', name: 'A', ok: true, changed: 2, message: null, kept: [] })).toEqual({ tone: 'ok', word: 'Done', text: 'A: 2 settings put back.' })
    const line = undoneLine({ appId: 'a', name: 'A', ok: true, changed: 1, message: null, kept: ['Port', 'Theme'] })
    expect(line.tone).toBe('warn')
    expect(line.text).toBe('A: 1 setting put back. Kept as you have them now: Port and Theme.')
    expect(undoneLine({ appId: 'a', name: 'A', ok: false, changed: 0, message: 'It is running', kept: [] }).tone).toBe('danger')
    expect(undoneLine({ appId: 'a', name: 'A', ok: false, changed: 2, message: 'One file failed', kept: [] })).toMatchObject({ word: 'Only partly undone', text: 'A: 2 settings put back, then it stopped. One file failed.' })
  })
  it('counts the apps that were undone', () => {
    expect(undoHeadline({ error: null, apps: [{ appId: 'a', name: 'A', ok: true, changed: 1, message: null, kept: [] }] })).toBe('Undone for 1 of 1 app.')
    expect(undoHeadline({ error: 'The record is gone', apps: [] })).toBe('The record is gone.')
  })
})
