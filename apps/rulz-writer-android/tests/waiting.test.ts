import { describe, expect, it } from 'vitest'
import type { WaitingDraft } from '../src/stores/draftSync'
import {
  canOpenFromCopy,
  copySizeLine,
  deletedBanner,
  draftActions,
  entrySheetLine,
  draftName,
  draftProject,
  entryIdOf,
  forgetLine,
  goneSheet,
  needsComputerLine,
  needsLine,
  needsPanelLine,
  needsTab,
  newThingsHint,
  offlineBanner,
  previewOf,
  reasonOf,
  stateWord,
  summarize,
  THROW_AWAY_QUESTION,
  waitingLine
} from '../src/lib/waiting'

// The words and decisions of the screens for working without the computer (src/lib/waiting.ts): pure functions.

const draft = (over: Partial<WaitingDraft> = {}): WaitingDraft => ({
  key: 'pc1\nfolder\nmanuscript/a.md',
  folder: 'folder',
  path: 'manuscript/a.md',
  project: 'Book',
  name: 'Scene one',
  text: 'Hello',
  savedAt: 1,
  state: 'waiting',
  reason: '',
  canOpen: true,
  ...over
})

describe('waitingLine and needsLine', () => {
  it('counts in words', () => {
    expect(waitingLine(1)).toBe('1 text waits for your computer')
    expect(waitingLine(2)).toBe('2 texts wait for your computer')
    expect(waitingLine(12)).toBe('12 texts wait for your computer')
    expect(needsLine(1)).toBe('1 needs you')
    expect(needsLine(2)).toBe('2 need you')
  })
  it('summarizes the list', () => {
    expect(summarize([])).toEqual({ total: 0, needs: 0 })
    expect(summarize([draft(), draft({ state: 'sending' }), draft({ state: 'needs' }), draft({ state: 'needs' })])).toEqual({ total: 4, needs: 2 })
  })
})

describe('names', () => {
  it('uses the name, or a word for what it is, never the path', () => {
    expect(draftName(draft())).toBe('Scene one')
    expect(draftName(draft({ name: '' }))).toBe('A scene')
    expect(draftName(draft({ name: '   ' }))).toBe('A scene')
    expect(draftName(draft({ name: '', path: 'bible/mara.md' }))).toBe('A story bible entry')
    expect(draftName(draft({ name: '', path: 'Bible/mara.md' }))).toBe('A story bible entry')
    expect(draftName(draft({ name: '', path: 'manuscript/x.md' }))).not.toContain('manuscript')
  })
  it('names the project, or says it is not known', () => {
    expect(draftProject(draft())).toBe('Book')
    expect(draftProject(draft({ project: '' }))).toBe('A project on your computer')
  })
  it('finds the id of an entry from its path', () => {
    expect(entryIdOf('bible/mara-venn.md')).toBe('mara-venn')
    expect(entryIdOf('bible/a.b.md')).toBe('a.b')
    expect(entryIdOf('manuscript/x.md')).toBeNull()
  })
})

describe('previewOf', () => {
  it('keeps a short text as it is, without blank lines before it', () => {
    expect(previewOf('Hello there')).toBe('Hello there')
    expect(previewOf('\n\n  \nHello')).toBe('Hello')
    expect(previewOf('')).toBe('')
  })
  it('cuts a long text and says so', () => {
    const cut = previewOf('a'.repeat(1000), 100)
    expect(cut.length).toBeLessThanOrEqual(101)
    expect(cut.endsWith('…')).toBe(true)
  })
  it('never ends in half of a surrogate pair', () => {
    const text = 'ab' + '😀'.repeat(50)
    for (let max = 1; max < 20; max++) {
      const cut = previewOf(text, max)
      const body = cut.endsWith('…') ? cut.slice(0, -1) : cut
      expect(body).not.toMatch(/[\uD800-\uDBFF]$/)
    }
  })
})

describe('stateWord and reasonOf', () => {
  it('says the state in words', () => {
    expect(stateWord(draft({ state: 'waiting' }))).toBe('Waits for your computer')
    expect(stateWord(draft({ state: 'sending' }))).toBe('Sending now')
    expect(stateWord(draft({ state: 'needs' }))).toBe('Needs you')
  })
  it('gives the reason only for a text that needs the owner', () => {
    expect(reasonOf(draft({ state: 'waiting', reason: 'x' }))).toBe('')
    expect(reasonOf(draft({ state: 'sending', reason: 'x' }))).toBe('')
    expect(reasonOf(draft({ state: 'needs', reason: 'It changed.' }))).toBe('It changed.')
  })
  it('says what to do for a removed scene even when the reason is empty', () => {
    const r = reasonOf(draft({ state: 'needs', why: 'gone', reason: '' }))
    expect(r).toMatch(/trash/)
    expect(reasonOf(draft({ state: 'needs', why: 'gone', path: 'bible/a.md', reason: '' }))).not.toMatch(/trash/)
  })
})

describe('draftActions', () => {
  it('offers all four on a text that needs the owner and can be opened', () => {
    expect(draftActions(draft({ state: 'needs', why: 'changed' }), true)).toEqual({ open: true, retry: true, copy: true, throwAway: true })
  })
  it('offers no Try again without a connection or for a text that does not need the owner', () => {
    expect(draftActions(draft({ state: 'needs', why: 'changed' }), false).retry).toBe(false)
    expect(draftActions(draft({ state: 'waiting' }), true).retry).toBe(false)
  })
  it('offers no Open and no Try again for a text found beside a newer one', () => {
    const a = draftActions(draft({ state: 'needs', canOpen: false, key: 'pc1\nfolder\nmanuscript/a.md\n5' }), true)
    expect(a).toEqual({ open: false, retry: false, copy: true, throwAway: true })
  })
  it('offers no Try again for an old-format text (no computer in its key)', () => {
    const a = draftActions(draft({ state: 'needs', key: 'folder\nmanuscript/a.md' }), true)
    expect(a.retry).toBe(false)
    expect(a.open).toBe(true)
  })
  it('does not offer Open for a scene that was removed, but does for an entry', () => {
    expect(draftActions(draft({ state: 'needs', why: 'gone' }), true).open).toBe(false)
    expect(draftActions(draft({ state: 'needs', why: 'gone', path: 'bible/a.md' }), true).open).toBe(true)
  })
  it('offers neither Open nor Throw away while it is being sent, but still Copy', () => {
    expect(draftActions(draft({ state: 'sending' }), true)).toEqual({ open: false, retry: false, copy: true, throwAway: false })
  })
  it('can always be opened or thrown away while it waits', () => {
    expect(draftActions(draft({ state: 'waiting' }), false)).toEqual({ open: true, retry: false, copy: true, throwAway: true })
  })
})

describe('canOpenFromCopy', () => {
  it('only restricts a list that comes from the copy, once the copies are known', () => {
    expect(canOpenFromCopy({ listFromCopy: false, loaded: true, copies: [], folder: 'a' })).toBe(true)
    expect(canOpenFromCopy({ listFromCopy: true, loaded: false, copies: [], folder: 'a' })).toBe(true)
    expect(canOpenFromCopy({ listFromCopy: true, loaded: true, copies: ['a'], folder: 'a' })).toBe(true)
    expect(canOpenFromCopy({ listFromCopy: true, loaded: true, copies: ['b'], folder: 'a' })).toBe(false)
  })
})

describe('offlineBanner', () => {
  it('shows the offline words while the computer is not reached and the owner chose offline or the project is from the copy', () => {
    expect(offlineBanner('connecting', true, false)).toBe(true)
    expect(offlineBanner('connecting', false, true)).toBe(true)
    expect(offlineBanner('connecting', false, false)).toBe(false)
  })
  it('keeps the own message for a refusal or a version problem, and shows nothing when connected', () => {
    expect(offlineBanner('denied', true, true)).toBe(false)
    expect(offlineBanner('outdated', true, true)).toBe(false)
    expect(offlineBanner('connected', true, true)).toBe(false)
    expect(offlineBanner('idle', true, true)).toBe(false)
  })
})

describe('what needs the computer', () => {
  it('replaces the four tabs only while the project is open from the copy', () => {
    for (const tab of ['guided', 'state', 'check', 'interview'] as const) {
      expect(needsTab(tab, true)).toBe(true)
      expect(needsTab(tab, false)).toBe(false)
    }
    expect(needsTab('write', true)).toBe(false)
    expect(needsTab('bible', true)).toBe(false)
  })
  it('has one sentence for each, ending in a full stop, and none mentions an error', () => {
    for (const k of ['guided', 'state', 'check', 'interview', 'search', 'history'] as const) {
      const line = needsPanelLine(k)
      expect(line.endsWith('.')).toBe(true)
      expect(line.split('. ').length).toBe(1)
      expect(line.toLowerCase()).not.toContain('error')
    }
    for (const k of ['ai', 'outline', 'entries', 'interview', 'model', 'create'] as const) expect(needsComputerLine(k)).toMatch(/needs? your computer\.$/)
  })
  it('says why new projects and adventures are off only without a connection', () => {
    expect(newThingsHint(true)).toBe('')
    expect(newThingsHint(false)).toMatch(/computer/)
  })
})

describe('entrySheetLine', () => {
  it('says why Delete (and Interview for a character) are off, in one sentence', () => {
    expect(entrySheetLine(true)).toBe('Interviews and deleting an entry need your computer.')
    expect(entrySheetLine(false)).toBe('Deleting an entry needs your computer.')
  })
})

describe('copySizeLine', () => {
  it('says "about" and uses KB or MB', () => {
    expect(copySizeLine(null)).toBe('Measuring the size…')
    expect(copySizeLine(0)).toBe('No copies are kept on this phone yet.')
    expect(copySizeLine(500)).toBe('The copies take less than 1 KB on this phone.')
    expect(copySizeLine(340 * 1024)).toBe('The copies take about 340 KB on this phone.')
    expect(copySizeLine(1.5 * 1024 * 1024)).toBe('The copies take about 1.5 MB on this phone.')
    expect(copySizeLine(12.4 * 1024 * 1024)).toBe('The copies take about 12 MB on this phone.')
    expect(copySizeLine(1023 * 1024 + 600)).toBe('The copies take about 1 MB on this phone.')
  })
})

describe('forgetLine', () => {
  it('says nothing extra when no text waits', () => {
    expect(forgetLine(0)).toBe('')
  })
  it('says how many texts have not been sent and that they cannot be after this', () => {
    expect(forgetLine(1)).toMatch(/^1 text /)
    expect(forgetLine(1)).toMatch(/can’t be sent any more/)
    expect(forgetLine(3)).toMatch(/^3 texts /)
    expect(forgetLine(3)).toMatch(/can’t be sent any more/)
  })
})

describe('the sheet for a file that is gone', () => {
  it('is worded for a scene and for an entry', () => {
    const scene = goneSheet(false)
    expect(scene.title).toBe('This scene was removed on your computer')
    expect(scene.keepHelp).toMatch(/trash/)
    expect(scene.makeHelp).toBeNull()
    const entry = goneSheet(true)
    expect(entry.title).toBe('This entry was removed on your computer')
    expect(entry.makeHelp).toMatch(/again/)
  })
  it('asks before a text is thrown away, and says it is gone for good', () => {
    expect(THROW_AWAY_QUESTION).toMatch(/for good/)
  })
  it('words the banner for a removed file by whether text is unsaved', () => {
    const dirtyScene = deletedBanner(false, true)
    expect(dirtyScene.button).toBe('Save now')
    expect(dirtyScene.title).toBe('This scene was removed on your computer')
    const cleanScene = deletedBanner(false, false)
    expect(cleanScene.button).toBeNull()
    expect(cleanScene.text).toMatch(/last one this phone had/)
    expect(deletedBanner(true, true).text).toMatch(/make the entry again/i)
    expect(deletedBanner(true, false).title).toBe('This entry was removed on your computer')
    // The old button could only fail.
    for (const b of [dirtyScene, cleanScene, deletedBanner(true, true), deletedBanner(true, false)]) expect(b.button ?? '').not.toMatch(/load/i)
  })
})
