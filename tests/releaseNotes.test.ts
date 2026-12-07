import { describe, expect, it } from 'vitest'
import { compareVersions } from '../src/main/github'
import { cleanMore, cleanNotes, firstNoteLine, moreFromTags, notesForInstalled, pickReleaseNotes, stripMarkdown, trimNotes } from '../src/shared/releaseNotes'

const P = 'rulz-trainer-v'
const rel = (v: string, notes = `Notes of ${v}`): { tag: string; notes: string } => ({ tag: `${P}${v}`, notes })

describe('trimNotes', () => {
  it('keeps at most the first five non-empty lines', () => {
    const body = '\r\n\r\none\r\n\r\ntwo\r\n   \r\nthree\r\nfour\r\nfive\r\nsix\r\nseven'
    expect(trimNotes(body)).toBe('one\ntwo\nthree\nfour\nfive')
  })
  it('does not count headings among the five lines, so a bullet after "## Changes" is kept', () => {
    const body = '## Changes\n\n- Batch runs over the API\n- two\n- three\n- four\n- five\n- six'
    expect(trimNotes(body)).toBe('## Changes\n- Batch runs over the API\n- two\n- three\n- four\n- five')
    expect(trimNotes('# a\n## b\n### c\n- x')).toBe('# a\n## b\n- x')
  })
  it('keeps at most 400 characters', () => {
    expect(trimNotes('x'.repeat(1000))).toHaveLength(400)
    expect(trimNotes(Array.from({ length: 5 }, () => 'y'.repeat(100)).join('\n'))).toHaveLength(400)
  })
  it('turns a missing or empty body into nothing', () => {
    expect(trimNotes(undefined)).toBe('')
    expect(trimNotes(null)).toBe('')
    expect(trimNotes('')).toBe('')
    expect(trimNotes('  \n \r\n')).toBe('')
    expect(trimNotes(42)).toBe('')
  })
})

describe('stripMarkdown', () => {
  it('removes headings, list marks, quotes and task boxes', () => {
    expect(stripMarkdown('## What changed')).toBe('What changed')
    expect(stripMarkdown('- Faster loading')).toBe('Faster loading')
    expect(stripMarkdown('  * Faster loading')).toBe('Faster loading')
    expect(stripMarkdown('12. Faster loading')).toBe('Faster loading')
    expect(stripMarkdown('> Note: be careful')).toBe('Note: be careful')
    expect(stripMarkdown('- [x] Done thing')).toBe('Done thing')
  })
  it('removes bold, italics, strike and code marks but keeps snake_case', () => {
    expect(stripMarkdown('**Fixed** the `lora_rank` bug in *two* places')).toBe('Fixed the lora_rank bug in two places')
    expect(stripMarkdown('__Bold__ and ~~gone~~ and _soft_')).toBe('Bold and gone and soft')
    expect(stripMarkdown('uses my_var_name here')).toBe('uses my_var_name here')
  })
  it('keeps the text of links and drops images', () => {
    expect(stripMarkdown('See [the guide](https://example.com/a_b) now')).toBe('See the guide now')
    expect(stripMarkdown('![shot](https://example.com/a.png) Look')).toBe('Look')
    expect(stripMarkdown('[![badge](https://x/y.svg)](https://x)')).toBe('')
    expect(stripMarkdown('<img src="a.png"> Hello <b>there</b>')).toBe('Hello there')
  })
})

describe('firstNoteLine', () => {
  it('takes the first line with words in it', () => {
    expect(firstNoteLine('\n\n## Highlights\n- one')).toBe('one')
    expect(firstNoteLine('## Changes\n\n- Batch runs over the API with **new** limits')).toBe('Batch runs over the API with new limits')
    // A heading is used only when nothing else says anything.
    expect(firstNoteLine('## Changes\n---')).toBe('Changes')
    expect(firstNoteLine('---\n![x](y.png)\n```\nReal line')).toBe('Real line')
  })
  it('is empty without notes', () => {
    expect(firstNoteLine('')).toBe('')
    expect(firstNoteLine(undefined)).toBe('')
    expect(firstNoteLine('---\n***')).toBe('')
  })
})

describe('pickReleaseNotes', () => {
  const found = ['4.71.0', '4.70.0', '4.69.1', '4.69.0', '4.68.0', '4.67.0'].map((v) => rel(v))

  it('lists the releases after the installed one, newest first', () => {
    const r = pickReleaseNotes(found, P, 'v4.69.0', `${P}4.71.0`, compareVersions)
    expect(r.notes.map((n) => n.version)).toEqual(['v4.71.0', 'v4.70.0', 'v4.69.1'])
    expect(r.notes[0].line).toBe('Notes of 4.71.0')
    expect(r.more).toBe(0)
  })

  it('lists two releases when two are behind', () => {
    const r = pickReleaseNotes(found, P, 'v4.70.0', `${P}4.71.0`, compareVersions)
    expect(r.notes.map((n) => n.version)).toEqual(['v4.71.0'])
    const r2 = pickReleaseNotes(found, P, 'v4.69.1', `${P}4.71.0`, compareVersions)
    expect(r2.notes.map((n) => n.version)).toEqual(['v4.71.0', 'v4.70.0'])
  })

  it('caps at five and counts the rest (7 behind: 5 and 2 more)', () => {
    const many = Array.from({ length: 10 }, (_, i) => rel(`4.${80 - i}.0`))
    const r = pickReleaseNotes(many, P, 'v4.73.0', `${P}4.80.0`, compareVersions)
    expect(r.notes.map((n) => n.version)).toEqual(['v4.80.0', 'v4.79.0', 'v4.78.0', 'v4.77.0', 'v4.76.0'])
    expect(r.more).toBe(2)
  })

  it("lists what was found when the installed version's release is older than the pages read", () => {
    const r = pickReleaseNotes(found, P, 'v3.0.0', `${P}4.71.0`, compareVersions)
    expect(r.notes).toHaveLength(5)
    expect(r.more).toBe(1)
  })

  it('orders by version, not by the order GitHub listed them, and sorts 4.10 after 4.9', () => {
    const listed = [rel('4.9.0'), rel('4.10.0'), rel('4.8.0')]
    const r = pickReleaseNotes(listed, P, 'v4.7.0', `${P}4.10.0`, compareVersions)
    expect(r.notes.map((n) => n.version)).toEqual(['v4.10.0', 'v4.9.0', 'v4.8.0'])
  })

  it("ignores other apps' releases and ones newer than the newest usable one", () => {
    const mixed = [{ tag: 'llm-suite-v9.0.0', notes: 'other' }, { tag: 'v9.9.9', notes: 'launcher' }, rel('4.72.0'), ...found]
    const r = pickReleaseNotes(mixed, P, 'v4.70.0', `${P}4.71.0`, compareVersions)
    expect(r.notes.map((n) => n.version)).toEqual(['v4.71.0'])
  })

  it('keeps a release with empty notes as a version-only line', () => {
    const r = pickReleaseNotes([rel('4.71.0'), rel('4.70.0', '')], P, 'v4.69.0', `${P}4.71.0`, compareVersions)
    expect(r.notes).toEqual([
      { version: 'v4.71.0', line: 'Notes of 4.71.0' },
      { version: 'v4.70.0', line: '' }
    ])
  })

  it('has no notes at all when every release is empty', () => {
    const r = pickReleaseNotes([rel('4.71.0', ''), rel('4.70.0', '---')], P, 'v4.69.0', `${P}4.71.0`, compareVersions)
    expect(r).toEqual({ notes: [], more: 0 })
    expect(pickReleaseNotes([{ tag: `${P}4.71.0` }], P, 'v4.69.0', `${P}4.71.0`, compareVersions).notes).toEqual([])
  })

  it('lists only the newest when the installed version is not known', () => {
    expect(pickReleaseNotes(found, P, null, `${P}4.71.0`, compareVersions).notes.map((n) => n.version)).toEqual(['v4.71.0'])
    expect(pickReleaseNotes(found, P, 'Installed', `${P}4.71.0`, compareVersions).notes.map((n) => n.version)).toEqual(['v4.71.0'])
  })

  it('does not take a git commit for a version, even one that starts with a digit', () => {
    const sha = '9abc1234def5678901234567890123456789abcd'
    expect(pickReleaseNotes(found, P, sha, `${P}4.71.0`, compareVersions).notes.map((n) => n.version)).toEqual(['v4.71.0'])
    expect(pickReleaseNotes(found, P, '9abc123', `${P}4.71.0`, compareVersions).notes).toHaveLength(1)
    expect(pickReleaseNotes(found, P, 'v4.69.0', `${P}4.71.0`, compareVersions).notes).toHaveLength(3)
  })

  it('has no block only when none of the releases between has a line (six between, only the sixth has notes)', () => {
    const six = ['4.76.0', '4.75.0', '4.74.0', '4.73.0', '4.72.0'].map((v) => rel(v, '')).concat(rel('4.71.0', '- the one note'))
    const r = pickReleaseNotes(six, P, 'v4.70.0', `${P}4.76.0`, compareVersions)
    expect(r.notes).toHaveLength(5)
    expect(r.notes.every((n) => n.line === '')).toBe(true)
    expect(r.more).toBe(1)
    const none = six.map((x) => ({ ...x, notes: '' }))
    expect(pickReleaseNotes(none, P, 'v4.70.0', `${P}4.76.0`, compareVersions)).toEqual({ notes: [], more: 0 })
  })

  it('lists the same tag once', () => {
    const r = pickReleaseNotes([rel('4.71.0'), rel('4.71.0')], P, 'v4.70.0', `${P}4.71.0`, compareVersions)
    expect(r.notes).toHaveLength(1)
  })
})

describe('cleaning saved notes', () => {
  it('keeps well-formed lines, at most five', () => {
    const six = Array.from({ length: 6 }, (_, i) => ({ version: `v${i}`, line: 'x' }))
    expect(cleanNotes(six)).toHaveLength(5)
    expect(cleanNotes([{ version: 'v1', line: 'ok' }, { version: 3 }, null, 'text'])).toEqual([{ version: 'v1', line: 'ok' }])
  })
  it('drops anything else', () => {
    expect(cleanNotes(undefined)).toBeUndefined()
    expect(cleanNotes('x')).toBeUndefined()
    expect(cleanNotes([])).toBeUndefined()
    expect(cleanMore(3)).toBe(3)
    expect(cleanMore(0)).toBeUndefined()
    expect(cleanMore(-2)).toBeUndefined()
    expect(cleanMore(1.5)).toBeUndefined()
    expect(cleanMore('3')).toBeUndefined()
  })
})

describe('moreFromTags', () => {
  const tags = ['4.71.0', '4.70.0', '4.69.0', '4.68.0', '4.67.0'].map((v) => `${P}${v}`).concat(['other-v9.0.0', `${P}4.99.0`])
  it('counts the tags between, minus the newest that is listed', () => {
    expect(moreFromTags(tags, P, 'v4.68.0', `${P}4.71.0`, compareVersions)).toBe(2)
    expect(moreFromTags(tags, P, 'v4.70.0', `${P}4.71.0`, compareVersions)).toBe(0)
    expect(moreFromTags(tags, P, 'v4.60.0', `${P}4.71.0`, compareVersions)).toBe(4)
  })
  it('is 0 when the installed version is not known or not a version', () => {
    expect(moreFromTags(tags, P, null, `${P}4.71.0`, compareVersions)).toBe(0)
    expect(moreFromTags(tags, P, '9abc1234def', `${P}4.71.0`, compareVersions)).toBe(0)
  })
})

describe('notesForInstalled', () => {
  const info = { version: 'v4.71.0', notes: [{ version: 'v4.71.0', line: 'x' }], moreNotes: 2, notesFor: 'v4.68.0' }
  it('keeps the notes while the version they were picked for is installed', () => {
    expect(notesForInstalled(info, 'v4.68.0')).toBe(info)
  })
  it('leaves them out when another version is installed, or the answer does not say', () => {
    expect(notesForInstalled(info, 'v4.70.0')).toEqual({ version: 'v4.71.0' })
    expect(notesForInstalled(info, null)).toEqual({ version: 'v4.71.0' })
    expect(notesForInstalled({ version: 'v1', notes: [{ version: 'v1', line: 'x' }] }, 'v0')).toEqual({ version: 'v1' })
    const none = { version: 'v1' }
    expect(notesForInstalled(none, 'v0')).toBe(none)
  })
})
