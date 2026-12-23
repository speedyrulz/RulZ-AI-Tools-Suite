import { describe, expect, it } from 'vitest'
import { afterSave, edit, loadBuffer, saving, untouched, type Buffer } from '../src/lib/autosave'

// Closing a bible entry loads the project again, except when nothing about its file can have changed.

const PATH = 'bible/mara.md'
const b = loadBuffer('F', { path: PATH, text: 'She sails.', hash: 'h1', meta: { bom: false, eol: 'lf' }, readOnly: false, journal: null })

describe('an entry that was only read', () => {
  it('is untouched', () => expect(untouched(b, PATH, 'h1')).toBe(true))

  it('is not when that is not certain', () => {
    const saved = afterSave(saving(edit(b, 'She rows.')), 'She rows.', { ok: true, hash: 'h2' })
    const others: Buffer[] = [
      edit(b, 'She rows.'),
      saving(edit(b, 'She rows.')),
      saved,
      { ...b, conflict: { diskHash: 'x', diskText: 'y' } },
      { ...b, error: 'No.' },
      { ...b, waiting: true },
      { ...b, unconfirmed: true },
      { ...b, changedOnDisk: 'changed' },
      { ...b, needsReload: true },
      { ...b, pendingChangeHash: 'h3' }
    ]
    for (const o of others) expect(untouched(o, PATH, 'h1')).toBe(false)
    expect(untouched(null, PATH, 'h1')).toBe(false)
    expect(untouched(b, PATH, null)).toBe(false)
    expect(untouched(b, 'bible/oskar.md', 'h1')).toBe(false)
  })
})
