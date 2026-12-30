import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'

// A notice's words sit in the middle of its box (30 December 2026): the last Markdown paragraph kept its 1em bottom
// margin, so the box had 9 px above the words and 22 px below. There is no layout here, so this reads the stylesheet;
// the box itself was measured in a browser at 390 px.
const css = readFileSync(join(__dirname, '..', 'src/styles.css'), 'utf8')

describe('text in a message box', () => {
  it('takes the bottom margin off the last block of Markdown', () => {
    expect(/^\.md > :last-child \{([^}]*)\}/m.exec(css)?.[1] ?? '').toMatch(/margin-bottom:\s*0;/)
  })
})
