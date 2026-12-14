// check_page's steps (actions): reading them, finding the control a step names, the report, and the
// approval they need. The steps themselves run in a real hidden window in tests/e2e/page-actions.e2e.ts.
import { describe, expect, it } from 'vitest'
import {
  describePageAction,
  formatPageReport,
  hasPageActions,
  pageCheckFailed,
  parsePageActions,
  resolveTarget,
  textChanges,
  type PageCandidate,
  type PageCollected,
  type PageReport
} from '../src/main/agent/pageCheck'
import { approvalKey, needsApproval } from '../src/main/agent/safety'
import { describeStep, TOOL_DEFS } from '../src/main/agent/tools'
import { callKey } from '../src/main/agent/loopGuard'

const ok = (input: unknown) => {
  const r = parsePageActions(input)
  if ('error' in r) throw new Error(r.error)
  return r.actions
}
const err = (input: unknown): string => {
  const r = parsePageActions(input)
  if (!('error' in r)) throw new Error('expected an error')
  return r.error
}

describe('reading the steps', () => {
  it('reads every kind of step', () => {
    expect(
      ok([
        { do: 'click', target: 'Add to cart' },
        { do: 'type', target: 'New item', text: 'milk' },
        { do: 'select', target: 'Colour', text: 'Red' },
        { do: 'press', text: 'Enter' },
        { do: 'press', target: 'New item', text: 'escape' },
        { do: 'wait', seconds: 2 },
        { do: 'reload' }
      ])
    ).toEqual([
      { do: 'click', target: 'Add to cart' },
      { do: 'type', target: 'New item', text: 'milk' },
      { do: 'select', target: 'Colour', text: 'Red' },
      { do: 'press', text: 'Enter' },
      { do: 'press', target: 'New item', text: 'Escape' },
      { do: 'wait', seconds: 2 },
      { do: 'reload' }
    ])
  })

  it('forgives common slips: JSON text, one step on its own, other key names, numbers as text', () => {
    expect(ok('[{"do":"click","target":"Add"}]')).toEqual([{ do: 'click', target: 'Add' }])
    expect(ok({ action: 'CLICK', target: ' Add ' })).toEqual([{ do: 'click', target: 'Add' }])
    expect(ok([{ do: 'type', target: 'Age', text: 42 }])).toEqual([{ do: 'type', target: 'Age', text: '42' }])
    expect(ok([{ do: 'press', key: 'Return' }])).toEqual([{ do: 'press', text: 'Enter' }])
    expect(ok([{ do: 'press', text: ' ' }])).toEqual([{ do: 'press', text: 'Space' }])
    expect(ok([{ do: 'wait', seconds: '1.5' }, { do: 'wait' }])).toEqual([
      { do: 'wait', seconds: 1.5 },
      { do: 'wait', seconds: 1 }
    ])
    expect(ok([{ do: 'type', target: 'Name', text: '' }])).toEqual([{ do: 'type', target: 'Name', text: '' }])
    for (const none of [undefined, null, '', []]) expect(ok(none)).toEqual([])
  })

  it('explains what is wrong in plain words', () => {
    expect(err('click Add')).toMatch(/must be a list of steps/)
    expect(err([{ do: 'hover', target: 'x' }])).toMatch(/Step 1: "do" must be one of click, type, select, press, wait, reload \(it was "hover"\)/)
    expect(err([{ do: 'click' }])).toMatch(/Step 1 \(click\) needs a "target"/)
    expect(err([{ do: 'click', target: 'a' }, { do: 'type', target: 'x' }])).toMatch(/Step 2 \(type\) needs a "text"/)
    expect(err([{ do: 'type', target: 'x', text: 'a'.repeat(2001) }])).toMatch(/at most 2000/)
    expect(err([{ do: 'select', target: 'x' }])).toMatch(/needs a "text": the visible text or value/)
    expect(err([{ do: 'press', text: 'F5' }])).toMatch(/one of Enter, Escape, Tab, ArrowUp/)
    expect(err([{ do: 'wait', seconds: 11 }])).toMatch(/0 to 10/)
    expect(err([{ do: 'wait', seconds: -1 }])).toMatch(/0 to 10/)
    expect(err(Array.from({ length: 21 }, () => ({ do: 'reload' })))).toMatch(/at most 20/)
    expect(err(['click'])).toMatch(/Step 1 is not a step/)
  })

  it('knows when a call has steps, and titles the step to match', () => {
    expect(hasPageActions({ page: 'index.html' })).toBe(false)
    expect(hasPageActions({ page: 'index.html', actions: [] })).toBe(false)
    expect(hasPageActions({ page: 'index.html', actions: [{ do: 'reload' }] })).toBe(true)
    expect(hasPageActions({ page: 'index.html', actions: [{ do: 'fly' }] })).toBe(false)
    expect(describeStep('check_page', { page: 'index.html' })).toBe('Looking at the page')
    expect(describeStep('check_page', { page: 'index.html', actions: [] })).toBe('Looking at the page')
    // The same rule as the approval: no valid steps is a look, whatever form the empty list takes.
    expect(describeStep('check_page', { page: 'index.html', actions: [{ do: 'fly' }] })).toBe('Looking at the page')
    expect(describeStep('check_page', { page: 'index.html', actions: '[]' })).toBe('Looking at the page')
    expect(describeStep('check_page', { page: 'index.html', actions: '   ' })).toBe('Looking at the page')
    expect(describeStep('check_page', { page: 'index.html', actions: '[{"do": "reload"}]' })).toBe('Trying out the page')
    expect(describeStep('check_page', { page: 'index.html', actions: [{ do: 'click', target: 'Add' }] })).toBe('Trying out the page')
    expect(describeStep('check_page', { page: 'index.html', actions: [{ do: 'click', target: 'Add' }], summary: 'Trying the cart' })).toBe('Trying the cart')
  })

  it('offers the steps to the model as a documented list', () => {
    const def = TOOL_DEFS.find((t) => t.function.name === 'check_page')!
    const props = def.function.parameters.properties as Record<string, { type: string; description: string }>
    // Plain text like every other parameter (small models get lists of objects wrong more often).
    expect(props.actions.type).toBe('string')
    expect(props.actions.description).toContain('"do" is one of click, type, select, press, wait, reload')
    expect(def.function.parameters.required).toEqual(['page'])
    expect(def.function.description).toMatch(/ONE call/)
  })

  it('counts the same steps as the same call for the loop guard, whatever the summary', () => {
    const a = JSON.stringify({ page: 'index.html', actions: [{ do: 'click', target: 'Add' }], summary: 'One' })
    const b = JSON.stringify({ summary: 'Two', page: 'index.html', actions: [{ do: 'click', target: 'Add' }] })
    const c = JSON.stringify({ page: 'index.html', actions: [{ do: 'click', target: 'Remove' }] })
    expect(callKey('check_page', a)).toBe(callKey('check_page', b))
    expect(callKey('check_page', a)).not.toBe(callKey('check_page', c))
  })
})

const cand = (kind: string, shown: string, more: Partial<PageCandidate> = {}): PageCandidate => ({ kind, shown, names: [shown], near: '', visible: true, ...more })
const page = (controls: PageCandidate[], css: PageCollected['css'] = { valid: false, items: [] }): PageCollected => ({ controls, css })

describe('finding the control a step names', () => {
  const shop = page([
    cand('field (text)', 'New item', { names: ['New item', 'item'] }),
    cand('button', 'Add'),
    cand('button', 'Delete', { near: 'Buy milk' }),
    cand('button', 'Delete', { near: 'Buy bread' }),
    cand('button', 'Delete', { near: 'Buy jam', visible: false }),
    cand('link', 'Help')
  ])

  it('matches the label exactly, then ignoring case, and by its other names', () => {
    expect(resolveTarget('Add', shop)).toEqual({ source: 'control', index: 1, what: 'button "Add"' })
    expect(resolveTarget('add', shop)).toEqual({ source: 'control', index: 1, what: 'button "Add"' })
    expect(resolveTarget('item', shop)).toEqual({ source: 'control', index: 0, what: 'field (text) "New item"' })
    // Copied whole from the report, quotes and all.
    expect(resolveTarget('button "Add"', shop)).toMatchObject({ index: 1 })
    expect(resolveTarget('field (text) "New item"', shop)).toMatchObject({ index: 0 })
    expect(resolveTarget('"Help"', shop)).toMatchObject({ index: 5, what: 'link "Help"' })
  })

  it('prefers an exact match over one that only differs in case', () => {
    const two = page([cand('button', 'save'), cand('button', 'Save')])
    expect(resolveTarget('Save', two)).toMatchObject({ index: 1 })
    expect(resolveTarget('save', two)).toMatchObject({ index: 0 })
  })

  it('lists the matches when a label is used more than once, and takes #N or near "..."', () => {
    const many = resolveTarget('Delete', shop)
    expect('error' in many && many.error).toBe(
      '"Delete" matches 2 buttons or fields.\n1. button "Delete" near "Buy milk"\n2. button "Delete" near "Buy bread"\n' +
        'Say which one, like "Delete #2" or \'Delete near "some text next to it"\'.'
    )
    expect(resolveTarget('Delete #2', shop)).toEqual({ source: 'control', index: 3, what: 'button "Delete"' })
    expect(resolveTarget('Delete near "milk"', shop)).toEqual({ source: 'control', index: 2, what: 'button "Delete"' })
    expect(resolveTarget('delete near bread', shop)).toMatchObject({ index: 3 })
    expect(resolveTarget('Delete #3', shop)).toMatchObject({ error: expect.stringMatching(/^There is no "Delete" #3: there are 2\./) })
    expect(resolveTarget('Delete near "cheese"', shop)).toMatchObject({ error: expect.stringMatching(/^None of the 2 "Delete" is near "cheese"/) })
  })

  it('takes a label that itself looks like "#N" or "near ..." as the label', () => {
    const odd = page([cand('button', 'Item #2'), cand('link', 'Stores near me'), cand('button', 'Item', { near: 'a' }), cand('button', 'Item', { near: 'b' })])
    expect(resolveTarget('Item #2', odd)).toMatchObject({ index: 0, what: 'button "Item #2"' })
    expect(resolveTarget('Stores near me', odd)).toMatchObject({ index: 1 })
    expect(resolveTarget('Item #1', odd)).toMatchObject({ index: 2 })
  })

  it('says when the only match is hidden', () => {
    const hidden = page([cand('button', 'Save', { visible: false })])
    expect(resolveTarget('Save', hidden)).toMatchObject({ error: expect.stringMatching(/is on the page but hidden/) })
  })

  it('falls back to a CSS selector, which must match one element', () => {
    const one = page(shop.controls, { valid: true, items: [cand('button', 'Pay')] })
    expect(resolveTarget('#pay', one)).toEqual({ source: 'css', index: 0, what: 'button "Pay"' })
    const two = page(shop.controls, { valid: true, items: [cand('div', 'A'), cand('div', 'B')] })
    expect(resolveTarget('div', two)).toMatchObject({ error: expect.stringMatching(/The CSS selector "div" matches 2 elements; make it match only one\.\n1\. div "A"/) })
  })

  it('lists the labels there are when nothing matches', () => {
    const none = resolveTarget('Checkout', shop)
    expect('error' in none && none.error).toBe(
      'There is no button, link or field called "Checkout" on the page. The buttons and fields are: field (text) "New item", button "Add", button "Delete", link "Help". ' +
        'Use one of these labels, or a CSS selector like "#save" or "form button".'
    )
    expect(resolveTarget('Go', page([]))).toMatchObject({ error: expect.stringMatching(/The page has no buttons or fields that can be seen/) })
  })
})

describe('the report after trying out a page', () => {
  const base = (patch: Partial<PageReport>): PageReport => ({
    url: 'http://localhost:5173/',
    title: 'Shop',
    status: 200,
    messages: [],
    failedRequests: [],
    text: 'Fruit shop\nCart: 1',
    controls: ['button "Add to cart"'],
    visuals: 0,
    ...patch
  })

  it('describes steps in plain words', () => {
    expect(describePageAction({ do: 'type', target: 'New item', text: 'milk' }, 'field (text) "New item"')).toBe('type "milk" in field (text) "New item"')
    expect(describePageAction({ do: 'click', target: 'Add' })).toBe('click "Add"')
    expect(describePageAction({ do: 'press', text: 'Enter' })).toBe('press Enter')
    expect(describePageAction({ do: 'press', target: 'Name', text: 'Tab' })).toBe('press Tab in "Name"')
    expect(describePageAction({ do: 'select', target: 'Colour', text: 'Red' })).toBe('select "Red" in "Colour"')
    expect(describePageAction({ do: 'wait', seconds: 1 })).toBe('wait 1 second')
    expect(describePageAction({ do: 'wait', seconds: 2 })).toBe('wait 2 seconds')
    expect(describePageAction({ do: 'reload' })).toBe('reload the page')
  })

  it('lists each step, what happened during it, and what changed', () => {
    const r = base({
      steps: [
        { action: { do: 'type', target: 'New item', text: 'milk' }, status: 'done', what: 'field (text) "New item"' },
        { action: { do: 'click', target: 'Delete' }, status: 'done', what: 'button "Delete"', notes: ['the page moved to http://localhost:5173/done'] },
        { action: { do: 'click', target: 'Pay' }, status: 'failed', error: 'it is covered by div#cookie "Accept cookies", so a person could not click it' },
        { action: { do: 'reload' }, status: 'not run' }
      ],
      changes: { appeared: ['Cart: 1'], disappeared: ['Cart: 0'] },
      popups: [
        { kind: 'alert', message: 'Welcome!' },
        { kind: 'confirm', message: 'Delete milk?', answer: 'OK', step: 2 }
      ],
      blocked: [{ kind: 'request', url: 'https://tracker.example/collect', method: 'POST', step: 2 }],
      messages: [
        { level: 'error', message: 'Uncaught TypeError: cart is undefined', source: 'http://localhost:5173/app.js', line: 9, step: 2 },
        { level: 'error', message: 'Early problem', source: 'http://localhost:5173/app.js', line: 1 }
      ]
    })
    const text = formatPageReport(r)
    expect(text).toContain(
      [
        'Steps (4):',
        '1. type "milk" in field (text) "New item": done',
        '2. click button "Delete": done',
        '   - the page moved to http://localhost:5173/done',
        '   - pop-up message (confirm): "Delete milk?" (answered OK)',
        '   - sending data to https://tracker.example/collect (POST) was blocked: in check_page the page may not send data to the internet',
        '   - 1 new error in the page (listed below)',
        '3. click "Pay": failed: it is covered by div#cookie "Accept cookies", so a person could not click it',
        '4. reload the page: not run',
        'The steps after a failed step were not run. Each check_page call starts again from a fresh page.',
        '',
        'What changed on the page:',
        '("+" appeared, "-" went away)',
        '+ Cart: 1',
        '- Cart: 0'
      ].join('\n')
    )
    expect(text).toContain('- Uncaught TypeError: cart is undefined (app.js:9) (after step 2)')
    expect(text).toContain('- Early problem (app.js:1) (while the page loaded)')
    expect(text).toContain('Pop-ups while the page loaded (answered without showing them):\n- pop-up message (alert): "Welcome!"')
    expect(text).toContain('What the page shows after the steps (its text):\nFruit shop\nCart: 1')
    expect(pageCheckFailed(r)).toBe(true)
  })

  it('says plainly when nothing changed (a button that does nothing)', () => {
    const r = base({ steps: [{ action: { do: 'click', target: 'Add to cart' }, status: 'done', what: 'button "Add to cart"' }], changes: { appeared: [], disappeared: [] } })
    expect(formatPageReport(r)).toContain('What changed on the page:\nNothing on the page changed: its text is the same as before the first step.')
    expect(pageCheckFailed(r)).toBe(false)
  })

  it('keeps the list of changes short', () => {
    const many = Array.from({ length: 100 }, (_, i) => `Line ${i}`)
    const text = formatPageReport(base({ steps: [{ action: { do: 'reload' }, status: 'done' }], changes: { appeared: many, disappeared: [] } }))
    const part = text.split('What changed on the page:\n')[1].split('\nNo errors in the page.')[0].trimEnd()
    expect(part.split('\n').length).toBeLessThanOrEqual(32)
    expect(part).toContain('…and 70 more changed lines')
  })

  it('reports blocked links, windows and pop-ups of a plain check too, and no steps', () => {
    const text = formatPageReport(
      base({
        blocked: [
          { kind: 'link', url: 'https://example.com/' },
          { kind: 'window', url: 'https://ads.example/' }
        ],
        popups: [{ kind: 'prompt', message: 'Your name?', answer: '' }]
      })
    )
    expect(text).not.toContain('Steps')
    expect(text).not.toContain('What changed')
    expect(text).toContain('Pop-ups the page opened (answered without showing them):\n- pop-up message (prompt): "Your name?" (answered with nothing)')
    expect(text).toContain('Blocked:\n- a link to https://example.com/ was blocked: check_page only follows links on the same server or in the project folder')
    expect(text).toContain('- a new window for https://ads.example/ was blocked')
  })

  it('says no steps ran when the page did not load', () => {
    const text = formatPageReport(base({ loadError: 'ERR_CONNECTION_REFUSED (http://localhost:5173/)', steps: [{ action: { do: 'reload' }, status: 'not run' }] }))
    expect(text).toMatch(/did not load[\s\S]*None of the steps were run\.$/)
  })

  it('finds the lines that appeared and went away, counting repeats', () => {
    expect(textChanges('Cart: 0\nItem\n', 'Cart: 1\nItem\nItem')).toEqual({ appeared: ['Cart: 1', 'Item'], disappeared: ['Cart: 0'] })
    expect(textChanges('  A   b \n\n', 'A b')).toEqual({ appeared: [], disappeared: [] })
  })
})

describe('approval for trying out a page', () => {
  const none = new Set<string>()
  it('asks only at the careful level', () => {
    expect(needsApproval('careful', { type: 'page' }, none)).toBe(true)
    expect(needsApproval('balanced', { type: 'page' }, none)).toBe(false)
    expect(needsApproval('handsoff', { type: 'page' }, none)).toBe(false)
  })

  it('has its own "Allow for this task" key, not shared with file changes', () => {
    expect(approvalKey({ type: 'page' })).toBe('page')
    expect(approvalKey({ type: 'page' })).not.toBe(approvalKey({ type: 'write' }))
    expect(needsApproval('careful', { type: 'page' }, new Set([approvalKey({ type: 'write' })]))).toBe(true)
    expect(needsApproval('careful', { type: 'write' }, new Set([approvalKey({ type: 'page' })]))).toBe(true)
    expect(needsApproval('careful', { type: 'page' }, new Set([approvalKey({ type: 'page' })]))).toBe(false)
  })
})
