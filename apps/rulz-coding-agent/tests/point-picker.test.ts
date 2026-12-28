// The picker against a protocol that answers late, wrongly or never. What a real page gives: tests/e2e/point-picker.e2e.ts.
import { EventEmitter } from 'node:events'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { capturePointed, looksGenerated, PointPicker, selectorsFor, type Level, type PickDebugger, type PickImage, type PickOptions } from '../src/main/project/pointPicker'

type Params = Record<string, unknown>
type Answer = (params: Params, session?: string) => unknown
const NEVER = new Promise<never>(() => undefined)

const level = (tag: string, more: Partial<Level> = {}): Level => ({ tag, id: '', classes: [], attrs: {}, nth: 0, ...more })
const described = {
  tag: 'button', text: 'Buy', caption: '', attrs: {}, html: '<button id="buy">Buy</button>', foreign: false, top: true,
  roots: [{ kind: 'frame', url: 'http://localhost:3000/shop?tab=2&api_key=SECRET#top', chain: [level('button', { id: 'buy' }), level('body'), level('html')] }],
  size: { width: 100, height: 40 }, position: { x: 10, y: 20 }, hints: { id: 'buy', classes: [], data: {} }
}

class FakeDebugger extends EventEmitter {
  sent: { method: string; params: Params; session?: string }[] = []
  read: unknown = described
  /** Which selector the page says is the one. */
  checked: unknown = [0]
  /** Whether the page says that something typed would be in the picture. */
  typed: unknown = false
  answers: Record<string, Answer> = {
    'Page.getFrameTree': () => ({ frameTree: { frame: { id: 'TOP', url: 'http://localhost:3000/shop' } } }),
    'Page.createIsolatedWorld': () => ({ executionContextId: 7 }),
    'DOM.resolveNode': () => ({ object: { objectId: 'raw' } }),
    'DOM.getContentQuads': () => ({ quads: [[10, 20, 110, 20, 110, 60, 10, 60]] }),
    'DOM.getFrameOwner': () => ({ backendNodeId: 99 }),
    'DOM.getBoxModel': () => ({ model: { content: [200, 300, 0, 0, 0, 0, 0, 0], border: [195, 295, 405, 295, 405, 385, 195, 385], width: 210, height: 90 } }),
    'Page.getLayoutMetrics': () => ({ cssVisualViewport: { clientWidth: 800, clientHeight: 600, zoom: 1, scale: 1 } }),
    'Runtime.callFunctionOn': (p) => {
      if (!p.returnByValue) return { result: { objectId: 'lifted' } }
      const code = String(p.functionDeclaration)
      return { result: { value: code.startsWith('function (lists)') ? this.checked : code.startsWith('function (came)') ? this.typed : this.read } }
    }
  }
  sendCommand = async (method: string, params: Params = {}, session?: string): Promise<unknown> => {
    if (session === '') throw new Error('Empty session id is not allowed')
    this.sent.push({ method, params, ...(session ? { session } : {}) })
    return this.answers[method]?.(params, session) ?? {}
  }
  tell(method: string, params: Params = {}, session = ''): void {
    this.emit('message', {}, method, params, session)
  }
  count = (method: string): number => this.sent.filter((s) => s.method === method).length
  /** The mode each session was last told to be in. */
  mode(session?: string): unknown {
    return this.sent.filter((s) => s.method === 'Overlay.setInspectMode' && s.session === session).at(-1)?.params.mode
  }
}

let dbg: FakeDebugger
let picker: PointPicker
const make = (options: PickOptions = {}): PointPicker => (picker = new PointPicker(dbg as PickDebugger, { answerMs: 60, readMs: 100, ...options }))
const settled = (): Promise<void> => vi.waitFor(() => expect(picker.state).toBe('picking'))
const pickNode = (session = ''): void => dbg.tell('Overlay.inspectNodeRequested', { backendNodeId: 5 }, session)
const attach = (id: string, type = 'iframe', parent = ''): void => dbg.tell('Target.attachedToTarget', { sessionId: id, targetInfo: { type, targetId: `F-${id}` } }, parent)

const loose: unknown[] = []
const onLoose = (e: unknown): void => void loose.push(e)
beforeEach(() => {
  dbg = new FakeDebugger()
  loose.length = 0
  process.on('unhandledRejection', onLoose)
})
afterEach(async () => {
  picker?.dispose()
  await new Promise((r) => setTimeout(r, 5))
  process.off('unhandledRejection', onLoose)
  expect(loose).toEqual([])
})

describe('a pick', () => {
  it('gives the element, and leaves the mode', async () => {
    const states: string[] = []
    make({ onState: (s) => states.push(s), pageName: () => 'the shop' })
    const result = picker.start()
    await settled()
    expect(dbg.mode()).toBe('searchForNode')
    pickNode()
    expect(await result).toEqual({
      ok: true,
      picture: null,
      element: {
        page: 'the shop', path: '/shop?tab=…&api_key=…#top', tag: 'button', label: 'Button "Buy"', text: 'Buy', selector: '#buy', html: '<button id="buy">Buy</button>',
        size: { width: 100, height: 40 }, position: { x: 10, y: 20 }, hints: { id: 'buy' }
      }
    })
    expect(states).toEqual(['starting', 'picking', 'reading', 'ending', 'off'])
    expect(dbg.mode()).toBe('none')
    expect([dbg.count('Overlay.disable'), dbg.count('DOM.disable')]).toEqual([1, 1])
    expect(dbg.sent.filter((s) => s.method === 'Target.setAutoAttach').at(-1)!.params.autoAttach).toBe(false)
  })

  it.each([
    ['?email=ann%40example.com&phone=0612&empty=&bare', '?email=…&phone=…&empty=&bare'],
    ['?a=b=c&=d', '?a=…&=…'],
    ['#/route', '#/route'],
    ['#/route?email=ann&x=1#y=2', '#/route?email=…&x=…'],
    ['#tab=2&token=abc', '#tab=2&token=…'],
    ['?q=ann#/find?q=ann', '?q=…#/find?q=…']
  ])('tells the names in the address, not what was typed: %s', async (typed, told) => {
    dbg.read = { ...described, roots: [{ ...described.roots[0], url: `http://localhost:3000/shop${typed}` }, { ...described.roots[0], url: `http://localhost:3000/shop${typed}` }] }
    dbg.checked = [0, 0]
    // A name that is the whole address.
    make({ pageName: (url) => url })
    const result = picker.start()
    await settled()
    pickNode()
    expect(await result).toMatchObject({ ok: true, element: { page: 'http://localhost:3000/shop', path: `/shop${told}`, inside: [{ page: `/shop${told}` }] } })
  })

  it('says so when no selector finds only this element', async () => {
    dbg.checked = [-1]
    make()
    const result = picker.start()
    await settled()
    pickNode()
    expect(await result).toMatchObject({ element: { selector: '#buy', ambiguous: true } })
  })

  it('takes one click only', async () => {
    make()
    const result = picker.start()
    await settled()
    pickNode()
    pickNode()
    dbg.tell('Overlay.inspectModeCanceled')
    expect(await result).toMatchObject({ ok: true })
    pickNode()
    expect(dbg.count('DOM.resolveNode')).toBe(1)
  })

  it('asks a busy page together what does not depend on each other, and only the place a second time', async () => {
    // Each answer comes after everything that was asked by then.
    const asked: string[][] = [[]]
    const inner = dbg.sendCommand
    dbg.sendCommand = async (method, params = {}, session) => {
      const code = String(params.functionDeclaration ?? '')
      asked.at(-1)!.push(code.startsWith('function (lists)') ? 'check' : code.startsWith('function (came)') ? 'typed' : method === 'Runtime.callFunctionOn' ? (params.returnByValue ? 'read' : 'lift') : method)
      await new Promise((r) => setTimeout(r, 5))
      if (asked.at(-1)!.length) asked.push([])
      return inner(method, params, session)
    }
    const image: PickImage = { isEmpty: () => false, getSize: () => ({ width: 100, height: 40 }), resize: () => image, toPNG: () => Buffer.from('x'), toJPEG: () => Buffer.from('x') }
    make({ readMs: 1000, answerMs: 1000, capture: async () => image })
    const result = picker.start()
    await settled()
    asked.splice(0, asked.length, [])
    pickNode()
    expect(await result).toMatchObject({ ok: true, element: { selector: '#buy' }, picture: { width: 100 } })
    const together = asked.filter((a) => a.includes('read'))
    expect(together).toEqual([
      ['read', 'typed', 'DOM.getContentQuads', 'Page.getLayoutMetrics'],
      ['read', 'typed', 'DOM.getContentQuads', 'Page.getLayoutMetrics']
    ])
    expect(asked.flat().filter((a) => a === 'check')).toHaveLength(1)
  })

  it('does not mind when a page from elsewhere can not say what is typed in it', async () => {
    const inner = dbg.answers['Runtime.callFunctionOn']!
    dbg.answers['Runtime.callFunctionOn'] = (p, session) => {
      if (session && String(p.functionDeclaration).startsWith('function (came)')) throw new Error('no answer')
      return session && p.returnByValue ? { result: { value: { ...described, foreign: true, top: false } } } : inner(p, session)
    }
    make({ capture: async () => Promise.reject(new Error('no picture')) })
    const result = picker.start()
    await settled()
    attach('S1')
    await vi.waitFor(() => expect(dbg.mode('S1')).toBe('searchForNode'))
    pickNode('S1')
    // (afterEach: nothing was left to fail on its own)
    expect(await result).toMatchObject({ ok: true, element: { selector: '#buy' } })
  })

  it('asks no further once something typed was found in the frame', async () => {
    const asked: (string | undefined)[] = []
    const inner = dbg.answers['Runtime.callFunctionOn']!
    dbg.answers['Runtime.callFunctionOn'] = (p, session) => {
      if (!String(p.functionDeclaration).startsWith('function (came)')) return session && p.returnByValue && !String(p.functionDeclaration).startsWith('function (lists)') ? { result: { value: { ...described, top: false } } } : inner(p, session)
      asked.push(session)
      if (!session) throw new Error('no answer')
      return { result: { value: true } }
    }
    const pictures: unknown[] = []
    make({ capture: async (r) => (pictures.push(r), Promise.reject(new Error('no picture'))) })
    const result = picker.start()
    await settled()
    attach('S1')
    await vi.waitFor(() => expect(dbg.mode('S1')).toBe('searchForNode'))
    pickNode('S1')
    expect(await result).toMatchObject({ ok: true, picture: null })
    expect([asked, pictures]).toEqual([['S1'], []])
  })

  it('takes the picture from where the frame is', async () => {
    const rects: unknown[] = []
    dbg.answers['DOM.getContentQuads'] = () => ({ quads: [[10, 20, 110, 20, 110, 60, 10, 60]] })
    dbg.answers['Page.getLayoutMetrics'] = () => ({ cssVisualViewport: { clientWidth: 800, clientHeight: 600, zoom: 2, scale: 1 } })
    dbg.read = { ...described, top: false, roots: [{ kind: 'frame', url: 'about:srcdoc', chain: [level('button')] }] }
    make({ capture: async (r) => (rects.push(r), Promise.reject(new Error('no picture'))) })
    const result = picker.start()
    await settled()
    attach('S1')
    await vi.waitFor(() => expect(dbg.mode('S1')).toBe('searchForNode'))
    pickNode('S1')
    const r = await result
    expect(r).toMatchObject({ ok: true, picture: null, element: { inside: [{ kind: 'frame', selector: 'button' }] } })
    // The frame's content starts at 200, 300.
    expect(rects).toEqual([{ x: 412, y: 632, width: 216, height: 96 }])
    expect(dbg.sent.find((s) => s.method === 'DOM.getFrameOwner')).toEqual({ method: 'DOM.getFrameOwner', params: { frameId: 'F-S1' } })
    expect(dbg.mode('S1')).toBe('none')
  })

  it.each([true, undefined, 'no', { typed: false }])('takes no picture unless the page says that nothing typed is in it (%j)', async (typed) => {
    dbg.typed = typed
    let taken = 0
    make({ capture: async () => (taken++, Promise.reject(new Error('no picture'))) })
    const result = picker.start()
    await settled()
    pickNode()
    expect(await result).toMatchObject({ ok: true, picture: null, element: { selector: '#buy' } })
    expect(taken).toBe(0)
  })

  it('takes no picture in a frame that is scaled: where it is can\'t be told', async () => {
    for (const model of [{ content: [200, 300], border: [195, 295, 248, 295, 248, 318, 195, 318], width: 210, height: 90 }, { content: [200, 300] }, undefined]) {
      dbg.answers['DOM.getBoxModel'] = () => ({ model })
      dbg.read = { ...described, roots: [{ kind: 'frame', url: 'about:srcdoc', chain: [level('button')] }] }
      let taken = 0
      make({ capture: async () => (taken++, Promise.reject(new Error('no picture'))) })
      const result = picker.start()
      await settled()
      attach('S1')
      await vi.waitFor(() => expect(dbg.mode('S1')).toBe('searchForNode'))
      pickNode('S1')
      expect(await result).toMatchObject({ ok: true, picture: null })
      expect(taken).toBe(0)
      picker.dispose()
    }
  })

  it('keeps the picture only when the part is still there and nothing typed came near', async () => {
    const image: PickImage = { isEmpty: () => false, getSize: () => ({ width: 9, height: 9 }), resize: () => image, toPNG: () => Buffer.from('x'), toJPEG: () => Buffer.from('x') }
    const there = { quads: [[10, 20, 110, 20, 110, 60, 10, 60]] }
    const changes: [string, boolean, () => void][] = [
      ['nothing', true, () => undefined],
      ['typed', false, () => (dbg.typed = true)],
      ['scrolled', false, () => (dbg.answers['DOM.getContentQuads'] = () => ({ quads: [[10, 0, 110, 0, 110, 40, 10, 40]] }))],
      ['gone', false, () => (dbg.answers['DOM.resolveNode'] = () => Promise.reject(new Error('gone')))],
      ['silent', false, () => (dbg.answers['DOM.resolveNode'] = () => NEVER)]
    ]
    const before = { ...dbg.answers, 'DOM.getContentQuads': () => there }
    for (const [name, kept, change] of changes) {
      dbg.answers = { ...before }
      dbg.typed = false
      make({ capture: async () => (change(), image) })
      const result = picker.start()
      await settled()
      pickNode()
      const r = await result
      expect(r, name).toMatchObject({ ok: true, element: { selector: '#buy' } })
      expect(r.ok && r.picture !== null, name).toBe(kept)
      picker.dispose()
    }
  })

  it('gives the window\'s pixels to the capture', async () => {
    const rects: unknown[] = []
    dbg.answers['Page.getLayoutMetrics'] = () => ({ cssVisualViewport: { clientWidth: 100, clientHeight: 300, zoom: 2, scale: 1 } })
    make({ capture: async (r) => (rects.push(r), Promise.reject(new Error('no picture'))) })
    const result = picker.start()
    await settled()
    pickNode()
    expect(await result).toMatchObject({ ok: true, picture: null })
    expect(rects).toEqual([{ x: 12, y: 32, width: 188, height: 96 }])
    // Shown small, the edge around it is small too: it must not show more of the page than was looked at.
    dbg.answers['Page.getLayoutMetrics'] = () => ({ cssVisualViewport: { clientWidth: 800, clientHeight: 600, zoom: 0.25, scale: 1 } })
    const small = picker.start()
    await settled()
    pickNode()
    await small
    expect(rects[1]).toEqual({ x: 0, y: 3, width: 30, height: 14 })
  })
})

describe('ends', () => {
  it.each([
    ['navigated', (d: FakeDebugger) => d.tell('Page.frameNavigated', { frame: { id: 'TOP' } })],
    ['crashed', (d: FakeDebugger) => d.tell('Inspector.targetCrashed')],
    ['closed', (d: FakeDebugger) => d.emit('detach', {}, 'target closed')],
    ['cancelled', (d: FakeDebugger) => d.tell('Overlay.inspectModeCanceled')],
    ['cancelled', () => picker.cancel()]
  ])('%s, while waiting and while reading', async (why, happen) => {
    for (const reading of [false, true]) {
      make()
      const result = picker.start()
      await settled()
      if (reading) {
        // The answers come after the end.
        dbg.answers['DOM.resolveNode'] = () => new Promise((r) => setTimeout(() => r({ object: { objectId: 'late' } }), 30))
        pickNode()
        expect(picker.state).toBe('reading')
        if (why === 'cancelled') picker.cancel()
      }
      happen(dbg)
      expect(await result).toEqual({ ok: false, why })
      expect(picker.state).toBe('off')
      expect(dbg.mode()).toBe('none')
      await new Promise((r) => setTimeout(r, 40))
      expect(picker.state).toBe('off')
      picker.dispose()
    }
  })

  it('not for a frame that moves on or crashes', async () => {
    make()
    const result = picker.start()
    await settled()
    attach('S1')
    dbg.tell('Page.frameNavigated', { frame: { id: 'F', parentId: 'TOP' } })
    dbg.tell('Page.frameNavigated', { frame: { id: 'F-S1' } }, 'S1')
    dbg.tell('Inspector.targetCrashed', {}, 'S1')
    dbg.tell('Target.detachedFromTarget', { sessionId: 'S1' })
    expect(picker.state).toBe('picking')
    pickNode('S1')
    expect(picker.state).toBe('picking')
    pickNode()
    expect(await result).toMatchObject({ ok: true })
  })

  it('after its time', async () => {
    make({ limitMs: 30 })
    expect(await picker.start()).toEqual({ ok: false, why: 'timeout' })
    expect(dbg.mode()).toBe('none')
  })

  it('cancelled before the page has answered', async () => {
    dbg.answers['Overlay.enable'] = () => NEVER
    make({ answerMs: 1000 })
    const result = picker.start()
    picker.cancel()
    expect(await result).toEqual({ ok: false, why: 'cancelled' })
    expect(dbg.mode()).toBe('none')
  })

  it('failed, when the protocol is not there', async () => {
    dbg.sendCommand = (() => {
      throw new Error('No target available')
    }) as never
    make()
    expect(await picker.start()).toEqual({ ok: false, why: 'failed' })
    expect(picker.state).toBe('off')
  })
})

describe('one at a time', () => {
  it('a second start is told so; one during the end waits for it', async () => {
    make()
    const first = picker.start()
    expect(await picker.start()).toEqual({ ok: false, why: 'busy' })
    picker.cancel()
    const second = picker.start()
    const third = picker.start()
    expect(await first).toEqual({ ok: false, why: 'cancelled' })
    expect(await third).toEqual({ ok: false, why: 'busy' })
    await settled()
    expect(dbg.mode()).toBe('searchForNode')
    pickNode()
    expect(await second).toMatchObject({ ok: true })
  })
})

describe('a page that never answers', () => {
  it('ends the start, and the mode is left when the page is back', async () => {
    let hangs = true
    for (const m of ['Overlay.enable', 'Overlay.disable', 'Overlay.setInspectMode']) dbg.answers[m] = () => (hangs ? NEVER : {})
    make()
    expect(await picker.start()).toEqual({ ok: false, why: 'failed' })
    expect(dbg.mode()).toBe('none')
    const before = dbg.count('Overlay.disable')
    hangs = false
    dbg.tell('Inspector.targetReloadedAfterCrash')
    expect(dbg.count('Overlay.disable')).toBe(before + 1)
    await new Promise((r) => setTimeout(r, 5))
    // Confirmed: no more of it.
    dbg.tell('Page.frameNavigated', { frame: { id: 'TOP' } })
    expect(dbg.count('Overlay.disable')).toBe(before + 1)
  })

  it('does not take the mode from a new pick with a late retry', async () => {
    dbg.answers['Overlay.disable'] = () => NEVER
    make()
    const first = picker.start()
    await settled()
    picker.cancel()
    await first
    delete dbg.answers['Overlay.disable']
    const second = picker.start()
    await settled()
    dbg.tell('Inspector.targetReloadedAfterCrash')
    expect(dbg.mode()).toBe('searchForNode')
    pickNode()
    expect(await second).toMatchObject({ ok: true })
  })

  it.each(['Page.getFrameTree', 'DOM.resolveNode', 'Runtime.callFunctionOn', 'DOM.getContentQuads', 'Page.getLayoutMetrics'])('ends the reading (%s)', async (method) => {
    make()
    const result = picker.start()
    await settled()
    dbg.answers[method] = () => NEVER
    pickNode()
    expect(await result).toEqual({ ok: false, why: 'failed' })
    expect(dbg.mode()).toBe('none')
  })

  it('a frame that does not answer does not hold up the page', async () => {
    dbg.answers['Overlay.enable'] = (_p, session) => (session ? NEVER : {})
    dbg.answers['Overlay.setInspectMode'] = (p, session) => (session && p.mode === 'none' ? Promise.reject(new Error('gone')) : {})
    make()
    const result = picker.start()
    attach('S1')
    await settled()
    pickNode()
    expect(await result).toMatchObject({ ok: true })
  })
})

describe('the end', () => {
  it('does not wait for the frames, which are let go; the picture does', async () => {
    dbg.answers['Overlay.setInspectMode'] = (p, session) => (session && p.mode === 'none' ? NEVER : {})
    make({ answerMs: 2_000 })
    const result = picker.start()
    await settled()
    attach('S1')
    const at = Date.now()
    picker.cancel()
    expect(await result).toEqual({ ok: false, why: 'cancelled' })
    expect(Date.now() - at).toBeLessThan(500)
    expect(dbg.mode('S1')).toBe('none')
    picker.dispose()

    let marked = true
    const seen: boolean[] = []
    dbg.answers['Overlay.setInspectMode'] = async (p, session) => {
      if (session && p.mode === 'none') await new Promise((r) => setTimeout(r, 300))
      marked = p.mode !== 'none'
      return {}
    }
    make({ capture: async () => (seen.push(marked), Promise.reject(new Error('no picture'))) })
    const next = picker.start()
    await settled()
    attach('S2')
    pickNode()
    await next
    expect(seen).toEqual([false])
  })
})

describe('hostile answers', () => {
  const big = 'x'.repeat(1_000_000)
  it.each([
    ['nothing', undefined],
    ['text', 'x'],
    ['no roots', { ...described, roots: [] }],
    ['roots that are none', { ...described, roots: [null, 5, { chain: 'x' }] }],
    ['a tag that is none', { ...described, tag: 'a onclick=x' }],
    ['too deep', { ...described, roots: Array(500).fill(described.roots[0]) }]
  ])('%s: no element', async (_name, read) => {
    dbg.read = read
    make()
    const result = picker.start()
    await settled()
    pickNode()
    expect(await result).toEqual({ ok: false, why: 'failed' })
  })

  it('wrong types and sizes: a small element', async () => {
    dbg.read = {
      tag: 'button', text: big, caption: {}, attrs: { type: 5, role: [] }, html: big, foreign: 'no', size: 'x', position: [], hints: { id: big, classes: big, data: big },
      roots: [{ kind: 'frame', url: 5, chain: [{ tag: 'button', id: big, classes: [big, 5], attrs: { name: big, href: 7 }, nth: 'x' }, ...Array(10_000).fill(null)] }]
    }
    dbg.checked = 'x'
    dbg.answers['DOM.getContentQuads'] = () => ({ quads: [[big, {}, NaN], 'x'] })
    make({ capture: () => Promise.reject(new Error('not asked')) })
    const result = picker.start()
    await settled()
    pickNode()
    const r = await result
    expect(r).toMatchObject({ ok: true, picture: null, element: { selector: 'button', ambiguous: true, path: '/shop' } })
    expect(JSON.stringify(r).length).toBeLessThan(2_000)
  })

  it('listens to a limited number of frames, and only to frames', async () => {
    make()
    void picker.start()
    await settled()
    attach('W', 'service_worker')
    for (let i = 0; i < 500; i++) attach(`S${i}`)
    expect(new Set(dbg.sent.map((s) => s.session)).size).toBe(31)
    expect(dbg.sent.some((s) => s.session === 'W')).toBe(false)
  })
})

describe('selectors', () => {
  it.each(['r1', ':r1:', '_r_1a_', 'radix-42', 'css-1q2w3e', 'sc-bdVaJa1', 'svelte-1abc', 'Button_root__x7Gh2', 'a1b2c3d4', 'item-123456', 'ember12', 'w-[3px]', 'hover:bg-red', '1st', ''])('%s looks generated', (n) => expect(looksGenerated(n)).toBe(true))
  it.each(['buy', 'btn-primary', 'card__title', 'section2', 'h2', 'navBar', 'col-2', 'step-10', 'video1', 'facade', 'css-grid'])('%s does not', (n) => expect(looksGenerated(n)).toBe(false))

  it('tries names first, then names around it, then the place', () => {
    const chain = [level('li', { nth: 2, classes: ['active', 'mt-4', 'row-item'] }), level('ul', { id: 'radix-1' }), level('div', { id: 'cart' }), level('body'), level('html')]
    expect(selectorsFor(chain)).toEqual([
      'li.row-item',
      'li',
      '#cart li.row-item',
      '#cart li',
      '#cart > ul > li.row-item:nth-of-type(2)',
      '#cart li.row-item:nth-of-type(2)',
      'body > div > ul > li.row-item:nth-of-type(2)'
    ])
    expect(selectorsFor([level('b', { nth: 1 })], true).at(-1)).toBe(':host > b:nth-of-type(1)')
    expect(selectorsFor([])).toEqual([])
  })

  it('offers no selector that would not be kept letter for letter: it would find nothing', () => {
    for (const name of ['Buy  now', 'Buy\u00a0now', 'Buy\u00adnow', 'Buy\u200bnow']) expect(selectorsFor([level('button', { attrs: { 'aria-label': name } })]), name).toEqual(['button'])
    expect(selectorsFor([level('button', { attrs: { 'aria-label': 'Buy now' } })])[0]).toContain('Buy now')
  })

  it('leaves out classes that only say how it looks', () => {
    const looks = ['mt-4', '-mx-2', 'flex', 'text-red-500', 'text-center', 'rounded-lg', 'w-full', 'grid-cols-3', 'max-w-screen', 'top-0', 'bg-white', 'is-open', 'active']
    const said = ['top-bar', 'order-list', 'text-box', 'content-main', 'flex-nav', 'row-item']
    for (const c of looks) expect([c, selectorsFor([level('p', { classes: [c] })])]).toEqual([c, ['p']])
    for (const c of said) expect(selectorsFor([level('p', { classes: [c] })])[0]).toBe(`p.${c}`)
  })

  it('quotes what the page chose', () => {
    expect(selectorsFor([level('input', { attrs: { name: 'a"]\\,*' } })])[0]).toBe('input[name="a\\"]\\\\,*"]')
    expect(selectorsFor([level('a{}', { classes: ['x,y'], attrs: { alt: 'line\nbreak' } })])).toEqual(['*'])
  })
})

describe('the picture', () => {
  const image = (width: number, height: number, png: number, jpeg: (q: number) => number = () => 10): PickImage => ({
    isEmpty: () => width === 0,
    getSize: () => ({ width, height }),
    resize: (o) => image(o.width, o.height, png, jpeg),
    toPNG: () => Buffer.alloc(png),
    toJPEG: (q) => Buffer.alloc(jpeg(q))
  })
  const rect = { x: 0, y: 0, width: 10, height: 10 }
  const take = (i: PickImage): ReturnType<typeof capturePointed> => capturePointed(async () => i, rect)

  it('is at most 800 pixels wide or high', async () => {
    expect(await take(image(3200, 100, 50))).toMatchObject({ mime: 'image/png', width: 800, height: 25 })
    expect(await take(image(1, 8000, 50))).toMatchObject({ width: 1, height: 800 })
    expect(await take(image(300, 200, 50))).toMatchObject({ width: 300, height: 200 })
  })

  it('is a JPEG when a PNG is too large, and nothing when that is too', async () => {
    expect(await take(image(800, 800, 1_000_000, (q) => q * 6_000))).toMatchObject({ mime: 'image/jpeg', data: { length: 360_000 } })
    expect(await take(image(800, 800, 1_000_000, () => 1_000_000))).toBeNull()
  })

  it('is nothing when there is none', async () => {
    expect(await take(image(0, 0, 0))).toBeNull()
    expect(await capturePointed(() => Promise.reject(new Error('gone')), rect)).toBeNull()
    vi.useFakeTimers()
    const never = capturePointed(() => NEVER, rect)
    await vi.advanceTimersByTimeAsync(3_000)
    vi.useRealTimers()
    expect(await never).toBeNull()
  })
})
