// @vitest-environment happy-dom
// Slice J: the block boxes (BlockPicker, blockPickerModel) and Browse for a path (BrowseButton, BrowseDialog, pathBrowseModel).
import { act, createElement, StrictMode } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { BlockPicker } from './BlockPicker'
import { BrowseButton, BrowseDialog } from './PathBrowse'
import { Ctx, type TrainCtx } from './trainCtx'
import { draftStore } from './trainData'
import { draftFixture } from './trainFixtures'
import { countText, formatBlocks, inverted, parseBlocks, PRESETS, selectionOf, textOfPreset, textOfSelection, toggled } from './blockPickerModel'
import { chosenText, emptyText, humanSize, pathKindOf } from './pathBrowseModel'
import { forgetLocal } from './useDatasets'

;(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true

describe('block text (the classic parse_blocks and format_blocks)', () => {
  it('reads what the trainer reads', () => {
    expect(parseBlocks('', 10)).toBeNull()
    expect(parseBlocks(' ALL ', 10)).toBeNull()
    expect(parseBlocks('*', 10)).toBeNull()
    expect(parseBlocks('6-13', 28)).toEqual([6, 7, 8, 9, 10, 11, 12, 13])
    expect(parseBlocks('13-6', 28)).toHaveLength(8)
    expect(parseBlocks('10-31,40', 50)).toHaveLength(23)
    expect(parseBlocks('even', 5)).toEqual([0, 2, 4])
    expect(parseBlocks('odd', 5)).toEqual([1, 3])
    expect(parseBlocks('none', 5)).toEqual([])
    expect(parseBlocks('1;3', 5)).toEqual([1, 3])
    expect(parseBlocks('0-99', 4)).toEqual([0, 1, 2, 3])
    expect(parseBlocks('7', 4)).toEqual([])
    expect(parseBlocks('a', 4)).toBe('bad')
    expect(parseBlocks('3-', 4)).toBe('bad')
    expect(parseBlocks('-3', 4)).toBe('bad')
  })
  it('writes the compact text', () => {
    expect(formatBlocks([0, 1, 2, 3, 5, 7, 8])).toBe('0-3,5,7-8')
    expect(formatBlocks([])).toBe('none')
    expect(textOfSelection(new Set([6, 7, 8, 9, 10, 11, 12, 13]), 28)).toBe('6-13')
    expect(textOfSelection(new Set([0, 1, 2]), 3)).toBe('')
  })
  it('presets and invert follow the classic buttons; All says "all"', () => {
    const t = (id: string, n: number) => textOfPreset(PRESETS.find((p) => p.id === id)!.pick(n), n)
    expect(t('all', 28)).toBe('all')
    expect(t('none', 28)).toBe('none')
    expect(t('first', 28)).toBe('0-13')
    expect(t('second', 28)).toBe('14-27')
    expect(t('middle', 28)).toBe('7-20')
    expect(t('even', 6)).toBe('0,2,4')
    expect(t('odd', 6)).toBe('1,3,5')
    expect(textOfPreset(inverted(new Set([0, 1]), 4), 4)).toBe('2-3')
  })
  it('a tick writes the text, boxes follow the text', () => {
    const all = selectionOf('', 4)!
    expect(toggled(all, 2, false, 4)).toBe('0-1,3')
    expect(toggled(new Set([0, 1, 3]), 2, true, 4)).toBe('')
    expect(selectionOf('even', 4)).toEqual(new Set([0, 2]))
    expect(selectionOf('zz', 4)).toBeNull()
    expect(countText(new Set([1]), 4)).toBe('1 of 4 blocks')
  })
})

describe('path browse texts', () => {
  it('are the classic ones', () => {
    expect(humanSize(812)).toBe('812 B')
    expect(humanSize(1536)).toBe('1.5 KB')
    expect(emptyText('file', false, ['.safetensors'])).toBe('No .safetensors files here')
    expect(emptyText('file', true, ['.safetensors'])).toBe('Empty folder')
    expect(emptyText('dir', false, null)).toBe('Empty folder')
    expect(chosenText('file', '/a', null)).toBe('No file selected')
    expect(pathKindOf('folder')).toBe('dir')
    expect(pathKindOf('text')).toBeNull()
  })
})

let root: Root | null = null
let host: HTMLElement | null = null
const flush = () => act(async () => { for (let i = 0; i < 20; i++) await Promise.resolve() })
async function mount(el: ReturnType<typeof createElement>): Promise<void> {
  host = document.createElement('div')
  document.body.appendChild(host)
  root = createRoot(host)
  await act(async () => { root!.render(el) })
  await flush()
}
afterEach(async () => {
  if (root) await act(async () => { root!.unmount() })
  root = null
  host?.remove()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  forgetLocal()
})

function ctxWith(text: string, blocks: number | undefined): TrainCtx {
  const d = draftFixture()
  return { schema: null, layout: null as never, draft: { ...d, values: { ...d.values, lora_blocks: text }, fields: { ...d.fields, lora_blocks: { blocks } } }, shown: {}, marks: {}, options: null, changed: new Set(), unsent: {}, epochs: {}, resetting: {} }
}
const boxes = () => Array.from(document.querySelectorAll<HTMLElement>('.bp__grid [role="checkbox"]'))
const press = (el: Element) => act(async () => { (el as HTMLElement).click() })

describe('BlockPicker', () => {
  it('shows one box per block, ticked by the text, and writes the classic text', async () => {
    const set = vi.spyOn(draftStore, 'set').mockImplementation(() => undefined)
    await mount(createElement(Ctx.Provider, { value: ctxWith('6-13', 28) }, createElement(BlockPicker, { k: 'lora_blocks', disabled: false })))
    expect(boxes()).toHaveLength(28)
    expect(boxes().filter((b) => b.getAttribute('aria-checked') === 'true')).toHaveLength(8)
    await press(boxes()[14])
    expect(set).toHaveBeenLastCalledWith('lora_blocks', '6-14')
    await press(boxes()[6])
    expect(set).toHaveBeenLastCalledWith('lora_blocks', '7-13')
    const btn = (name: string) => Array.from(document.querySelectorAll('.bp__presets button')).find((b) => b.textContent === name)!
    await press(btn('All'))
    expect(set).toHaveBeenLastCalledWith('lora_blocks', 'all')
    await press(btn('Second half'))
    expect(set).toHaveBeenLastCalledWith('lora_blocks', '14-27')
    await press(btn('Invert'))
    expect(set).toHaveBeenLastCalledWith('lora_blocks', '0-5,14-27')
  })
  it('an empty text is every block ticked; no count from the server is no boxes; disabled switches them off', async () => {
    vi.spyOn(draftStore, 'set').mockImplementation(() => undefined)
    await mount(createElement(Ctx.Provider, { value: ctxWith('', 4) }, createElement(BlockPicker, { k: 'lora_blocks', disabled: true })))
    expect(boxes().every((b) => b.getAttribute('aria-checked') === 'true' && (b as HTMLButtonElement).disabled)).toBe(true)
    await act(async () => { root!.render(createElement(Ctx.Provider, { value: ctxWith('', undefined) }, createElement(BlockPicker, { k: 'lora_blocks', disabled: false }))) })
    expect(document.querySelector('.bp')).toBeNull()
  })
  it('a text that cannot be read leaves the boxes as they were', async () => {
    vi.spyOn(draftStore, 'set').mockImplementation(() => undefined)
    const el = (t: string) => createElement(Ctx.Provider, { value: ctxWith(t, 6) }, createElement(BlockPicker, { k: 'lora_blocks', disabled: false }))
    await mount(el('0-1'))
    await act(async () => { root!.render(el('0-')) })
    expect(boxes().filter((b) => b.getAttribute('aria-checked') === 'true')).toHaveLength(2)
  })
})

interface Call { path: string; body: Record<string, unknown> }
function server(answer: (c: Call) => { status: number; body: unknown }): Call[] {
  const calls: Call[] = []
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const c = { path: String(url), body: init?.body ? JSON.parse(String(init.body)) : {} }
    if (c.path !== '/api/v1/settings') calls.push(c)
    const r = c.path === '/api/v1/settings' ? { status: 200, body: { local: false, native_dialog: false } } : answer(c)
    return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) } as Response
  })
  return calls
}
const listing = (path: string, over: Record<string, unknown> = {}) => ({
  path, parent: '/', folders: [{ name: 'sub', path: `${path}/sub` }], files: [{ name: 'a.safetensors', path: `${path}/a.safetensors`, size: 2048 }],
  error: '', limit: 2000, limited: false, types: ['.safetensors'], all: false, shortcuts: [{ name: 'models', path: '/models' }], ...over
})

describe('the in-page browser', () => {
  it('lists, opens a folder, picks a file and gives the box its value', async () => {
    const calls = server((c) => (c.path.endsWith('/choose') ? { status: 200, body: { path: '/app/models/a.safetensors', value: 'models/a.safetensors' } } : { status: 200, body: listing(String(c.body.path ?? '/app/models')) }))
    const picked: string[] = []
    await mount(createElement(BrowseDialog, { kind: 'file', initial: 'models/x.safetensors', onPick: (v: string) => picked.push(v), onClose: () => undefined }))
    expect(calls[0]).toEqual({ path: '/api/v1/browse/list', body: { kind: 'file', initial: 'models/x.safetensors', all: false } })
    const rows = () => Array.from(document.querySelectorAll<HTMLElement>('.pbd__row'))
    expect(rows().map((r) => r.textContent)).toEqual(['sub', 'a.safetensors2.0 KB'])
    const select = () => Array.from(document.querySelectorAll<HTMLButtonElement>('.rz-dialog__foot button')).find((b) => b.textContent === 'Select')!
    expect(select().disabled).toBe(true)
    await press(rows()[1])
    expect(select().disabled).toBe(false)
    await press(select())
    expect(calls.at(-1)).toEqual({ path: '/api/v1/browse/choose', body: { kind: 'file', path: '/app/models/a.safetensors' } })
    expect(picked).toEqual(['models/a.safetensors'])
  })
  it('lists under React StrictMode too (setup, cleanup, setup leaves the dialog alive)', async () => {
    server((c) => ({ status: 200, body: listing(String(c.body.path ?? '/app/models')) }))
    await mount(createElement(StrictMode, null, createElement(BrowseDialog, { kind: 'file', initial: '', onPick: () => undefined, onClose: () => undefined })))
    expect(document.querySelectorAll('.pbd__row')).toHaveLength(2)
  })
  it('All files asks again; a folder that cannot be listed says why and keeps the list', async () => {
    let fail = false
    const calls = server((c) => (fail ? { status: 404, body: { error: 'not_found', message: 'Not a folder: /nope' } } : { status: 200, body: listing('/app/models', { all: c.body.all === true }) }))
    await mount(createElement(BrowseDialog, { kind: 'file', initial: '', onPick: () => undefined, onClose: () => undefined }))
    await press(document.querySelector('[role="switch"]')!)
    expect(calls.at(-1)!.body).toMatchObject({ kind: 'file', all: true, path: '/app/models' })
    fail = true
    await press(document.querySelectorAll('.pbd__short button')[0])
    expect(document.querySelector('.pbd__msg')!.textContent).toContain('Not a folder: /nope')
    expect(document.querySelectorAll('.pbd__row')).toHaveLength(2)
  })
  it('a folder pick selects the folder shown', async () => {
    const calls = server((c) => (c.path.endsWith('/choose') ? { status: 200, body: { path: '/app/out', value: 'out' } } : { status: 200, body: listing('/app/out', { files: [], types: null }) }))
    const picked: string[] = []
    await mount(createElement(BrowseDialog, { kind: 'dir', initial: '', onPick: (v: string) => picked.push(v), onClose: () => undefined }))
    expect(document.querySelector('[role="switch"]')).toBeNull()
    await press(Array.from(document.querySelectorAll('.rz-dialog__foot button')).find((b) => b.textContent === 'Select this folder')!)
    expect(calls.at(-1)!.body).toEqual({ kind: 'dir', path: '/app/out' })
    expect(picked).toEqual(['out'])
  })
})

describe('the Browse button', () => {
  it('opens the in-page browser for a viewer that is not on this PC', async () => {
    server(() => ({ status: 200, body: listing('/app') }))
    await mount(createElement(BrowseButton, { kind: 'file', label: 'VAE file', value: '', onPick: () => undefined }))
    const b = document.querySelector<HTMLButtonElement>('[aria-label="Browse for VAE file"]')!
    expect(b.title).toBe("Browse the server's files")
    await press(b)
    expect(document.querySelector('.pbd')).not.toBeNull()
  })
  it('uses the native dialog on this PC, and the page browser when the server has no dialog', async () => {
    const answers: { status: number; body: unknown }[] = [{ status: 200, body: { picked: true, path: 'x', value: 'models/v.safetensors' } }, { status: 200, body: { picked: false, path: '', value: '' } }, { status: 503, body: { error: 'no_dialog', message: 'none' } }]
    const calls: string[] = []
    vi.stubGlobal('fetch', async (url: string) => {
      calls.push(String(url))
      const r = url === '/api/v1/settings' ? { status: 200, body: { local: true, native_dialog: true } } : url.endsWith('/pick') ? answers.shift()! : { status: 200, body: listing('/app') }
      return { ok: r.status < 400, status: r.status, text: async () => JSON.stringify(r.body) } as Response
    })
    const picked: string[] = []
    await mount(createElement(BrowseButton, { kind: 'dir', label: 'Tokenizer folder', value: 'a', onPick: (v: string) => picked.push(v) }))
    const b = () => document.querySelector<HTMLButtonElement>('[aria-label="Browse for Tokenizer folder"]')!
    expect(b().title).toBe('Browse')
    await press(b())
    expect(picked).toEqual(['models/v.safetensors'])
    await press(b())
    expect(picked).toHaveLength(1)
    expect(document.querySelector('.pbd')).toBeNull()
    await press(b())
    await flush()
    expect(document.querySelector('.pbd')).not.toBeNull()
    expect(calls.filter((c) => c.endsWith('/pick'))).toHaveLength(3)
  })
})
