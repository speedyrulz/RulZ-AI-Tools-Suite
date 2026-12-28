/// <reference lib="dom" />
// Discover, Basalt packs in the window: the format is part of the search, each format shows its own files, and the texts are
// right for both.
import { act, createElement, type ComponentType } from 'react'
import type { Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { DiscoverChoice, DiscoverRepo, DiscoverRepoFiles, DiscoverSearchRequest, DiscoverVerdict } from '../src/shared/discover'
import { miniDom, type MiniNode } from './helpers/miniDom'

const calls: { channel: string; args: unknown[] }[] = []
let answers: Record<string, (...args: unknown[]) => unknown> = {}

vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
vi.stubGlobal('window', {
  addEventListener: () => undefined,
  removeEventListener: () => undefined,
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      calls.push({ channel, args })
      return answers[channel]?.(...args) ?? null
    },
    on: () => () => undefined
  }
})
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))

const { useDiscover, verdictKey } = await import('../src/renderer/src/stores/discover')

const REV = 'r'.repeat(40)
const repo = (id: string): DiscoverRepo => ({ id, author: id.split('/')[0], name: id.split('/')[1], downloads: 1, likes: 1, lastModified: null, gated: false, private: false })
const choice = (path: string, over: Partial<DiscoverChoice> = {}): DiscoverChoice => ({
  id: path, label: path.replace(/\.\w+$/, ''), quantization: null, folder: '', files: [{ path, name: path, sizeBytes: 1000, sha256: null }], sizeBytes: 1000,
  complete: true, missing: [], suggestedExtras: [], onDisk: false, ...(path.endsWith('.basalt') ? { engine: 'basalt' as const } : {}), ...over
})
const filesOf = (id: string, ...paths: string[]): DiscoverRepoFiles => ({ repo: id, revision: REV, gated: false, private: false, choices: paths.map((p) => choice(p)), extras: [] })
const searches = (): DiscoverSearchRequest[] => calls.filter((c) => c.channel === 'discover:search').map((c) => c.args[0] as DiscoverSearchRequest)

beforeEach(() => {
  calls.length = 0
  answers = { 'discover:search': () => ({ repos: [], nextCursor: null }), 'discover:downloads': () => [] }
  useDiscover.setState(useDiscover.getInitialState(), true)
})

describe('the format of the search', () => {
  it('goes with the request and its next pages', async () => {
    answers['discover:search'] = (req) => ((req as DiscoverSearchRequest).cursor ? { repos: [repo('a/two')], nextCursor: null } : { repos: [repo('a/one')], nextCursor: 'c1' })
    useDiscover.getState().setFormat('basalt')
    // Nothing was searched for yet, so choosing a format does not start a search.
    expect(calls).toEqual([])
    await useDiscover.getState().search()
    await useDiscover.getState().search(true)
    expect(searches()).toEqual([
      { query: '', sort: 'downloads', format: 'basalt', cursor: null },
      { query: '', sort: 'downloads', format: 'basalt', cursor: 'c1' }
    ])
  })

  it('searches again when it changes, also while the first search still runs, and drops the late list of the other format', async () => {
    let release!: (v: unknown) => void
    answers['discover:search'] = (req) => ((req as DiscoverSearchRequest).format === 'basalt' ? { repos: [repo('a/pack')], nextCursor: null } : new Promise((r) => (release = r)))
    useDiscover.getState().setQuery('qwen')
    const slow = useDiscover.getState().search()
    useDiscover.getState().setFormat('basalt')
    await vi.waitFor(() => expect(useDiscover.getState().searching).toBe(false))
    release({ repos: [repo('a/gguf')], nextCursor: null })
    await slow
    expect(useDiscover.getState().repos.map((r) => r.id)).toEqual(['a/pack'])
    expect(searches().map((r) => [r.query, r.format])).toEqual([['qwen', undefined], ['qwen', 'basalt']])
    useDiscover.getState().setFormat('basalt') // The same one: no search.
    expect(searches()).toHaveLength(2)
  })

  it('closes a repository without files of the new format, and keeps one that has both', async () => {
    answers['discover:repo'] = (id) => (id === 'a/both' ? filesOf('a/both', 'm.gguf', 'm.basalt') : filesOf('a/gguf', 'm.gguf'))
    await useDiscover.getState().selectRepo('a/gguf')
    useDiscover.getState().setFormat('basalt')
    expect(useDiscover.getState()).toMatchObject({ selected: null, files: null })
    await useDiscover.getState().selectRepo('a/both')
    useDiscover.getState().setFormat('gguf')
    expect(useDiscover.getState().selected).toBe('a/both')
  })
})

describe('the page', () => {
  let box: MiniNode
  let root: Root
  const text = (): string => box.textContent
  const settled = (): Promise<void> => act(async () => new Promise((r) => setTimeout(r, 0)))
  const download = (): MiniNode | undefined => box.all((n) => n.nodeName === 'BUTTON' && n.textContent.trim() === 'Download')[0]
  const radio = (label: string): MiniNode => box.all((n) => n.getAttribute('role') === 'radio' && n.textContent === label)[0]

  beforeEach(async () => {
    box = miniDom()
    const { createRoot } = await import('react-dom/client')
    root = createRoot(box as unknown as Element)
    // Components are not part of this project's type check, so their path is not a literal here.
    const page = '../src/renderer/src/pages/DiscoverPage.tsx'
    const { DiscoverPage } = (await import(/* @vite-ignore */ page)) as { DiscoverPage: ComponentType }
    await act(async () => root.render(createElement(DiscoverPage)))
  })
  afterEach(() => act(async () => root.unmount()))

  it('starts with GGUF and its texts, and has its own texts for packs', async () => {
    const field = (): string | null => box.all((n) => n.nodeName === 'INPUT')[0].getAttribute('aria-label')
    expect(radio('GGUF').getAttribute('aria-checked')).toBe('true')
    expect(field()).toBe('Search Hugging Face GGUF models')
    expect(text()).toContain('Search Hugging Face for GGUF models, or browse the most popular repositories.')
    expect(text()).not.toContain('Packs run on the Basalt engine')

    await act(async () => radio('Basalt').click())
    expect(field()).toBe('Search Hugging Face Basalt packs')
    expect(text()).toContain('Packs run on the Basalt engine, which is set up in Settings and needs an RTX 50-series card.')
    expect(text()).not.toContain('GGUF models')
    await act(async () => box.button('Browse popular models')!.click())
    await settled()
    expect(searches()).toEqual([{ query: '', sort: 'downloads', format: 'basalt', cursor: null }])
    expect(text()).toContain('No Basalt packs found.')
  })

  it('shows only the files of the chosen format, and no llama.cpp extras for a pack', async () => {
    answers['discover:repo'] = () => ({
      ...filesOf('a/both', 'm-one.basalt', 'm-two.gguf'),
      extras: [{ path: 'mmproj-F16.gguf', name: 'mmproj-F16.gguf', sizeBytes: 5, sha256: null, kind: 'mmproj', folder: '' }]
    })
    await act(async () => useDiscover.getState().selectRepo('a/both'))
    expect(text()).toContain('1 quantization')
    expect(text()).toContain('m-two')
    expect(text()).toContain('mmproj-F16.gguf')
    expect(text()).not.toContain('m-one')

    await act(async () => radio('Basalt').click())
    expect(text()).toContain('1 pack')
    expect(text()).toContain('m-one')
    expect(text()).not.toContain('m-two')
    expect(text()).not.toContain('mmproj')
    await act(async () => download()!.click())
    expect(calls.find((c) => c.channel === 'discover:download')?.args[0]).toEqual({ repo: 'a/both', revision: REV, choiceId: 'm-one.basalt', extras: [] })
  })

  it('says that a repository tagged basalt has no pack, and that its GGUF files are in the other list', async () => {
    answers['discover:repo'] = (id) => (id === 'a/lora' ? filesOf('a/lora') : filesOf('a/gguf', 'm.gguf'))
    await act(async () => radio('Basalt').click())
    await act(async () => useDiscover.getState().selectRepo('a/lora'))
    expect(text()).toContain('No .basalt files found in this repository')
    expect(text()).not.toContain('It has GGUF files')
    expect(download()).toBeUndefined()
    await act(async () => useDiscover.getState().selectRepo('a/gguf'))
    expect(text()).toContain('It has GGUF files: choose GGUF above to see them.')
    expect(download()).toBeUndefined()
    await act(async () => radio('GGUF').click())
    expect(download()).toBeDefined()
    await act(async () => useDiscover.getState().selectRepo('a/lora'))
    expect(text()).toContain('No GGUF model files found in this repository.')
  })

  it('shows what is known about a pack without calling it a fit', async () => {
    answers['discover:repo'] = () => ({ ...filesOf('a/pack'), choices: [choice('m-01.basalt', { label: 'm', files: ['m-01.basalt', 'm-02.basalt'].map((n) => ({ path: n, name: n, sizeBytes: 500, sha256: null })) }), choice('n.basalt')] })
    await act(async () => radio('Basalt').click())
    await act(async () => useDiscover.getState().selectRepo('a/pack'))
    expect(text()).toContain('2 packs')
    expect(text()).toContain('2 files')
    const verdict = (choiceId: string, state: DiscoverVerdict['state'], reason: string): DiscoverVerdict => ({ repo: 'a/pack', revision: REV, choiceId, state, reason, basis: 'header', estimate: null, modelBytes: 1, freeVramBytes: null, totalVramBytes: null, contextLength: null, architecture: null, layers: null, checkedAt: 1 })
    await act(async () =>
      useDiscover.setState({
        verdicts: {
          [verdictKey('a/pack', REV, 'm-01.basalt')]: { status: 'ready', verdict: verdict('m-01.basalt', 'afterDownload', 'Basalt runs on your card.') },
          [verdictKey('a/pack', REV, 'n.basalt')]: { status: 'ready', verdict: verdict('n.basalt', 'cannotRun', 'No card.') }
        }
      })
    )
    expect(text()).toContain('Fit known after downloadBasalt runs on your card.')
    expect(text()).toContain("Can't run hereNo card.")
    expect(text()).not.toContain('estimated from file size')
  })
})
