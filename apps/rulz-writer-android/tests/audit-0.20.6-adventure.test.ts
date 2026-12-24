import { beforeEach, describe, expect, it, vi } from 'vitest'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { toast } from 'sonner'
import { emptyState, noChanges, type Adventure, type AdventureJob, type AdventureNode } from '../src/shared/adventure'
import { link } from '../src/lib/remote'
import { useAdventure } from '../src/stores/adventure'
vi.mock('../src/components/ui', async (orig) => ({ ...(await orig<object>()), Sheet: ({ children }: { children: unknown }) => children }))
import { enterCreated } from '../src/pages/Adventures'
import { useUi } from '../src/stores/ui'
import { MapSheet } from '../src/components/adventure/PlaySheets'

const node = (id: string, parentId: string | null, at: number): AdventureNode => ({ id, parentId, input: parentId ? { kind: 'action', text: `go ${id}` } : { kind: 'start' }, text: id, choices: [], ended: false, changes: noChanges(), state: emptyState(), edited: false, rev: 1, createdAt: at })
const adventure = (n = 1): Adventure => ({ format: 1, id: 'a', setup: { title: 'A', genre: '', premise: '', character: '', tone: '', length: 'medium', choiceCount: 3, modelId: null, temperature: null }, nodes: Object.fromEntries(Array.from({ length: n }, (_, i) => [`n${i}`, node(`n${i}`, i ? `n${i - 1}` : null, i)])), rootId: 'n0', currentId: 'n0', rev: 1, createdAt: 1, updatedAt: 1 })
const job = (over: Partial<AdventureJob>): AdventureJob => ({ id: 'j', adventureId: 'a', kind: 'play', nodeId: 'n0', input: { kind: 'action', text: 'open the door' }, status: 'preparing', progress: null, text: '', resultNodeId: null, error: null, warnings: [], startedAt: 1, endedAt: null, ...over })

describe('adventures', () => {
  beforeEach(() => { vi.restoreAllMocks(); useAdventure.getState().close() })
  it('map: a 40-passage story keeps its rows inside a 360 px phone', () => {
    const adv = adventure(40)
    const html = renderToStaticMarkup(createElement(MapSheet, { open: true, adventure: adv, path: [], onClose: () => undefined, onMove: () => undefined }))
    const pads = [...html.matchAll(/padding-left:(\d+)px/g)].map((m) => Number(m[1]))
    expect(pads).toHaveLength(40)
    expect(Math.max(...pads)).toBeLessThan(250)
  })
  it('a typed action whose job fails while the list is shown is told when the adventure is opened again', async () => {
    const error = vi.spyOn(toast, 'error').mockImplementation(() => '' as never)
    let jobs: AdventureJob[] = []
    vi.spyOn(link, 'invoke').mockImplementation((async (c: string) => c === 'adventure:get' ? adventure() : c === 'adventure:jobs' ? jobs : c === 'adventure:play' ? job({}) : undefined) as never)
    const s = useAdventure.getState()
    await s.open('a')
    await s.play({ adventureId: 'a', parentId: 'n0', input: { kind: 'action', text: 'open the door' } })
    s.close()
    jobs = [job({ status: 'error', error: 'No model is loaded.' })]
    s.job(jobs[0])
    await s.open('a')
    expect({ toasts: error.mock.calls.map((c) => c[0]), back: useAdventure.getState().failedAction }).toEqual({ toasts: ['No model is loaded.'], back: 'open the door' })
  })
  it('another computer does not show the adventures of the one before', async () => {
    useAdventure.setState({ list: [{ id: 'a', title: 'Of computer A' }] as never })
    useAdventure.getState().reset() // what App does with this store when another computer is chosen
    vi.spyOn(link, 'invoke').mockRejectedValue(new Error('That is not available from the phone.'))
    await useAdventure.getState().load()
    expect(useAdventure.getState().list).toEqual([])
  })
  it('an adventure created after its page was left does not take over the screen', () => {
    vi.spyOn(toast, 'info').mockImplementation(() => '' as never)
    vi.spyOn(link, 'invoke').mockResolvedValue([] as never)
    useUi.setState({ view: 'workspace' })
    expect(enterCreated(adventure(), false)).toBe(false)
    expect([useUi.getState().view, useAdventure.getState().adventure]).toEqual(['workspace', null])
    // Left and opened again: another setup is being typed there.
    useUi.setState({ view: 'adventure-new' })
    expect(enterCreated(adventure(), false)).toBe(false)
    expect(useUi.getState().view).toBe('adventure-new')
    expect(enterCreated(adventure(), true)).toBe(true)
    expect([useUi.getState().view, useAdventure.getState().adventure?.id]).toEqual(['adventure-play', 'a'])
  })
})
