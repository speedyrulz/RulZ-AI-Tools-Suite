import { beforeEach, describe, expect, it, vi } from 'vitest'
import { emptyState, noChanges, pathTo, type Adventure, type AdventureJob, type AdventureNode, type AdventureState } from '../src/shared/adventure'

const h = vi.hoisted(() => ({ prefs: new Map<string, unknown>(), toasts: [] as string[] }))
vi.mock('../src/lib/native', () => ({
  isNative: false,
  loadPref: async (key: string, fallback: unknown) => (h.prefs.has(key) ? h.prefs.get(key) : fallback),
  savePref: async (key: string, value: unknown) => (h.prefs.set(key, value), true)
}))
vi.mock('sonner', () => {
  const toast = (m: string): void => void h.toasts.push(m)
  return { toast: Object.assign(toast, { error: toast, info: toast, warning: toast, success: toast }) }
})

import { mapRows, passagePreview } from '../src/lib/adventureMap'
import { link } from '../src/lib/remote'
import { pauseReading, setSpeechEngineForTests, stopReading, useSpeech } from '../src/lib/speech'
import { chipsFor, limitChips, stateChips, MAX_CHIPS } from '../src/lib/stateChips'
import { useAdventure } from '../src/stores/adventure'
import { readIfNew, readPassage, useAutoRead } from '../src/stores/adventureRead'

const state = (inventory: string[] = [], stats: AdventureState['stats'] = {}, flags: string[] = []): AdventureState => ({ inventory, stats, flags })
const node = (id: string, parentId: string | null = null, over: Partial<AdventureNode> = {}): AdventureNode => ({ id, parentId, input: parentId ? { kind: 'action', text: `go ${id}` } : { kind: 'start' }, text: `Text of ${id}.`, choices: [{ id: `${id}-c`, text: 'Secret choice' }], ended: false, changes: noChanges(), state: emptyState(), edited: false, rev: 1, createdAt: 1, ...over })
const adventure = (...nodes: AdventureNode[]): Adventure => ({ format: 1, id: 'a', setup: { title: 'A', genre: '', premise: '', character: '', tone: '', length: 'medium', choiceCount: 3, modelId: null, temperature: null }, nodes: Object.fromEntries((nodes.length ? nodes : [node('one')]).map((n) => [n.id, n])), rootId: 'one', currentId: 'one', rev: 1, createdAt: 1, updatedAt: 1 })
const job = (id: string, resultNodeId: string | null, over: Partial<AdventureJob> = {}): AdventureJob => ({ id, adventureId: 'a', kind: 'play', nodeId: 'one', input: { kind: 'action', text: 'go' }, status: 'choosing', progress: null, text: '', resultNodeId, error: null, warnings: [], startedAt: 1, endedAt: null, ...over })

describe('state chips', () => {
  it('lists added and removed items and facts, and changed, new and removed stats', () => {
    const before = state(['rope', 'Coin'], { Health: 10, Mood: 'wary', Gold: 3 }, ['bridge stands'])
    const after = state(['coin', 'lantern'], { Health: 8, Gold: 3, Luck: 1 }, ['met the ferryman'])
    expect(chipsFor(before, after).map((c) => c.text)).toEqual(['Health 10 → 8', 'Luck 1', '− Mood', '+ lantern', '− rope', '+ met the ferryman', '− bridge stands'])
    expect(chipsFor(before, after)[3].spoken).toBe('Got lantern')
  })
  it('says nothing when only the spelling or the type of a value changed', () => {
    expect(chipsFor(state(['Rope'], { Health: 8 }, ['A']), state(['rope'], { health: '8' }, ['a']))).toEqual([])
  })
  it('compares the first passage with nothing, and later ones with the passage before', () => {
    const one = node('one', null, { state: state(['lantern'], { Health: 10 }) })
    const two = node('two', 'one', { state: state(['lantern'], { Health: 8 }) })
    const adv = adventure(one, two)
    expect(stateChips(adv, one).map((c) => c.text)).toEqual(['Health 10', '+ lantern'])
    expect(stateChips(adv, two).map((c) => c.text)).toEqual(['Health 10 → 8'])
    expect(stateChips(adv, node('lost', 'gone', { state: state(['x']) }))).toEqual([])
  })
  it('limits a long list and counts the rest', () => {
    const chips = chipsFor(emptyState(), state(Array.from({ length: MAX_CHIPS + 5 }, (_, i) => `item ${i}`)))
    const cut = limitChips(chips)
    expect(cut.shown).toHaveLength(MAX_CHIPS)
    expect(cut.more).toBe(5)
    expect(limitChips(chips.slice(0, MAX_CHIPS)).more).toBe(0)
  })
})

describe('map rows', () => {
  it('previews the passage as plain text, marks where the reader is and where the story ends', () => {
    const adv = adventure(node('one', null, { text: '# The quay\n\n**Fog** rolls\nin.' }), node('two', 'one', { ended: true }), node('three', 'one', { createdAt: 2 }))
    const rows = mapRows(adv, pathTo(adv, 'two'))
    expect(rows.map((r) => [r.node.id, r.here, r.node.ended])).toEqual([['one', false, false], ['two', true, true], ['three', false, false]])
    expect(rows[0].preview).toBe('The quay Fog rolls in.')
  })
  it('keeps a long preview short', () => {
    expect(passagePreview('word '.repeat(500)).length).toBeLessThanOrEqual(200)
  })
})

describe('reading passages aloud', () => {
  let spoken: string[][]
  const settle = (): Promise<unknown> => new Promise((r) => setTimeout(r, 0))
  const arrive = (result: AdventureNode, rev = 2): void => useAdventure.getState().change({ id: 'a', rev, nodes: [result] })
  const look = async (): Promise<void> => { readIfNew(); await settle() }
  const start = async (j: AdventureJob): Promise<void> => {
    vi.spyOn(link, 'invoke').mockResolvedValue(j as never)
    await useAdventure.getState().play({ adventureId: 'a', parentId: 'one', input: { kind: 'action', text: 'go' } })
  }

  beforeEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
    stopReading()
    spoken = []
    h.toasts = []
    h.prefs.clear()
    setSpeechEngineForTests({ available: async () => ({ ok: true, maxLength: 4000 }), speak: async (chunks) => (spoken.push(chunks), true), stop: () => undefined })
    useAutoRead.setState({ on: true })
    useAdventure.getState().close()
    useAdventure.setState({ adventure: adventure(), position: 'one', jobs: {}, ownJobs: [], followedJobs: [], otherNode: null, starting: false, toRead: null })
  })

  it('is off until switched on, and the switch is kept', async () => {
    useAutoRead.setState({ on: false })
    await useAutoRead.getState().load()
    expect(useAutoRead.getState().on).toBe(false)
    useAutoRead.getState().set(true)
    useAutoRead.setState({ on: false })
    await useAutoRead.getState().load()
    expect(useAutoRead.getState().on).toBe(true)
  })

  it('reads a passage started here once, the passage only', async () => {
    await start(job('once', null))
    useAdventure.getState().job(job('once', 'two'))
    await look()
    expect(spoken).toEqual([])
    arrive(node('two', 'one'))
    await look()
    await look()
    useAdventure.getState().job(job('once', 'two', { status: 'done' }))
    await look()
    expect(spoken).toEqual([['Text of two.']])
    expect(useSpeech.getState().section).toMatchObject({ id: 'two', label: 'Passage 2', kind: 'adventure' })
    expect(useSpeech.getState().key).toBe('adventure:a')
  })

  it('reads it when the passage arrived before the answer to the start', async () => {
    let answer!: (j: AdventureJob) => void
    vi.spyOn(link, 'invoke').mockImplementation((() => new Promise((r) => { answer = r as (j: AdventureJob) => void })) as typeof link.invoke)
    const play = useAdventure.getState().play({ adventureId: 'a', parentId: 'one', input: { kind: 'action', text: 'go' } })
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('early', 'two'))
    await look()
    expect(spoken).toEqual([])
    answer(job('early', null, { status: 'preparing' }))
    await play
    await look()
    expect(spoken).toEqual([['Text of two.']])
  })

  it('adds the next passage to the reading going on', async () => {
    void readPassage('a', useAdventure.getState().adventure!.nodes.one, 1)
    await settle()
    await start(job('next', null))
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('next', 'two'))
    await look()
    expect(useSpeech.getState().sectionIds).toEqual(['one', 'two'])
    expect(spoken).toHaveLength(1)
  })

  it('reads the next passage itself when the reading before it is paused', async () => {
    void readPassage('a', useAdventure.getState().adventure!.nodes.one, 1)
    await settle()
    pauseReading()
    await start(job('next', null))
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('next', 'two'))
    await look()
    expect(useSpeech.getState()).toMatchObject({ status: 'playing', sectionIds: ['two'] })
    expect(spoken.at(-1)).toEqual(['Text of two.'])
  })

  it('does not finish a passage that Try again replaced', async () => {
    useAdventure.setState({ adventure: adventure(node('one'), node('old', 'one')), position: 'old' })
    void readPassage('a', useAdventure.getState().adventure!.nodes.old, 2)
    await settle()
    await start(job('again', null))
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('again', 'two'))
    await look()
    expect(useSpeech.getState().sectionIds).toEqual(['two'])
  })

  it('a job started here is still this phone’s when the adventure was left and opened again', async () => {
    await start(job('mine', null, { status: 'writing' }))
    useAdventure.getState().close()
    vi.spyOn(link, 'invoke').mockImplementation((async (channel: string) => (channel === 'adventure:jobs' ? [job('mine', null, { status: 'writing' }), job('other', null, { status: 'writing' })] : adventure())) as unknown as typeof link.invoke)
    await useAdventure.getState().open('a')
    expect(useAdventure.getState().ownJobs).toEqual(['mine'])
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('mine', 'two'))
    await look()
    expect(useAdventure.getState()).toMatchObject({ position: 'two', otherNode: null })
    expect(spoken).toEqual([['Text of two.']])
  })

  it('reads nothing on opening, for another device, for new choices or for an edit', async () => {
    vi.spyOn(link, 'invoke').mockImplementation(((channel: string) => Promise.resolve(channel === 'adventure:get' ? adventure() : [job('old', 'one', { status: 'done' })])) as typeof link.invoke)
    await useAdventure.getState().open('a')
    await look()
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('theirs', 'two'))
    await look()
    await useAdventure.getState().move('two')
    await look()
    await start(job('choices', null, { kind: 'retryChoices' }))
    useAdventure.getState().job(job('choices', 'two', { kind: 'retryChoices' }))
    await look()
    arrive(node('two', 'one', { text: 'Edited.', edited: true, rev: 2 }), 3)
    await look()
    expect(spoken).toEqual([])
  })

  it('reads a passage written again with Try again', async () => {
    await start(job('again', null, { kind: 'retryPassage' }))
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('again', 'two', { kind: 'retryPassage' }))
    await look()
    expect(spoken).toHaveLength(1)
  })

  it('drops a passage that was left for another before it arrived', async () => {
    await start(job('left', null))
    useAdventure.getState().job(job('left', 'two'))
    await useAdventure.getState().move('one')
    arrive(node('two', 'one'))
    await look()
    expect(spoken).toEqual([])
  })

  it('does not read later what arrived while the switch was off', async () => {
    useAutoRead.setState({ on: false })
    await start(job('off', null))
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('off', 'two'))
    await look()
    useAutoRead.setState({ on: true })
    await look()
    expect(spoken).toEqual([])
  })

  it('waits paused for a passage that arrives in the background', async () => {
    await start(job('bg', null, { status: 'writing' }))
    vi.stubGlobal('document', { visibilityState: 'hidden' })
    useAdventure.getState().left()
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('bg', 'two'))
    await look()
    expect(spoken).toEqual([])
    expect(useSpeech.getState().status).toBe('paused')
  })

  it('stays quiet when the passage is first heard of after coming back', async () => {
    await start(job('missed', null, { status: 'writing' }))
    useAdventure.getState().left()
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('missed', 'two', { status: 'done' }))
    await look()
    expect(spoken).toEqual([])
    expect(useSpeech.getState().reading).toBe(false)
  })

  it('reads a passage that is still being written when the owner comes back', async () => {
    await start(job('back', null, { status: 'writing' }))
    useAdventure.getState().left()
    useAdventure.getState().job(job('back', null, { status: 'writing', text: 'Fog' }))
    arrive(node('two', 'one'))
    useAdventure.getState().job(job('back', 'two'))
    await look()
    expect(spoken).toHaveLength(1)
  })

  it('says so when there is no voice', async () => {
    setSpeechEngineForTests({ available: async () => ({ ok: false, maxLength: 4000 }), speak: async () => false, stop: () => undefined })
    await readPassage('a', node('one'), 1)
    expect(h.toasts.join()).toMatch(/no voice/)
    await readPassage('a', node('one', null, { text: '  ' }), 1)
  })
})
