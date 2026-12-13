import { beforeEach, describe, expect, it, vi } from 'vitest'
import { toast } from 'sonner'
import { childrenOf, emptyState, noChanges, pathTo, type Adventure, type AdventureJob, type AdventureNode } from '../src/shared/adventure'
import { link } from '../src/lib/remote'
import { useAdventure } from '../src/stores/adventure'
import * as helpers from '../src/components/adventure/editHelpers'
import * as mapLib from '../src/lib/adventureMap'

const node = (id: string, parentId: string | null = null, createdAt = 1): AdventureNode => ({ id, parentId, input: parentId ? { kind: 'action', text: `go ${id}` } : { kind: 'start' }, text: id, choices: [], ended: false, changes: noChanges(), state: emptyState(), edited: false, rev: 1, createdAt })
const adventure = (): Adventure => ({ format: 1, id: 'a', setup: { title: 'A', genre: '', premise: '', character: '', tone: '', length: 'medium', choiceCount: 3, modelId: null, temperature: null }, nodes: { one: node('one') }, rootId: 'one', currentId: 'one', rev: 1, createdAt: 1, updatedAt: 1 })
const job = (id: string): AdventureJob => ({ id, adventureId: 'a', kind: 'play', nodeId: 'one', input: { kind: 'action', text: 'go' }, status: 'writing', progress: null, text: '', resultNodeId: null, error: null, warnings: [], startedAt: 1, endedAt: null })

describe('adventure audit', () => {
  beforeEach(() => { vi.restoreAllMocks(); useAdventure.getState().close(); useAdventure.setState({ adventure: adventure(), position: 'one', list: [], jobs: {}, ownJobs: [], followedJobs: [], otherNode: null, starting: false }) })

  it('V3: refresh keeps a job that started after the snapshot and whose event came first', async () => {
    let resolveJobs!: (value: AdventureJob[]) => void
    const listing = new Promise<AdventureJob[]>((resolve) => { resolveJobs = resolve })
    vi.spyOn(link, 'invoke').mockImplementation(((channel: string) =>
      channel === 'adventure:get' ? Promise.resolve(adventure()) : listing) as typeof link.invoke)
    const refresh = useAdventure.getState().refresh()
    useAdventure.getState().job(job('late'))
    resolveJobs([])
    await refresh
    expect(useAdventure.getState().jobs.late).toBeDefined()
  })

  it('V1: a conflict toast does not tell the author to reopen Edit, because the sheet stays open', async () => {
    const error = vi.spyOn(toast, 'error').mockImplementation(() => '' as never)
    vi.spyOn(link, 'invoke').mockImplementation(((channel: string) =>
      channel === 'adventure:edit' ? Promise.reject(new Error('conflict')) : channel === 'adventure:get' ? Promise.resolve(adventure()) : Promise.resolve([])) as typeof link.invoke)
    expect(await useAdventure.getState().edit({ adventureId: 'a', nodeId: 'one', rev: 1, text: 'mine' })).toBe('conflict')
    expect(error).toHaveBeenCalledTimes(1)
    expect(String(error.mock.calls[0][0])).not.toMatch(/Open Edit again/)
  })

  it('V1/V2: a save guard runs one save at a time, so a double tap sends one request', async () => {
    const guard = helpers.createSaveGuard()
    let finish!: (value: string) => void
    const send = vi.fn(() => new Promise<string>((resolve) => { finish = resolve }))
    const first = guard.run(send)
    const second = guard.run(send)
    expect(guard.busy).toBe(true)
    expect(await second).toBeUndefined()
    finish('ok')
    expect(await first).toBe('ok')
    expect(send).toHaveBeenCalledTimes(1)
    expect(guard.busy).toBe(false)
    await guard.run(async () => 'again')
    expect(guard.busy).toBe(false)
  })

  it('V1/V2: a save guard frees itself after a failed save', async () => {
    const guard = helpers.createSaveGuard()
    await expect(guard.run(async () => { throw new Error('x') })).rejects.toThrow('x')
    expect(guard.busy).toBe(false)
  })

  it('P2: the map rows follow childrenOf order for every node and mark the path', () => {
    const adv = adventure()
    // Branches, equal createdAt (id order decides) and an out-of-order insert.
    const spec: [string, string, number][] = [['b', 'one', 5], ['a', 'one', 5], ['c', 'one', 2], ['d', 'a', 9], ['e', 'a', 1], ['f', 'e', 3], ['g', 'c', 7]]
    for (const [id, parent, at] of spec) adv.nodes[id] = node(id, parent, at)
    const path = pathTo(adv, 'f')
    const rows = mapLib.mapRows(adv, path)
    const expected: string[] = []
    const walk = (id: string): void => { expected.push(id); for (const child of childrenOf(adv, id)) walk(child.id) }
    walk('one')
    expect(rows.map((row) => row.node.id)).toEqual(expected)
    const depth = (id: string): number => path.length ? pathTo(adv, id).length - 1 : 0
    for (const row of rows) {
      expect(row.depth).toBe(depth(row.node.id))
      expect(row.inPath).toBe(path.some((p) => p.id === row.node.id))
    }
    expect(mapLib.mapRows({ ...adv, rootId: null }, [])).toEqual([])
  })
})
