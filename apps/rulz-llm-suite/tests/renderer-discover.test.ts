// The Discover store: search paging, stale replies, verdict caching and the live download list, with a fake window.rulz.
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { DiscoverDownload, DiscoverRepo, DiscoverRepoFiles, DiscoverVerdict } from '../src/shared/discover'

type Listener = (payload: unknown) => void
const listeners = new Map<string, Listener>()
const calls: { channel: string; args: unknown[] }[] = []
let answers: Record<string, (...args: unknown[]) => unknown> = {}

vi.stubGlobal('window', {
  rulz: {
    invoke: async (channel: string, ...args: unknown[]) => {
      calls.push({ channel, args })
      const fn = answers[channel]
      if (!fn) throw new Error(`no answer for ${channel}`)
      return fn(...args)
    },
    on: (channel: string, l: Listener) => {
      listeners.set(channel, l)
      return () => listeners.delete(channel)
    }
  }
})
vi.mock('sonner', () => ({ toast: { error: vi.fn() } }))

const { useDiscover, verdictKey, isActiveDownload } = await import('../src/renderer/src/stores/discover')

const repo = (id: string): DiscoverRepo => ({ id, author: id.split('/')[0], name: id.split('/')[1], downloads: 1, likes: 1, lastModified: null, gated: false, private: false })
const dl = (over: Partial<DiscoverDownload> = {}): DiscoverDownload => ({
  id: 'd1', repo: 'a/b', revision: 'r', path: 'x.gguf', name: 'x.gguf', role: 'model', group: 'x.gguf', localPath: 'C:\\LLM\\a\\b\\x.gguf', state: 'downloading',
  bytesDone: 5, bytesTotal: 10, speedBps: 1, verifiedBytes: 0, connections: 4, error: null, note: null, verified: null, createdAt: 1, ...over
})
const files = (over: Partial<DiscoverRepoFiles> = {}): DiscoverRepoFiles => ({ repo: 'a/b', revision: 'r'.repeat(40), gated: false, private: false, choices: [], extras: [], ...over })

beforeEach(() => {
  calls.length = 0
  answers = {}
  useDiscover.setState({ query: '', sort: 'downloads', repos: [], nextCursor: null, searching: false, searchError: null, searched: false, selected: null, files: null, filesLoading: false, filesError: null, verdicts: {}, downloads: [] })
})

describe('search', () => {
  it('searches with the query and sort, then adds the next page without duplicates', async () => {
    answers['discover:search'] = (req) => {
      const r = req as { cursor: string | null }
      return r.cursor ? { repos: [repo('a/two'), repo('a/three')], nextCursor: null } : { repos: [repo('a/one'), repo('a/two')], nextCursor: 'c1' }
    }
    const s = useDiscover.getState()
    s.setQuery('qwen')
    s.setSort('likes')
    await useDiscover.getState().search()
    expect(calls[0]).toEqual({ channel: 'discover:search', args: [{ query: 'qwen', sort: 'likes', cursor: null }] })
    expect(useDiscover.getState().repos.map((r) => r.id)).toEqual(['a/one', 'a/two'])
    await useDiscover.getState().search(true)
    expect(calls[1].args[0]).toMatchObject({ cursor: 'c1' })
    expect(useDiscover.getState().repos.map((r) => r.id)).toEqual(['a/one', 'a/two', 'a/three'])
    expect(useDiscover.getState().nextCursor).toBeNull()
    await useDiscover.getState().search(true) // no more pages: no call
    expect(calls).toHaveLength(2)
  })

  it('keeps the error text and drops an older reply that arrives late', async () => {
    let release!: (v: unknown) => void
    answers['discover:search'] = (req) => ((req as { query: string }).query === 'slow' ? new Promise((r) => (release = r)) : { repos: [repo('a/fast')], nextCursor: null })
    useDiscover.getState().setQuery('slow')
    const slow = useDiscover.getState().search()
    useDiscover.getState().setQuery('fast')
    await useDiscover.getState().search()
    release({ repos: [repo('a/slow')], nextCursor: null })
    await slow
    expect(useDiscover.getState().repos.map((r) => r.id)).toEqual(['a/fast'])

    answers['discover:search'] = () => {
      throw new Error("Error invoking remote method 'discover:search': Error: Hugging Face is limiting requests right now.")
    }
    await useDiscover.getState().search()
    expect(useDiscover.getState().searchError).toBe('Hugging Face is limiting requests right now.')
    expect(useDiscover.getState().searching).toBe(false)
  })
})

describe('a repository and its verdicts', () => {
  it('loads the files, rates a choice once, and rates again on request', async () => {
    const verdict = (state: DiscoverVerdict['state']): DiscoverVerdict => ({ repo: 'a/b', revision: 'r'.repeat(40), choiceId: 'c.gguf', state, reason: 'r', basis: 'header', estimate: null, modelBytes: 1, freeVramBytes: null, totalVramBytes: null, contextLength: null, architecture: null, layers: null, checkedAt: 1 })
    answers['discover:repo'] = () => files()
    let n = 0
    answers['discover:verdict'] = () => verdict(++n === 1 ? 'fits' : 'partial')
    await useDiscover.getState().selectRepo('a/b')
    expect(useDiscover.getState().files?.repo).toBe('a/b')
    await useDiscover.getState().loadVerdict('c.gguf')
    await useDiscover.getState().loadVerdict('c.gguf')
    expect(calls.filter((c) => c.channel === 'discover:verdict')).toHaveLength(1)
    expect(calls.at(-1)?.args[0]).toEqual({ repo: 'a/b', revision: 'r'.repeat(40), choiceId: 'c.gguf' })
    const entry = useDiscover.getState().verdicts[verdictKey('a/b', 'r'.repeat(40), 'c.gguf')]
    // Another commit of the same repository has its own entry.
    expect(useDiscover.getState().verdicts[verdictKey('a/b', 'z'.repeat(40), 'c.gguf')]).toBeUndefined()
    expect(entry).toMatchObject({ status: 'ready', verdict: { state: 'fits' } })
    await useDiscover.getState().loadVerdict('c.gguf', true)
    expect(useDiscover.getState().verdicts[verdictKey('a/b', 'r'.repeat(40), 'c.gguf')]).toMatchObject({ verdict: { state: 'partial' } })
  })

  it('shows a repository error and clears the selection', async () => {
    answers['discover:repo'] = () => {
      throw new Error('This repository is gated or private.')
    }
    await useDiscover.getState().selectRepo('a/b')
    expect(useDiscover.getState().filesError).toBe('This repository is gated or private.')
    await useDiscover.getState().selectRepo(null)
    expect(useDiscover.getState()).toMatchObject({ selected: null, files: null, filesError: null })
  })
})

describe('downloads', () => {
  it('mirrors the list from the first read and from change events', async () => {
    answers['discover:downloads'] = () => [dl()]
    await useDiscover.getState().init()
    expect(useDiscover.getState().downloads).toHaveLength(1)
    listeners.get('discover:changed')?.([dl({ bytesDone: 9 }), dl({ id: 'd2', state: 'done' })])
    expect(useDiscover.getState().downloads.map((d) => d.bytesDone)).toEqual([9, 5])
    expect(useDiscover.getState().downloads.filter(isActiveDownload)).toHaveLength(1)
  })

  it('queues the selected repository with its revision and extras', async () => {
    useDiscover.setState({ files: files({ revision: 'q'.repeat(40) }) })
    answers['discover:download'] = () => [dl({ id: 'n1', state: 'queued' })]
    expect(await useDiscover.getState().download('c.gguf', ['mmproj-F16.gguf'])).toBe(true)
    expect(calls[0]).toEqual({ channel: 'discover:download', args: [{ repo: 'a/b', revision: 'q'.repeat(40), choiceId: 'c.gguf', extras: ['mmproj-F16.gguf'] }] })
    expect(useDiscover.getState().downloads.map((d) => d.id)).toEqual(['n1'])
    answers['discover:download'] = () => {
      throw new Error('Not enough free space for this download.')
    }
    expect(await useDiscover.getState().download('c.gguf')).toBe(false)
  })
})
