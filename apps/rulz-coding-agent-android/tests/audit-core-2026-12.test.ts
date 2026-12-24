import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanHost, parsePairingLink, urlOnComputer, validHost } from '../src/lib/computers'
import { base64Of, createPdfStore, type PdfDeps, type PdfSource } from '../src/lib/pdfUpload'

type Handler = (payload: unknown) => void
const { handlers, invokeMock } = vi.hoisted(() => ({ handlers: new Map<string, (payload: unknown) => void>(), invokeMock: vi.fn() }))
vi.mock('../src/lib/api', () => ({
  invoke: (...args: unknown[]) => invokeMock(...args),
  on: (channel: string, h: Handler) => {
    handlers.set(channel, h)
    return () => undefined
  },
  errorMessage: (e: unknown) => (e instanceof Error ? e.message : String(e))
}))
import { useWorkspace } from '../src/stores/workspace'
import { usePdf } from '../src/stores/pdf'
import { useLink } from '../src/stores/link'
import { draftOf, useComposer } from '../src/stores/composer'

const deferred = <T,>(): { promise: Promise<T>; resolve: (v: T) => void } => {
  let resolve: (v: T) => void = () => undefined
  const promise = new Promise<T>((r) => (resolve = r))
  return { promise, resolve }
}
const flush = async (): Promise<void> => {
  for (let i = 0; i < 10; i++) await Promise.resolve()
}

describe('B1: cleanHost and bare IPv6', () => {
  it('keeps a bare IPv6 address that ends in digits', () => {
    expect(cleanHost('fd7a:115c:a1e0::1234')).toBe('fd7a:115c:a1e0::1234')
    expect(validHost(cleanHost('fd7a:115c:a1e0::1234'))).toBe(true)
  })
  it('strips scheme, path and port from IPv4 and names', () => {
    expect(cleanHost('http://100.1.2.3:7420/x')).toBe('100.1.2.3')
    expect(cleanHost('pc.tail1.ts.net:7420')).toBe('pc.tail1.ts.net')
  })
  it('turns [v6]:port into the bare v6', () => {
    expect(cleanHost('[fd7a::1]:7420')).toBe('fd7a::1')
    expect(cleanHost('[fd7a::1]')).toBe('fd7a::1')
  })
  it('rejects a v6 stump but keeps :: compressions', () => {
    expect(validHost('fd7a:115c:a1e0:')).toBe(false)
    expect(validHost('fd7a::1')).toBe(true)
    expect(validHost('::1')).toBe(true)
    expect(parsePairingLink('rulzagent://pair?host=fd7a:115c:a1e0:&token=t')).toBeNull()
  })
})

describe('B3: urlOnComputer with IPv6', () => {
  it('brackets a bare v6 host', () => {
    expect(urlOnComputer('http://localhost:5173/', 'fd7a::1')).toBe('http://[fd7a::1]:5173/')
  })
  it('maps [::] like 0.0.0.0', () => {
    expect(urlOnComputer('http://[::]:5173/', '100.1.1.1')).toBe('http://100.1.1.1:5173/')
  })
  it('leaves other hosts alone', () => {
    expect(urlOnComputer('http://example.com/a', '100.1.1.1')).toBe('http://example.com/a')
  })
})

describe('workspace store (B4, B5, B6, P3)', () => {
  const projP = { name: 'p', path: 'C:\\p' }
  const projQ = { name: 'q', path: 'C:\\q' }
  const stateOf = (project: typeof projP, tag: string): unknown => ({
    project,
    timeline: [],
    tasks: [{ id: tag, steps: [], files: [] }],
    running: false,
    prompt: null,
    runCommand: null,
    memory: tag,
    context: null
  })
  beforeEach(() => {
    invokeMock.mockReset()
    invokeMock.mockResolvedValue(null)
    useWorkspace.setState({ project: projP as never, tasks: [], timeline: [], run: null, memory: '' })
  })
  afterEach(() => vi.useRealTimers())

  it('B4: resync drops its snapshot when project:changed arrived meanwhile', async () => {
    const d = deferred<unknown>()
    invokeMock.mockImplementation((ch: string) => (ch === 'projects:current' ? d.promise : Promise.resolve(null)))
    const p = useWorkspace.getState().resync()
    handlers.get('project:changed')!(stateOf(projP, 'new'))
    expect(useWorkspace.getState().memory).toBe('new')
    d.resolve(stateOf(projP, 'old'))
    await p
    expect(useWorkspace.getState().memory).toBe('new')
  })

  it('B4: open keeps a newer project:changed for the same project but still navigates', async () => {
    const d = deferred<unknown>()
    invokeMock.mockImplementation((ch: string) => (ch === 'projects:open' ? d.promise : Promise.resolve(null)))
    const p = useWorkspace.getState().open('C:\\p')
    handlers.get('project:changed')!(stateOf(projP, 'new'))
    d.resolve(stateOf(projP, 'old'))
    expect(await p).toBe(true)
    expect(useWorkspace.getState().memory).toBe('new')
  })

  it('B5: undo does not apply when the project changed during the request', async () => {
    const d = deferred<unknown>()
    invokeMock.mockImplementation((ch: string) => (ch === 'task:undo' ? d.promise : Promise.resolve(null)))
    const p = useWorkspace.getState().undo()
    useWorkspace.setState({ project: projQ as never, memory: 'q-memory' })
    d.resolve(stateOf(projP, 'p-undone'))
    await p
    expect(useWorkspace.getState().project?.path).toBe('C:\\q')
    expect(useWorkspace.getState().memory).toBe('q-memory')
  })

  it('B6: switching project clears the old run at once, even if run:state never answers', () => {
    useWorkspace.setState({ run: { running: true, output: 'from p' } as never })
    invokeMock.mockReturnValue(new Promise(() => undefined))
    handlers.get('project:changed')!(stateOf(projQ, 'q'))
    expect(useWorkspace.getState().project?.path).toBe('C:\\q')
    expect(useWorkspace.getState().run).toBeNull()
  })

  it('P3: 100 run output chunks in one tick are one update with the joined text', () => {
    vi.useFakeTimers()
    useWorkspace.setState({ run: { running: true, output: 'start|' } as never })
    let updates = 0
    const off = useWorkspace.subscribe(() => updates++)
    for (let i = 0; i < 100; i++) handlers.get('run:event')!({ type: 'output', projectPath: 'C:\\p', chunk: `c${i};` })
    expect(updates).toBe(0)
    vi.advanceTimersByTime(50)
    expect(updates).toBe(1)
    off()
    const expected = 'start|' + Array.from({ length: 100 }, (_, i) => `c${i};`).join('')
    expect(useWorkspace.getState().run?.output).toBe(expected)
  })

  it('P3: a run state event applies pending output first, and the cap holds', () => {
    vi.useFakeTimers()
    useWorkspace.setState({ run: { running: true, output: '' } as never })
    handlers.get('run:event')!({ type: 'output', projectPath: 'C:\\p', chunk: 'x'.repeat(150_000) })
    handlers.get('run:event')!({ type: 'state', projectPath: 'C:\\p', state: { running: false, output: 'final' } })
    expect(useWorkspace.getState().run?.output).toBe('final')
    useWorkspace.setState({ run: { running: true, output: '' } as never })
    handlers.get('run:event')!({ type: 'output', projectPath: 'C:\\p', chunk: 'y'.repeat(150_000) })
    vi.advanceTimersByTime(50)
    expect(useWorkspace.getState().run?.output.length).toBe(100_000)
  })

  it('review: a late open answer does not bring back a project the computer has left', async () => {
    const d = deferred<unknown>()
    invokeMock.mockImplementation((ch: string) => (ch === 'projects:open' ? d.promise : Promise.resolve(null)))
    const p = useWorkspace.getState().open('C:\\p')
    handlers.get('project:changed')!(stateOf(projP, 'p-opened'))
    handlers.get('project:changed')!(stateOf(projQ, 'q-opened'))
    d.resolve(stateOf(projP, 'p-answer'))
    expect(await p).toBe(true)
    expect(useWorkspace.getState().project?.path).toBe('C:\\q')
    expect(useWorkspace.getState().memory).toBe('q-opened')
  })

  it('review: open navigates when the computer spells the path its own way', async () => {
    useWorkspace.setState({ project: null })
    const ui = (await import('../src/stores/ui')).useUi
    ui.getState().go('projects')
    const d = deferred<unknown>()
    invokeMock.mockImplementation((ch: string) => (ch === 'projects:open' ? d.promise : Promise.resolve(null)))
    const p = useWorkspace.getState().open('c:/p/')
    handlers.get('project:changed')!(stateOf(projP, 'p-opened'))
    d.resolve(stateOf(projP, 'p-answer'))
    expect(await p).toBe(true)
    expect(useWorkspace.getState().project?.path).toBe('C:\\p')
    expect(ui.getState().view).toBe('workspace')
  })

  it('review: a run state answer that already holds a buffered chunk does not get it twice', async () => {
    vi.useFakeTimers()
    useWorkspace.setState({ run: { running: true, output: 'a' } as never })
    const d = deferred<unknown>()
    invokeMock.mockImplementation((ch: string) => (ch === 'run:start' ? d.promise : Promise.resolve(null)))
    const p = useWorkspace.getState().startRun()
    handlers.get('run:event')!({ type: 'output', projectPath: 'C:\\p', chunk: 'b' })
    d.resolve({ running: true, output: 'ab' })
    await p
    vi.advanceTimersByTime(50)
    expect(useWorkspace.getState().run?.output).toBe('ab')
  })
})

describe('review: no PDF scope means no store updates', () => {
  it('setScope(null) twice publishes once', () => {
    const store = createPdfStore({ begin: vi.fn(), chunk: vi.fn(), end: vi.fn(), remove: vi.fn() } as never)
    store.getState().setScope({ computer: 'c', project: 'p' })
    let updates = 0
    const off = store.subscribe(() => updates++)
    store.getState().setScope(null)
    store.getState().setScope(null)
    store.getState().setScope(null)
    off()
    expect(updates).toBe(1)
  })
})

describe('B7: a PDF saved on the computer after its chip was removed is removed there', () => {
  it('calls remove with the captured scope', async () => {
    const end = deferred<{ id: string }>()
    const removed: [string, string][] = []
    const deps: PdfDeps = {
      begin: async () => ({ uploadId: 'u1', chunkBytes: 10 }),
      chunk: async () => undefined,
      end: () => end.promise as never,
      remove: async (project, id) => {
        removed.push([project, id])
      }
    }
    const store = createPdfStore(deps)
    store.getState().setScope({ computer: 'c1', project: 'C:\\p' })
    const src: PdfSource = { name: 'a.pdf', size: 5, type: 'application/pdf', slice: async () => new TextEncoder().encode('%PDF-') }
    store.getState().add([src])
    await flush()
    const key = store.getState().chips[0].key
    void store.getState().remove(key)
    store.getState().setScope({ computer: 'c1', project: 'C:\\other' })
    end.resolve({ id: 'att1' })
    await flush()
    expect(removed).toEqual([['C:\\p', 'att1']])
    expect(store.getState().chips).toEqual([])
  })
})

describe('B8: the PDF scope follows computer and project without the composer', () => {
  it('updates on link and workspace changes', () => {
    useLink.setState({ currentId: 'pc1' })
    useWorkspace.setState({ project: { name: 'p', path: 'C:\\p' } as never })
    expect(usePdf.getState().scope).toEqual({ computer: 'pc1', project: 'C:\\p' })
    useWorkspace.setState({ project: { name: 'q', path: 'C:\\q' } as never })
    expect(usePdf.getState().scope).toEqual({ computer: 'pc1', project: 'C:\\q' })
    useLink.setState({ currentId: 'pc2' })
    expect(usePdf.getState().scope).toEqual({ computer: 'pc2', project: 'C:\\q' })
    useWorkspace.setState({ project: null })
    expect(usePdf.getState().scope).toBeNull()
  })
})

describe('B9: drafts are per computer', () => {
  it('does not show another computer its text', () => {
    useLink.setState({ currentId: 'pcA' })
    useComposer.getState().setDraft('C:\\same', 'for A')
    useLink.setState({ currentId: 'pcB' })
    expect(draftOf('C:\\same')).toBe('')
    useComposer.getState().setDraft('C:\\same', 'for B')
    useLink.setState({ currentId: 'pcA' })
    expect(draftOf('c:\\SAME')).toBe('for A')
  })
})

describe('P2: base64Of matches Buffer', () => {
  it('for block edges and 1 MiB', () => {
    const make = (n: number): Uint8Array => Uint8Array.from({ length: n }, (_, i) => (i * 31 + (i >> 8)) & 255)
    for (const n of [0, 1, 2, 3, 12287, 12288, 12289, 1024 * 1024]) {
      const bytes = make(n)
      expect(base64Of(bytes)).toBe(Buffer.from(bytes).toString('base64'))
    }
  })
})
