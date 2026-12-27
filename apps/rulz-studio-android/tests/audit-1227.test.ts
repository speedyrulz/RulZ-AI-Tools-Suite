import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { PhoneItem, PhoneQuery } from '@shared/phone'
import { PHONE_PAGE_MAX, PHONE_PROTOCOL } from '../src/shared/phone'
import { watchNear } from '../src/lib/near'
import { link, RemoteLink } from '../src/lib/remote'
import { PictureCache } from '../src/lib/thumbs'
import { useCatalog } from '../src/stores/catalog'
import { makeGalleryStore } from '../src/stores/gallery'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('the Gallery list', () => {
  const item = (n: number, rating = 0): PhoneItem => ({ id: `p${n}`, kind: 'image', rating, sentPrompt: '', settings: { values: {} } }) as unknown as PhoneItem
  /** The computer's library, newest first. */
  let library: PhoneItem[] = []
  let asked: number[] = []
  let fail = ''
  let onQuery: () => void = () => undefined
  beforeEach(() => {
    library = Array.from({ length: 400 }, (_, i) => item(400 - i))
    asked = []
    fail = ''
    onQuery = () => undefined
    vi.spyOn(link, 'invoke').mockImplementation((async (_channel: string, q: PhoneQuery) => {
      asked.push(q.offset!)
      onQuery()
      if (fail) throw new Error(fail)
      return { items: library.slice(q.offset, q.offset! + q.limit!), total: library.length }
    }) as never)
  })
  const ids = (list: PhoneItem[]): string[] => list.map((i) => i.id)
  async function loaded(pages: number): Promise<ReturnType<typeof makeGalleryStore>> {
    const store = makeGalleryStore()
    await store.getState().reload()
    for (let i = 1; i < pages; i++) await store.getState().loadAhead()
    expect(store.getState().items).toHaveLength(pages * PHONE_PAGE_MAX)
    asked = []
    return store
  }

  it('waits for a tap after a page failed, however often the end of the list is seen', async () => {
    const store = await loaded(1)
    fail = 'The library is being rebuilt.'
    for (let i = 0; i < 5; i++) await store.getState().loadAhead()
    expect(asked).toHaveLength(1)
    expect(store.getState().error).toBe(fail)
    fail = ''
    await store.getState().loadMore() // the tap
    expect(store.getState()).toMatchObject({ error: '', loading: false })
    expect(store.getState().items).toHaveLength(2 * PHONE_PAGE_MAX)
    await store.getState().loadAhead()
    expect(store.getState().items).toHaveLength(3 * PHONE_PAGE_MAX)
  })

  it('keeps its length after a reconnection, with one request when only new pictures came', async () => {
    const store = await loaded(3)
    const before = ids(store.getState().items)
    library = [item(402), item(401), ...library]
    const lengths: number[] = []
    store.subscribe((s) => lengths.push(s.items.length))
    await store.getState().refresh()
    expect(asked).toEqual([0])
    expect(ids(store.getState().items)).toEqual(['p402', 'p401', ...before])
    expect(Math.min(...lengths)).toBe(before.length)
    expect(store.getState()).toMatchObject({ total: 402, done: false, loading: false })
    await store.getState().loadMore()
    expect(ids(store.getState().items)).toEqual(ids(library.slice(0, before.length + 2 + PHONE_PAGE_MAX)))
  })

  it('reads every loaded page again when pictures were deleted meanwhile, and changes the list in one step', async () => {
    const store = await loaded(3)
    library = library.filter((i) => i.id !== 'p300' && i.id !== 'p399')
    const lists = new Set<PhoneItem[]>()
    store.subscribe((s) => lists.add(s.items))
    let sent = false
    onQuery = () => {
      // A new picture is announced while the pages are read.
      if (asked.length === 2 && !sent) {
        sent = true
        store.getState().added([item(500)])
      }
    }
    await store.getState().refresh()
    expect(asked).toEqual([0, PHONE_PAGE_MAX, 2 * PHONE_PAGE_MAX])
    expect(ids(store.getState().items)).toEqual(['p500', ...ids(library.slice(0, 3 * PHONE_PAGE_MAX))])
    // As it was, with the announced picture, and as read.
    expect(lists.size).toBe(3)
  })

  it('keeps the list when reading it again fails', async () => {
    const store = await loaded(2)
    fail = 'Not connected.'
    await store.getState().refresh()
    expect(store.getState().items).toHaveLength(2 * PHONE_PAGE_MAX)
    expect(store.getState()).toMatchObject({ error: 'Not connected.', loading: false })
  })
})

describe('thumbnails', () => {
  it('serves the newest screen first, and a screen from its top', async () => {
    const asked: string[] = []
    const free: (() => void)[] = []
    const cache = new PictureCache((id) => {
      asked.push(id)
      return new Promise((r) => free.push(() => r('img')))
    }, 100, 1)
    const all = ['a1', 'a2', 'a3'].map((id) => cache.load(id))
    await Promise.resolve()
    await Promise.resolve()
    all.push(...['b1', 'b2'].map((id) => cache.load(id)))
    for (let i = 0; i < 5; i++) {
      await vi.waitFor(() => expect(free).toHaveLength(i + 1))
      free[i]()
    }
    await Promise.all(all)
    expect(asked).toEqual(['a1', 'b1', 'b2', 'a2', 'a3'])
  })

  it('are loaded ahead: the margin counts from the container that scrolls', () => {
    const made: { options: IntersectionObserverInit; seen: (entries: object[]) => void; off: boolean }[] = []
    vi.stubGlobal(
      'IntersectionObserver',
      class {
        private readonly me
        constructor(seen: (entries: object[]) => void, options: IntersectionObserverInit) {
          made.push((this.me = { options, seen, off: false }))
        }
        observe(): void {}
        disconnect(): void {
          this.me.off = true
        }
      }
    )
    const scroller = {}
    const el = { closest: (selector: string) => (selector === '.overflow-y-auto' ? scroller : null) } as unknown as Element
    const near = vi.fn()
    const off = watchNear(el, 300, near)
    expect(made[0].options.root).toBe(scroller)
    expect(made[0].options.rootMargin).toBe('300px')
    made[0].seen([{ isIntersecting: false }])
    expect(near).not.toHaveBeenCalled()
    made[0].seen([{ isIntersecting: true }])
    expect(near).toHaveBeenCalledTimes(1)
    off()
    expect(made[0].off).toBe(true)
  })
})

describe('model files', () => {
  it('are read again after a reconnection; an empty or failed answer keeps the list', async () => {
    let files: string[] | null = ['a.safetensors']
    vi.spyOn(link, 'invoke').mockImplementation((async (channel: string) => {
      if (channel === 'phone.settings') return { defaultGpu: 'both' }
      if (channel !== 'models.list') return []
      if (!files) throw new Error('Too slow.')
      return files
    }) as never)
    const list = (): string[] => useCatalog.getState().files.diffusion_models
    await useCatalog.getState().ensureFolder('diffusion_models')
    files = ['a.safetensors', 'b.safetensors']
    await useCatalog.getState().load()
    expect(list()).toEqual(files)
    files = []
    await useCatalog.getState().load()
    files = null
    await useCatalog.getState().load()
    expect(list()).toEqual(['a.safetensors', 'b.safetensors'])
    useCatalog.getState().clear()
  })
})

describe('the check of a slow connection', () => {
  interface Socket {
    bufferedAmount: number
    readyState: number
    sent: { t: string; id: string; channel: string }[]
    onopen: (() => void) | null
    onmessage: ((ev: { data: string }) => void) | null
    onclose: (() => void) | null
    send(data: string): void
    close(): void
  }
  let sockets: Socket[] = []
  let remote: RemoteLink
  const reply = (msg: object): void => sockets[0].onmessage?.({ data: JSON.stringify(msg) })
  beforeEach(() => {
    vi.useFakeTimers()
    sockets = []
    remote = new RemoteLink(() => {
      const s: Socket = { bufferedAmount: 0, readyState: 1, sent: [], onopen: null, onmessage: null, onclose: null, send: (d) => void s.sent.push(JSON.parse(d)), close: () => s.onclose?.() }
      sockets.push(s)
      return s as never
    })
    remote.connect({ id: '1', name: 'pc', host: '100.1.1.1', port: 7422, token: 't' }, 'Pixel')
    sockets[0].onopen?.()
    reply({ t: 'welcome', protocol: PHONE_PROTOCOL, version: '1', name: 'pc' })
  })
  afterEach(() => {
    remote.disconnect()
    vi.useRealTimers()
  })
  const pings = (): string[] => sockets[0].sent.filter((m) => m.channel === 'app.version').map((m) => m.id)

  it('drops a dead connection after 10 s', async () => {
    void remote.check()
    await vi.advanceTimersByTimeAsync(9_900)
    expect(sockets).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(200)
    expect(sockets).toHaveLength(2)
  })

  it('gives a big piece time to pass, and still drops a dead connection in the end', async () => {
    remote.invoke('phone.chunk', 'p1', 0).catch(() => undefined)
    void remote.check()
    await vi.advanceTimersByTimeAsync(30_000)
    expect(sockets).toHaveLength(1)
    reply({ t: 'result', id: pings()[0], ok: true, value: '1' })
    await vi.advanceTimersByTimeAsync(9_000)
    expect(sockets).toHaveLength(1)
    // The next heartbeat (40 s) is not answered and nothing moves.
    await vi.advanceTimersByTimeAsync(1_500 + 44_000)
    expect(sockets).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(2_000)
    expect(sockets).toHaveLength(2)
  })

  it('keeps a connection that is sending or receiving, and asks one question at a time', async () => {
    void remote.check()
    void remote.check()
    expect(pings()).toHaveLength(1)
    await vi.advanceTimersByTimeAsync(5_000)
    reply({ t: 'event', channel: 'jobs', payload: [] })
    sockets[0].bufferedAmount = 2_000_000
    await vi.advanceTimersByTimeAsync(5_100)
    expect(pings()).toHaveLength(2)
    sockets[0].bufferedAmount = 1_000_000
    await vi.advanceTimersByTimeAsync(10_000)
    expect(pings()).toHaveLength(3)
    expect(sockets).toHaveLength(1)
    // Now it stands still.
    await vi.advanceTimersByTimeAsync(10_100)
    expect(sockets).toHaveLength(2)
  })
})
