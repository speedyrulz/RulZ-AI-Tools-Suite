import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { PHONE_DEFAULT_PORT, PHONE_PROTOCOL } from '../src/shared/phone'
import { cleanHost, parsePairingLink, sameComputer, socketUrl } from '../src/lib/computers'
import { RemoteLink, type LinkState } from '../src/lib/remote'
import { linkProblem } from '../src/lib/linkProblem'

describe('pairing links', () => {
  it('reads the link from the computer’s QR code', () => {
    expect(parsePairingLink('rulzstudio://pair?host=100.88.114.32&port=7422&token=abc_-1&name=jeff-ai')).toEqual({
      name: 'jeff-ai',
      host: '100.88.114.32',
      dns: undefined,
      port: 7422,
      token: 'abc_-1'
    })
  })
  it('uses the default port and the address as the name when they are missing', () => {
    expect(parsePairingLink('rulzstudio://pair?host=100.1.2.3&token=t')).toEqual({ name: '100.1.2.3', host: '100.1.2.3', dns: undefined, port: PHONE_DEFAULT_PORT, token: 't' })
  })
  it('reads an optional MagicDNS name, and falls back to it when the address is missing', () => {
    expect(parsePairingLink('rulzstudio://pair?host=100.1.1.1&port=7422&token=t&dns=pc.tail1.ts.net')).toMatchObject({ host: '100.1.1.1', dns: 'pc.tail1.ts.net', name: 'pc' })
    expect(parsePairingLink('rulzstudio://pair?host=&token=t&dns=pc.tail1.ts.net')).toMatchObject({ host: 'pc.tail1.ts.net', dns: undefined, name: 'pc' })
  })
  it('decodes encoded names', () => {
    expect(parsePairingLink('rulzstudio://pair?host=100.1.1.1&token=t&name=Office%20PC')?.name).toBe('Office PC')
  })
  it('turns down anything else', () => {
    expect(parsePairingLink('https://example.com/?host=1.2.3.4&token=x')).toBeNull()
    expect(parsePairingLink('rulzwriter://pair?host=100.1.1.1&token=x')).toBeNull()
    expect(parsePairingLink('rulzstudio://pair?host=100.1.1.1')).toBeNull()
    expect(parsePairingLink('rulzstudio://pair?host=100.1.1.1&token=x&port=99999')).toBeNull()
    expect(parsePairingLink('rulzstudio://open/queue')).toBeNull()
  })
  it('cleans typed addresses', () => {
    expect(cleanHost(' http://100.88.114.32:7422/rulz-studio ')).toBe('100.88.114.32')
    expect(cleanHost('pc.tail1.ts.net')).toBe('pc.tail1.ts.net')
  })
  it('makes the socket address with the Studio path', () => {
    expect(socketUrl('100.1.2.3', 7422)).toBe('ws://100.1.2.3:7422/rulz-studio')
    expect(socketUrl('fd7a:115c::1', 7422)).toBe('ws://[fd7a:115c::1]:7422/rulz-studio')
  })
  it('knows the same computer paired again', () => {
    expect(sameComputer({ host: 'PC.ts.net', port: 7422 }, { host: 'pc.ts.net', port: 7422 })).toBe(true)
    expect(sameComputer({ host: 'pc.ts.net', port: 7422 }, { host: 'pc.ts.net', port: 7420 })).toBe(false)
  })
})

/** Stands in for the browser's WebSocket; the test plays the computer. */
class FakeSocket {
  static all: FakeSocket[] = []
  readyState = 0
  sent: Record<string, unknown>[] = []
  onopen: ((ev: Event) => void) | null = null
  onmessage: ((ev: MessageEvent) => void) | null = null
  onclose: ((ev: CloseEvent) => void) | null = null
  onerror: ((ev: Event) => void) | null = null
  constructor(readonly url: string) {
    FakeSocket.all.push(this)
  }
  send(data: string): void {
    this.sent.push(JSON.parse(data))
  }
  close(): void {
    this.readyState = 3
    this.onclose?.({} as CloseEvent)
  }
  // ---- the computer's side ----
  open(): void {
    this.readyState = 1
    this.onopen?.({} as Event)
  }
  reply(msg: object): void {
    this.onmessage?.({ data: JSON.stringify(msg) } as MessageEvent)
  }
  welcome(protocol = PHONE_PROTOCOL): void {
    this.open()
    this.reply({ t: 'welcome', protocol, version: '0.26.0', name: 'jeff-ai' })
  }
}

const computer = { id: '1', name: 'jeff-ai', host: '100.88.114.32', dns: 'jeff-ai.tail1.ts.net', port: 7422, token: 'secret' }

describe('RemoteLink', () => {
  let link: RemoteLink
  let states: LinkState[]
  beforeEach(() => {
    vi.useFakeTimers()
    FakeSocket.all = []
    link = new RemoteLink((url) => new FakeSocket(url) as never)
    states = []
    link.onState((s) => states.push(s))
  })
  afterEach(() => {
    link.disconnect()
    vi.useRealTimers()
  })
  const last = (): FakeSocket => FakeSocket.all[FakeSocket.all.length - 1]

  it('says hello with the pairing code and the protocol, and becomes connected on welcome', () => {
    link.connect(computer, 'Pixel 9')
    expect(last().url).toBe('ws://100.88.114.32:7422/rulz-studio')
    last().open()
    expect(last().sent).toEqual([{ t: 'hello', token: 'secret', device: 'Pixel 9', protocol: PHONE_PROTOCOL }])
    last().reply({ t: 'welcome', protocol: PHONE_PROTOCOL, version: '0.26.0', name: 'jeff-ai' })
    expect(link.state).toEqual({ kind: 'connected', name: 'jeff-ai', version: '0.26.0' })
  })

  it('sends invokes as { t, id, channel, args } and matches results to requests, including errors', async () => {
    link.connect(computer, 'Pixel')
    last().welcome()
    const a = link.invoke('app.version')
    const b = link.invoke('queue.cancel', 'job-1')
    const [ra, rb] = last().sent.slice(1) as { id: string; channel: string; args: unknown[] }[]
    expect(ra).toMatchObject({ t: 'invoke', channel: 'app.version', args: [] })
    expect(rb).toMatchObject({ t: 'invoke', channel: 'queue.cancel', args: ['job-1'] })
    last().reply({ t: 'result', id: rb.id, ok: false, error: 'That job is not running.' })
    last().reply({ t: 'result', id: ra.id, ok: true, value: [] })
    await expect(a).resolves.toEqual([])
    await expect(b).rejects.toThrow('That job is not running.')
  })

  it('passes events to listeners until they unsubscribe', () => {
    link.connect(computer, 'Pixel')
    last().welcome()
    const got: unknown[] = []
    const off = link.on('jobs', (c) => got.push(c))
    const change = [{ id: 'j1', state: 'done' }]
    last().reply({ t: 'event', channel: 'jobs', payload: change })
    off()
    last().reply({ t: 'event', channel: 'jobs', payload: [{ id: 'j1', state: 'failed' }] })
    expect(got).toEqual([change])
  })

  it('refuses requests while not connected', async () => {
    link.connect(computer, 'Pixel')
    await expect(link.invoke('app.version')).rejects.toThrow('Not connected to jeff-ai.')
  })

  it('fails waiting requests and reconnects, alternating with the MagicDNS name, when the connection drops', async () => {
    link.connect(computer, 'Pixel')
    last().welcome()
    const pending = link.invoke('app.version')
    last().close()
    await expect(pending).rejects.toThrow('Lost the connection to jeff-ai.')
    expect(link.state).toMatchObject({ kind: 'connecting', attempt: 1 })
    vi.advanceTimersByTime(1000)
    expect(last().url).toBe('ws://jeff-ai.tail1.ts.net:7422/rulz-studio')
    last().close()
    vi.advanceTimersByTime(1999)
    expect(FakeSocket.all).toHaveLength(2)
    vi.advanceTimersByTime(1)
    expect(last().url).toBe('ws://100.88.114.32:7422/rulz-studio')
    last().welcome()
    expect(link.state.kind).toBe('connected')
  })

  it('gives up on a socket that never opens', () => {
    link.connect(computer, 'Pixel')
    vi.advanceTimersByTime(8000)
    expect(link.state).toMatchObject({ kind: 'connecting', attempt: 1, error: "Can't reach jeff-ai." })
  })

  it('stops retrying when the computer turns the phone away (wrong pairing code)', () => {
    link.connect(computer, 'Pixel')
    last().open()
    last().reply({ t: 'denied', reason: 'wrong-code' })
    expect(link.state).toEqual({ kind: 'denied', reason: 'wrong-code' })
    vi.advanceTimersByTime(60_000)
    expect(FakeSocket.all).toHaveLength(1)
  })

  it('stops when the owner disconnects the phone on the computer, and tries again only when asked', async () => {
    link.connect(computer, 'Pixel')
    last().welcome()
    last().reply({ t: 'denied', reason: 'disconnected' })
    // The computer then cuts the socket (close code 1006): no reconnect loop.
    last().close()
    expect(link.state).toEqual({ kind: 'denied', reason: 'disconnected' })
    vi.advanceTimersByTime(120_000)
    await link.check()
    expect(FakeSocket.all).toHaveLength(1)
    link.retryNow()
    expect(FakeSocket.all).toHaveLength(2)
  })

  it('says so in words when the computer disconnected the phone', () => {
    expect(linkProblem({ kind: 'denied', reason: 'disconnected' }, 'jeff-ai')).toMatchObject({ title: 'This computer disconnected the phone.', retry: true })
    expect(linkProblem({ kind: 'denied', reason: 'wrong-code' }, 'jeff-ai')?.title).toBe('The pairing code doesn’t match')
  })

  it('does not retry after a denial when the app comes back to the front, but does when asked', async () => {
    link.connect(computer, 'Pixel')
    last().open()
    last().reply({ t: 'denied', reason: 'locked' })
    await link.check()
    expect(FakeSocket.all).toHaveLength(1)
    link.retryNow()
    expect(FakeSocket.all).toHaveLength(2)
  })

  it('stops when the two apps speak different versions', () => {
    link.connect(computer, 'Pixel')
    last().welcome(PHONE_PROTOCOL + 1)
    expect(link.state).toEqual({ kind: 'outdated', theirs: PHONE_PROTOCOL + 1, ours: PHONE_PROTOCOL })
    vi.advanceTimersByTime(60_000)
    expect(FakeSocket.all).toHaveLength(1)
  })

  it('keeps the computer after a version mismatch: Try again and coming back to the app ask again', async () => {
    link.connect(computer, 'Pixel')
    last().welcome(PHONE_PROTOCOL + 1)
    link.retryNow()
    expect(FakeSocket.all).toHaveLength(2)
    last().welcome(PHONE_PROTOCOL + 1)
    expect(link.state.kind).toBe('outdated')
    await link.check()
    expect(FakeSocket.all).toHaveLength(3)
    // The other app was updated meanwhile.
    last().welcome()
    expect(link.state.kind).toBe('connected')
  })

  describe('requests in flight', () => {
    const sentIds = (): string[] => last().sent.filter((m) => m.t === 'invoke').map((m) => String(m.id))
    const answer = (id: string, value: unknown = 'ok'): void => last().reply({ t: 'result', id, ok: true, value })

    it('sends at most 6 at once and queues the rest in order', async () => {
      link.connect(computer, 'Pixel')
      last().welcome()
      const all = Array.from({ length: 9 }, (_, i) => link.invoke('queue.cancel', `job-${i}`))
      expect(sentIds()).toHaveLength(6)
      answer(sentIds()[1], 'b')
      await vi.advanceTimersByTimeAsync(0)
      // The seventh took the free place, not a later one.
      const sent = last().sent.filter((m) => m.t === 'invoke')
      expect(sent).toHaveLength(7)
      expect((sent[6].args as string[])[0]).toBe('job-6')
      answer(sentIds()[0])
      answer(sentIds()[2])
      await vi.advanceTimersByTimeAsync(0)
      expect(last().sent.filter((m) => m.t === 'invoke').map((m) => (m.args as string[])[0])).toEqual(Array.from({ length: 9 }, (_, i) => `job-${i}`))
      for (const id of sentIds().slice(3)) answer(id)
      await vi.advanceTimersByTimeAsync(0)
      await expect(Promise.all(all)).resolves.toHaveLength(9)
    })

    it('rejects the waiting requests when the connection drops, and sends none of them later', async () => {
      link.connect(computer, 'Pixel')
      last().welcome()
      const results = Array.from({ length: 8 }, (_, i) => link.invoke('queue.cancel', `job-${i}`).catch((e: Error) => e.message))
      const first = last()
      first.close()
      await vi.advanceTimersByTimeAsync(0)
      expect(await Promise.all(results)).toEqual(Array(8).fill('Lost the connection to jeff-ai.'))
      vi.advanceTimersByTime(1000)
      last().welcome()
      expect(last().sent.filter((m) => m.t === 'invoke')).toHaveLength(0)
      // The places are free again.
      void link.invoke('app.version').catch(() => undefined)
      expect(last().sent.filter((m) => m.t === 'invoke')).toHaveLength(1)
    })

    it('asks again after a short wait when the computer says there are too many requests', async () => {
      link.connect(computer, 'Pixel')
      last().welcome()
      const p = link.invoke('app.version')
      last().reply({ t: 'result', id: sentIds()[0], ok: false, error: 'Too many requests at once.' })
      await vi.advanceTimersByTimeAsync(0)
      expect(sentIds()).toHaveLength(1)
      await vi.advanceTimersByTimeAsync(300)
      expect(sentIds()).toHaveLength(2)
      answer(sentIds()[1], '1.0')
      await expect(p).resolves.toBe('1.0')
    })

    it('does not run a delayed retry on another computer after a switch during the wait', async () => {
      link.connect(computer, 'Pixel')
      last().welcome()
      const p = link.invoke('queue.cancel', 'job-of-A').catch((e: Error) => e.message)
      last().reply({ t: 'result', id: sentIds()[0], ok: false, error: 'Too many requests at once.' })
      await vi.advanceTimersByTimeAsync(0)
      // The owner picks another computer while the retry waits.
      link.connect({ ...computer, id: '2', name: 'other', host: '100.1.1.1' }, 'Pixel')
      last().welcome()
      await vi.advanceTimersByTimeAsync(5000)
      expect(await p).toMatch(/connection/)
      expect(last().sent.filter((m) => m.t === 'invoke')).toHaveLength(0)
    })

    it('does not run a delayed retry after a reconnection to the same computer either', async () => {
      link.connect(computer, 'Pixel')
      last().welcome()
      const p = link.invoke('queue.cancel', 'job').catch((e: Error) => e.message)
      last().reply({ t: 'result', id: sentIds()[0], ok: false, error: 'Too many requests at once.' })
      await vi.advanceTimersByTimeAsync(0)
      last().close()
      await vi.advanceTimersByTimeAsync(1000)
      last().welcome()
      await vi.advanceTimersByTimeAsync(5000)
      expect(await p).toMatch(/connection/)
      expect(last().sent.filter((m) => m.t === 'invoke')).toHaveLength(0)
    })

    it('gives up after a few tries, and does not retry other errors', async () => {
      link.connect(computer, 'Pixel')
      last().welcome()
      const p = link.invoke('app.version').catch((e: Error) => e.message)
      for (let i = 0; i < 4; i++) {
        await vi.advanceTimersByTimeAsync(2500)
        last().reply({ t: 'result', id: sentIds()[i], ok: false, error: 'Too many requests at once.' })
      }
      await vi.advanceTimersByTimeAsync(2500)
      expect(await p).toBe('Too many requests at once.')
      expect(sentIds()).toHaveLength(4)
      const q = link.invoke('app.version').catch((e: Error) => e.message)
      last().reply({ t: 'result', id: sentIds()[4], ok: false, error: 'Nope.' })
      await vi.advanceTimersByTimeAsync(5000)
      expect(await q).toBe('Nope.')
      expect(sentIds()).toHaveLength(5)
    })
  })

  it('reconnects right away when asked, skipping the wait', () => {
    link.connect(computer, 'Pixel')
    last().close()
    vi.advanceTimersByTime(1000)
    last().close()
    expect(FakeSocket.all).toHaveLength(2)
    link.retryNow()
    expect(FakeSocket.all).toHaveLength(3)
    expect(last().url).toBe('ws://100.88.114.32:7422/rulz-studio')
  })

  it.each(['timeout', 'bad-hello'])('retries transient denial %s', (reason) => {
    link.connect(computer, 'Pixel')
    last().open()
    last().reply({ t: 'denied', reason })
    expect(link.state.kind).toBe('connecting')
    vi.advanceTimersByTime(1000)
    expect(FakeSocket.all).toHaveLength(2)
  })

  it('checks a connected socket and reconnects when the heartbeat times out', async () => {
    link.connect(computer, 'Pixel')
    last().welcome()
    await vi.advanceTimersByTimeAsync(40_000)
    // The cheapest request the contract has: it only returns the version string.
    expect(last().sent.at(-1)).toMatchObject({ channel: 'app.version' })
    await vi.advanceTimersByTimeAsync(10_000)
    expect(FakeSocket.all).toHaveLength(2)
    expect(link.state.kind).toBe('connecting')
  })

  it('backs off up to 15 seconds in the foreground', () => {
    link.connect(computer, 'Pixel')
    for (const delay of [1000, 2000, 4000, 8000, 15000, 15000]) {
      last().close()
      const count = FakeSocket.all.length
      vi.advanceTimersByTime(delay - 1)
      expect(FakeSocket.all).toHaveLength(count)
      vi.advanceTimersByTime(1)
      expect(FakeSocket.all).toHaveLength(count + 1)
    }
  })

  it('uses a longer retry delay while idle in the background', () => {
    link.backgroundIdle = true
    link.connect(computer, 'Pixel')
    for (const delay of [1000, 2000, 4000, 8000, 16000, 32000, 64000]) {
      last().close()
      vi.advanceTimersByTime(delay)
    }
    last().close()
    const count = FakeSocket.all.length
    vi.advanceTimersByTime(89_999)
    expect(FakeSocket.all).toHaveLength(count)
    vi.advanceTimersByTime(1)
    expect(FakeSocket.all).toHaveLength(count + 1)
  })
})
