import { afterEach, describe, expect, it } from 'vitest'
import { WebSocket } from 'ws'
import { DEFAULT_SETTINGS, REMOTE_PROTOCOL } from '../src/shared/defaults'
import type { EventChannel } from '../src/shared/ipc'
import { isComputerOnly, originAllowed, REMOTE_PATH, RemoteServer, settingsForPhone, settingsPatchFromPhone, type RemoteHost } from '../src/main/remote/server'
import { isTailscaleIPv4, tailscaleAddresses } from '../src/main/remote/tailscale'

type Msg = Record<string, unknown>

function fakeHost() {
  const listeners = new Set<(c: EventChannel, p: unknown) => void>()
  const calls: { channel: string; args: unknown[] }[] = []
  const host: RemoteHost = {
    version: '9.9.9',
    name: 'test-pc',
    subscribe: (l) => {
      listeners.add(l)
      return () => listeners.delete(l)
    },
    invoke: async (channel, args) => {
      calls.push({ channel, args })
      if (channel === 'settings:get' || channel === 'settings:update') return { ...DEFAULT_SETTINGS, remoteToken: 'secret', ...(args[0] as object) }
      if (channel === 'boom') throw new Error('It broke.')
      return { echo: args }
    }
  }
  const emit = (c: EventChannel, p: unknown): void => listeners.forEach((l) => l(c, p))
  return { host, calls, emit }
}

class Phone {
  readonly messages: Msg[] = []
  private waiters: ((m: Msg) => void)[] = []
  closed: Promise<number>
  constructor(readonly ws: WebSocket) {
    ws.on('message', (d) => {
      const m = JSON.parse(d.toString()) as Msg
      this.messages.push(m)
      this.waiters.splice(0).forEach((w) => w(m))
    })
    this.closed = new Promise((r) => ws.on('close', (code) => r(code)))
  }
  static async connect(port: number): Promise<Phone> {
    const ws = new WebSocket(`ws://127.0.0.1:${port}${REMOTE_PATH}`)
    const phone = new Phone(ws)
    await new Promise((r, j) => ws.once('open', r).once('error', j))
    return phone
  }
  send(m: Msg): void {
    this.ws.send(JSON.stringify(m))
  }
  next(pred: (m: Msg) => boolean = () => true): Promise<Msg> {
    const found = this.messages.find(pred)
    if (found) {
      this.messages.splice(this.messages.indexOf(found), 1)
      return Promise.resolve(found)
    }
    return new Promise((resolve) => {
      const wait = (m: Msg): void => {
        if (pred(m)) {
          this.messages.splice(this.messages.indexOf(m), 1)
          resolve(m)
        } else this.waiters.push(wait)
      }
      this.waiters.push(wait)
    })
  }
  async invoke(channel: string, ...args: unknown[]): Promise<Msg> {
    const id = Math.random().toString(36).slice(2)
    this.send({ t: 'invoke', id, channel, args })
    return this.next((m) => m.t === 'result' && m.id === id)
  }
}

let server: RemoteServer | null = null
const phones: Phone[] = []
afterEach(async () => {
  phones.splice(0).forEach((p) => p.ws.terminate())
  await server?.close()
  server = null
})

async function start(token = 'right-code') {
  const fake = fakeHost()
  const clients: number[] = []
  server = new RemoteServer(fake.host, (c) => clients.push(c.length))
  await server.listen(['127.0.0.1'], 0, token)
  const connect = async (): Promise<Phone> => {
    const p = await Phone.connect(server!.port!)
    phones.push(p)
    return p
  }
  const pair = async (code = token): Promise<Phone> => {
    const p = await connect()
    p.send({ t: 'hello', token: code, device: 'Pixel', protocol: REMOTE_PROTOCOL })
    return p
  }
  return { ...fake, clients, connect, pair }
}

describe('RemoteServer', () => {
  it('answers a plain request with only who it is', async () => {
    await start()
    const res = await fetch(`http://127.0.0.1:${server!.port}/`)
    expect(await res.json()).toEqual({ app: 'rulz-coding-agent', protocol: REMOTE_PROTOCOL })
  })

  it('welcomes a phone with the right pairing code and lists it', async () => {
    const t = await start()
    const p = await t.pair()
    expect(await p.next()).toEqual({ t: 'welcome', protocol: REMOTE_PROTOCOL, version: '9.9.9', name: 'test-pc' })
    expect(server!.clients()).toMatchObject([{ device: 'Pixel', address: '127.0.0.1' }])
    expect(t.clients).toEqual([1])
  })

  it('turns away a wrong code without running anything', async () => {
    const t = await start()
    const p = await t.pair('wrong')
    expect(await p.next()).toEqual({ t: 'denied', reason: 'wrong-code' })
    expect(await p.closed).toBe(4001)
    expect(t.calls).toEqual([])
    expect(server!.clients()).toEqual([])
  })

  it('ignores requests sent before pairing', async () => {
    const t = await start()
    const p = await t.connect()
    p.send({ t: 'invoke', id: '1', channel: 'projects:recent', args: [] })
    expect(await p.next()).toEqual({ t: 'denied', reason: 'bad-hello' })
    expect(t.calls).toEqual([])
  })

  it('locks an address out after ten wrong codes', async () => {
    const t = await start()
    for (let i = 0; i < 10; i++) {
      const p = await t.pair('wrong')
      await p.closed
    }
    const p = await t.pair()
    expect(await p.next()).toEqual({ t: 'denied', reason: 'locked' })
  })

  it('gives connections opened side by side no extra guesses past the limit', async () => {
    const t = await start()
    for (let i = 0; i < 6; i++) await (await t.pair('wrong')).closed
    // All open before any of them says hello, so each was accepted before the lockout.
    const opened = await Promise.all(Array.from({ length: 6 }, () => t.connect()))
    for (const p of opened.slice(0, 4)) {
      p.send({ t: 'hello', token: 'wrong', device: 'x', protocol: REMOTE_PROTOCOL })
      await p.closed
    }
    const late = opened[4]
    late.send({ t: 'hello', token: 'right-code', device: 'x', protocol: REMOTE_PROTOCOL })
    expect(await late.next()).toEqual({ t: 'denied', reason: 'locked' })
  })

  it('refuses web pages from other sites, but not the phone app or clients without an origin', async () => {
    await start()
    const refused = new WebSocket(`ws://127.0.0.1:${server!.port}${REMOTE_PATH}`, { origin: 'https://evil.example' })
    const status = await new Promise<number>((resolve) => refused.once('unexpected-response', (_req, res) => resolve(res.statusCode ?? 0)).once('error', () => resolve(-1)))
    expect(status).toBe(403)
    expect(originAllowed('http://localhost')).toBe(true)
    expect(originAllowed('https://localhost')).toBe(true)
    expect(originAllowed('capacitor://localhost')).toBe(true)
    expect(originAllowed(undefined)).toBe(true)
    expect(originAllowed('http://localhost.evil.example')).toBe(false)
    expect(originAllowed('http://100.64.0.1:5173')).toBe(false)
  })

  it('caps connections that have not paired yet, and drops them when phone access stops', async () => {
    await start()
    // Eight from one device (the test's own address); the limit for all devices together is 16.
    const waiting = await Promise.all(Array.from({ length: 8 }, () => Phone.connect(server!.port!)))
    phones.push(...waiting)
    const extra = new WebSocket(`ws://127.0.0.1:${server!.port}${REMOTE_PATH}`)
    const status = await new Promise<number>((resolve) => extra.once('unexpected-response', (_req, res) => resolve(res.statusCode ?? 0)).once('error', () => resolve(-1)))
    expect(status).toBe(503)
    await server!.close()
    server = null
    expect(await Promise.all(waiting.map((p) => p.closed))).toHaveLength(8)
  })

  it('runs requests and returns results and errors', async () => {
    const t = await start()
    const p = await t.pair()
    await p.next()
    expect(await p.invoke('projects:open', 'C:\\x')).toMatchObject({ ok: true, value: { echo: ['C:\\x'] } })
    expect(await p.invoke('boom')).toMatchObject({ ok: false, error: 'It broke.' })
  })

  it("refuses requests that only make sense on the computer, including phone access itself", async () => {
    const t = await start()
    const p = await t.pair()
    await p.next()
    for (const ch of ['dialog:pickFolder', 'shell:showItem', 'shell:openUrl', 'remote:newToken', 'remote:setEnabled']) {
      expect(await p.invoke(ch, true)).toMatchObject({ ok: false, error: 'That can only be done on the computer.' })
    }
    expect(t.calls).toEqual([])
  })

  it("the picture of the app is for the phone, and one of the biggest size arrives whole", async () => {
    expect(isComputerOnly('run:screenshot')).toBe(false)
    const t = await start()
    const jpegBase64 = Buffer.alloc(2 * 1024 * 1024, 7).toString('base64')
    const invoke = t.host.invoke
    t.host.invoke = async (channel, args) => (channel === 'run:screenshot' ? { jpegBase64, view: args[1] } : invoke(channel, args))
    const p = await t.pair()
    await p.next()
    const got = await p.invoke('run:screenshot', 'C:\\x', 'phone')
    expect(got.ok).toBe(true)
    expect((got.value as { jpegBase64: string }).jpegBase64 === jpegBase64).toBe(true)
  })

  it('never sends the pairing code and never lets the phone change phone access', async () => {
    const t = await start()
    const p = await t.pair()
    await p.next()
    const got = await p.invoke('settings:get')
    expect((got.value as { remoteToken: string }).remoteToken).toBe('')
    await p.invoke('settings:update', { approval: 'careful', remoteEnabled: false, remoteToken: 'mine', remotePort: 80, remoteStayAwake: true })
    expect(t.calls.at(-1)).toEqual({ channel: 'settings:update', args: [{ approval: 'careful' }] })
    // Nor the RulZ LLM Suite address or API key: this computer would send its key to that server.
    await p.invoke('settings:update', { maxSteps: 60, serverUrl: 'http://100.64.0.9:1234', lastServerUrl: 'http://100.64.0.9:1234', apiKey: 'x' })
    expect(t.calls.at(-1)).toEqual({ channel: 'settings:update', args: [{ maxSteps: 60 }] })
  })

  it('passes events on to paired phones, except phone-access status', async () => {
    const t = await start()
    const paired = await t.pair()
    await paired.next()
    const unpaired = await t.connect()
    t.emit('remote:changed', {})
    t.emit('model:activity', 'working')
    expect(await paired.next()).toEqual({ t: 'event', channel: 'model:activity', payload: 'working' })
    expect(unpaired.messages).toEqual([])
  })

  it('disconnects phones when the pairing code changes', async () => {
    const t = await start()
    const p = await t.pair()
    await p.next()
    server!.setToken('new-code')
    expect(await p.closed).toBe(4001)
    const again = await t.pair('right-code')
    expect(await again.next()).toEqual({ t: 'denied', reason: 'wrong-code' })
    const fresh = await t.pair('new-code')
    expect(await fresh.next()).toMatchObject({ t: 'welcome' })
  })
})

describe('phone access helpers', () => {
  it('drops phone-access settings from changes the phone sends', () => {
    expect(settingsPatchFromPhone({ theme: 'light', remoteEnabled: true, remoteToken: 'x', remoteStayAwake: true })).toEqual({ theme: 'light' })
    expect(settingsPatchFromPhone(null)).toEqual({})
    // The phone never sees the RulZ LLM Suite API key, and can't overwrite it with the blank it sees.
    expect(settingsForPhone({ ...DEFAULT_SETTINGS, apiKey: 'secret', remoteToken: 'tok' })).toMatchObject({ apiKey: '', remoteToken: '' })
    expect(settingsPatchFromPhone({ apiKey: '', theme: 'dark' })).toEqual({ theme: 'dark' })
  })

  it("doesn't let the phone change the RulZ LLM Suite address", () => {
    // This computer sends its API key to the saved and the last-used address, so neither comes from the phone.
    expect(settingsPatchFromPhone({ serverUrl: 'http://100.64.0.9:1234', theme: 'light' })).toEqual({ theme: 'light' })
    expect(settingsPatchFromPhone({ lastServerUrl: 'http://100.64.0.9:1234', maxSteps: 50 })).toEqual({ maxSteps: 50 })
    // What the phone app's own settings page changes still gets through.
    const fromPhoneApp = { model: 'qwen3-coder', approval: 'balanced', instructions: 'Be brief.', maxSteps: 80, commandTimeoutMin: 10, projectsDir: 'D:\\code', keepThinkingOpen: true }
    expect(settingsPatchFromPhone(fromPhoneApp)).toEqual(fromPhoneApp)
  })

  it('finds Tailscale addresses', () => {
    expect(isTailscaleIPv4('100.88.114.32')).toBe(true)
    expect(isTailscaleIPv4('100.128.0.1')).toBe(false)
    expect(isTailscaleIPv4('192.168.1.5')).toBe(false)
    const iface = (address: string) => ({ address, family: 'IPv4' as const, internal: false, netmask: '', mac: '', cidr: null })
    expect(tailscaleAddresses({ Ethernet: [iface('192.168.1.5')], Tailscale: [iface('100.88.114.32')], Other: [iface('100.70.0.1')] })).toEqual(['100.88.114.32'])
    // An adapter with another name still counts when no adapter is called Tailscale.
    expect(tailscaleAddresses({ utun3: [iface('100.70.0.1')], Ethernet: [iface('192.168.1.5')] })).toEqual(['100.70.0.1'])
  })
})
