// Work the ssh side of a rental does not repeat: keepalive touches, HEAD requests to Hugging Face, and log lines.
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { RemoteModelDef } from '@shared/remote'
import type { RentalDirectory, Secrets } from '../src/main/remote/contract'
import { SshRentalOps, type OpsSsh } from '../src/main/remote/ops'
import { RentalManager } from '../src/main/remote/rentals'
import { SshError, type RunOptions, type RunResult } from '../src/main/remote/ssh'
import { VastApiError, type VastApiClient, type VastInstanceDetail } from '../src/main/remote/vastApi'

const ID = 7
const TOKEN = 'hf_secret'
const secretsWith = (token: string | null): Secrets => ({
  vastKey: async () => ({ value: 'k-1234', source: 't' }),
  hfToken: async () => (token ? { value: token, source: 'saved' } : null),
  setVastKey: async () => undefined,
  setHfToken: async () => undefined,
  scrub: (t) => t.split(TOKEN).join('***')
})

function opsHarness(o: { directory?: RentalDirectory; fetch?: typeof fetch; def?: RemoteModelDef; token?: string | null } = {}) {
  const runs: Array<{ text: string; opts?: RunOptions }> = []
  const procs: Array<{ drop: () => void }> = []
  const h = { runs, procs, reply: (_text: string): Partial<RunResult> => ({}) }
  const ssh: OpsSsh = {
    run: async (_id, text, opts) => {
      runs.push({ text, opts })
      return { code: 0, stdout: '', stderr: '', ...h.reply(text) }
    },
    open: () => {
      let finish!: (r: RunResult & { error?: SshError }) => void
      const done = new Promise<RunResult & { error?: SshError }>((r) => (finish = r))
      const end = (error?: SshError): void => finish({ code: -1, stdout: '', stderr: '', error })
      procs.push({ drop: () => end(new SshError('unreachable', 'reset')) })
      return { write: () => undefined, end: () => undefined, kill: () => end(), done }
    },
    routeFailed: () => undefined
  }
  const directory = o.directory ?? { info: () => null, use: () => () => undefined, note: () => undefined }
  const ops = new SshRentalOps({ directory, secrets: secretsWith(o.token === undefined ? TOKEN : o.token), ssh, models: { get: () => o.def }, getModel: () => undefined, fetch: o.fetch })
  return Object.assign(h, { ops })
}

describe('touch while the keepalive loop is held', () => {
  beforeEach(() => void vi.useFakeTimers())
  afterEach(() => void vi.useRealTimers())
  const tick = (ms: number): Promise<unknown> => vi.advanceTimersByTimeAsync(ms)

  it('makes no connection of its own once the loop has been open for a while', async () => {
    const h = opsHarness()
    h.ops.setInUse(ID, true)
    await tick(30_000)
    for (let i = 0; i < 20; i++) await h.ops.touch(ID)
    expect(h.runs).toHaveLength(0)
    expect(h.procs).toHaveLength(1)
  })

  it('still touches right after the loop was opened: it may not be connected yet, and tries only one route', async () => {
    const h = opsHarness()
    h.ops.setInUse(ID, true)
    await h.ops.touch(ID)
    await tick(15_000)
    await h.ops.touch(ID)
    expect(h.runs).toHaveLength(2)
  })

  it('still touches while the loop waits to connect again, and just after it did', async () => {
    const h = opsHarness()
    h.ops.setInUse(ID, true)
    await tick(60_000)
    h.procs[0].drop()
    await tick(0)
    await h.ops.touch(ID)
    expect(h.runs).toHaveLength(1)
    await tick(2100)
    expect(h.procs).toHaveLength(2)
    await h.ops.touch(ID)
    expect(h.runs).toHaveLength(2)
    await tick(30_000)
    await h.ops.touch(ID)
    expect(h.runs).toHaveLength(2)
  })

  it('still touches after the use ended or the rental was disconnected', async () => {
    const h = opsHarness()
    h.ops.setInUse(ID, true)
    await tick(30_000)
    h.ops.setInUse(ID, false)
    await h.ops.touch(ID)
    expect(h.runs).toHaveLength(1)
    h.ops.setInUse(ID, true)
    await tick(30_000)
    h.ops.disconnect(ID)
    await h.ops.touch(ID)
    expect(h.runs).toHaveLength(2)
  })
})

describe('HEAD requests of a Hugging Face model', () => {
  const N = 6
  const part = (i: number): string => `a-${String(i).padStart(5, '0')}-of-${String(N).padStart(5, '0')}.gguf`
  const parts = Array.from({ length: N }, (_, i) => part(i + 1))
  const def: RemoteModelDef = { id: 'vast/h', name: 'H', source: { kind: 'hf', repo: 'o/r', bucket: false, revision: 'main', file: parts[0], mmproj: '' }, createdAt: 1 }

  /** `glitch` names files whose first request fails without an answer. */
  const hub = (gated: string[] = [], glitch: string[] = []) => {
    const calls: Array<{ name: string; auth: boolean }> = []
    const failed = new Set<string>()
    let signed = 0
    const f = (async (u: string | URL | Request, init?: RequestInit) => {
      const name = String(u).split('/').pop() as string
      const auth = !!(init?.headers as Record<string, string>).Authorization
      calls.push({ name, auth })
      if (glitch.includes(name) && !failed.has(name)) {
        failed.add(name)
        throw new Error('reset')
      }
      const headers = { 'x-linked-size': '4096', 'x-linked-etag': `"${'9'.repeat(64)}"` }
      if (!gated.includes(name)) return new Response(null, { status: 200, headers })
      if (!auth) return new Response(null, { status: 401 })
      return new Response(null, { status: 302, headers: { ...headers, location: `https://cas.example/${name}?sig=${++signed}` } })
    }) as typeof fetch
    return { f, calls }
  }
  const transfer = async (h: ReturnType<typeof opsHarness>): Promise<Array<{ files: string[]; stdin: string }>> => {
    h.reply = (text) => ({ stdout: text.includes('curlc()') ? '' : parts.map((p) => `@rz FILE=${p}|4096\n`).join('') })
    await h.ops.transferModel(ID, def, () => undefined, new AbortController().signal)
    expect(h.runs.every((r) => !r.text.includes(TOKEN) && !String(r.opts?.stdin ?? '').includes(TOKEN))).toBe(true)
    return h.runs.filter((r) => r.text.includes('curlc()')).map((r) => ({ files: parts.filter((p) => r.text.includes(p)), stdin: String(r.opts?.stdin) }))
  }

  it('asks once per public file, with a token saved or not', async () => {
    for (const token of [TOKEN, null]) {
      const net = hub()
      const down = await transfer(opsHarness({ fetch: net.f, def, token }))
      expect(net.calls).toHaveLength(N)
      expect(down).toEqual([{ files: parts, stdin: '\n' }])
    }
  })

  it('downloads the open files together, then each gated one from a fresh signed address, in order', async () => {
    const gated = [parts[1], parts[4]]
    const net = hub(gated)
    const down = await transfer(opsHarness({ fetch: net.f, def }))
    expect(down.map((d) => d.files)).toEqual([parts.filter((p) => !gated.includes(p)), [parts[1]], [parts[4]]])
    // The first pass used the signatures 1 and 2: the download asks again, because they expire.
    expect(down.slice(1).map((d) => d.stdin)).toEqual([`url = "https://cas.example/${parts[1]}?sig=3"\n`, `url = "https://cas.example/${parts[4]}?sig=4"\n`])
    // Open files once; gated ones without and with the token, for the split and again for the download.
    expect(net.calls).toHaveLength(N - 2 + 2 * 4)
  })

  it('asks again about a file whose first request failed, so a gated one is not taken for an open one', async () => {
    const net = hub([parts[2]], [parts[0], parts[2]])
    const down = await transfer(opsHarness({ fetch: net.f, def }))
    expect(down.map((d) => d.files)).toEqual([parts.filter((p) => p !== parts[2]), [parts[2]]])
    expect(down[1].stdin).toContain('https://cas.example/')
    expect(net.calls.filter((c) => c.name === parts[0])).toHaveLength(2)
    expect(net.calls.filter((c) => c.name === parts[1])).toHaveLength(1)
  })
})

describe('the rental log with the real ssh side', () => {
  let dir = ''
  beforeEach(() => void (dir = mkdtempSync(join(tmpdir(), 'rulz-opt-net-'))))
  afterEach(() => rmSync(dir, { recursive: true, force: true }))

  it('shows a line of the ssh side once, with its time, between the lines around it', async () => {
    const inst: VastInstanceDetail = {
      id: ID,
      label: 'mine',
      status: 'running',
      statusMessage: '',
      gpuName: 'RTX 4090',
      numGpus: 1,
      gpuRamMiB: 24564,
      dollarsPerHour: 0.5,
      storageDollarsPerHour: null,
      diskGb: 60,
      startedAt: null,
      image: 'img',
      intended: 'running',
      routes: []
    }
    const no = async (): Promise<never> => {
      throw new VastApiError('not in this test', 'client', true)
    }
    const api: VastApiClient = {
      searchOffers: no,
      findOffer: no,
      rent: no,
      startInstance: no,
      stopInstance: no,
      destroyInstance: no,
      showInstance: async () => ({ ...inst }),
      listInstances: async () => [{ ...inst }],
      sshKeys: async () => [],
      addSshKey: async () => undefined,
      currentUser: async () => ({ credit: 1 })
    }
    let m: RentalManager | null = null
    const h = opsHarness({ directory: { info: (id) => m?.info(id) ?? null, use: () => () => undefined, note: (id, l) => m?.note(id, l) } })
    m = new RentalManager({
      api,
      ops: h.ops,
      secrets: secretsWith(TOKEN),
      models: { list: () => [] },
      statePath: join(dir, 'remote.json'),
      localEngineBuild: async () => null,
      sshKey: async () => ({ available: false, publicKeyPath: null, publicKey: null }),
      now: () => 1_700_000_000_000
    })
    await m.attach(ID)
    await m.idle()
    h.reply = () => ({ stdout: `@rz ARMED=0\n@rz ERR=no key ${TOKEN}\n` })
    m.note(ID, 'before')
    await h.ops.armWatchdog(ID, { autoStop: { enabled: true, idleMinutes: 30, capHours: 6, apiCountsAsUse: false }, capAt: null, origin: 'attached' })
    m.note(ID, 'after')
    const log = m.log(ID)
    expect(log.filter((l) => l.includes('Watchdog: no key'))).toEqual(['22:13:20 Watchdog: no key ***'])
    expect(log.slice(-3).map((l) => l.slice(9))).toEqual(['before', 'Watchdog: no key ***', 'after'])
    m.dispose()
  })
})
