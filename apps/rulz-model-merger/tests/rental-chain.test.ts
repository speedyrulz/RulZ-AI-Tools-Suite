// The rental service with the whole real chain and a vast.ai that costs nothing: winhost.py --rental, mqo_run.py, the
// engine, its reaper and rental_check.py, all sent to the fake server of tests/rental (its sitecustomize.py refuses every
// other address and stands in for ssh and scp). Windows with ComfyUI's Python only; no GPU, no network, made-up keys.
import { spawn, type ChildProcess } from 'node:child_process'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { join, win32 } from 'node:path'
import { createInterface } from 'node:readline'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { pythonEnv } from '../src/main/win/env'
import { startHostedProcess, startRentalProcess, type HostedSpec, type RentalProcess } from '../src/main/win/processHost'
import { ended, everything, HF_KEY, last, records, setupVast, until, vreq, type VastFake, type VastOptions } from './quant-vast-fakes'

const VENV_PYTHON = 'C:\\ai\\ComfyUI\\venv\\Scripts\\python.exe'
const ENGINE = join(__dirname, '..', 'engine')
const SITE = join(__dirname, 'rental', 'site')
const canRun = process.platform === 'win32' && existsSync(VENV_PYTHON) && existsSync(join(SITE, 'sitecustomize.py'))
vi.setConfig({ testTimeout: 120_000 })

interface Server {
  port: number
  key: string
  account: number
  state: () => Promise<{ machines: number[]; created: Record<string, { label: string }>; deleted: Record<string, { by: string }>; requests: string[] }>
  child: ChildProcess
}
const servers: Server[] = []
const fakes: VastFake[] = []
afterEach(async () => {
  for (const f of fakes.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
  for (const s of servers.splice(0)) s.child.stdin!.end()
})

async function startServer(switches: object = {}): Promise<Server> {
  const child = spawn(VENV_PYTHON, [join(__dirname, 'fixtures', 'win', 'vast_server.py'), JSON.stringify(switches)], { env: pythonEnv({ CUDA_VISIBLE_DEVICES: '-1' }), windowsHide: true, stdio: ['pipe', 'pipe', 'ignore'] })
  const lines = createInterface({ input: child.stdout! })[Symbol.asyncIterator]()
  const next = async (): Promise<any> => JSON.parse((await lines.next()).value as string)
  const s: Server = { ...(await next()), child, state: async () => (child.stdin!.write('\n'), next()) }
  servers.push(s)
  return s
}

interface Chain {
  f: VastFake
  runs: RentalProcess[]
  stage1: ChildProcess[]
}
function chain(s: Server, plan: object, on?: VastFake): Chain {
  const c: Chain = { f: null as unknown as VastFake, runs: [], stage1: [] }
  let fakeStart!: (spec: HostedSpec) => ReturnType<typeof startHostedProcess>
  const testDir = (): string => win32.join(c.f.tree.dir, 'fake-remote')
  /** What the app would start, on a leash: nothing but the fake server can be reached, and no key file of this PC be read. */
  const leashed = <T extends { env?: NodeJS.ProcessEnv }>(spec: T): T => ({
    ...spec,
    env: {
      ...spec.env,
      USERPROFILE: win32.join(testDir(), 'home'),
      HF_HOME: win32.join(testDir(), 'home', 'hf'),
      PYTHONPATH: [SITE, ...(spec.env?.PYTHONPATH ? [spec.env.PYTHONPATH] : [])].join(';'),
      RENTAL_TEST_PORT: String(s.port),
      RENTAL_TEST_DIR: testDir(),
      RENTAL_TEST_SLEEP: '0.1'
    }
  })
  const over: VastOptions['over'] = {
    engineDir: () => ENGINE,
    helpersDir: win32.join(ENGINE, 'win'),
    hasRentalCheck: undefined,
    createWaitMs: 20_000,
    disposeWaitMs: 60_000,
    killMs: 5000,
    rentalRetryMs: [500, 1000, 2000, 4000],
    start: (spec) => (/rental_check\.py$/.test(spec.target[1]) ? startHostedProcess(leashed(spec)) : fakeStart(spec)),
    startRental: (spec) => {
      const p = startRentalProcess(leashed(spec), {
        spawn: (file, args, o) => {
          const child = spawn(file, args, { cwd: o.cwd, env: o.env, windowsHide: true, stdio: ['pipe', 'pipe', 'pipe'] })
          c.stage1.push(child)
          return child
        }
      })
      c.runs.push(p)
      return p
    }
  }
  // The fake short calls of the harness answer for everything before the rental (inspect, node-packs).
  const plain = setupVast()
  fakeStart = (plain.svc as unknown as { d: { start: typeof fakeStart } }).d.start
  fakes.push(plain)
  c.f = setupVast({ on, over })
  fakes.push(c.f)
  const d = (c.f.svc as unknown as { d: { settings: () => object } }).d
  d.settings = () => ({ ...c.f.tree.settings, python: VENV_PYTHON })
  c.f.keys = { VAST_API_KEY: s.key, HF_TOKEN: HF_KEY }
  const usual = c.f.httpAnswer
  c.f.httpAnswer = (m, url) => (url.endsWith('users/current/') ? { status: 200, text: JSON.stringify({ id: s.account }) } : usual(m, url))
  if (!on) {
    mkdirSync(win32.join(testDir(), 'home'), { recursive: true })
    writeFileSync(win32.join(testDir(), 'plan.json'), JSON.stringify(plan))
    mkdirSync(win32.join(c.f.userData, 'ssh'), { recursive: true })
    writeFileSync(win32.join(c.f.userData, 'ssh', 'id_ed25519'), 'not a key')
  }
  return c
}
const noKeys = (f: VastFake, s: Server): void => {
  const all = everything(f)
  expect(all.includes(s.key), 'the vast.ai key was written').toBe(false)
  expect(all.includes(HF_KEY), 'the Hugging Face token was written').toBe(false)
}

describe.runIf(canRun)('the whole chain, offline', () => {
  it('a normal run: rented with the label of its record, the report kept, the machine gone, the record closed', async () => {
    const s = await startServer()
    const { f } = chain(s, { complete_after: 0.5 })
    const job = await f.svc.startMeasure(vreq(f))
    expect(records(f)).toMatchObject([{ id: job.id, state: 'open', account: String(s.account) }])
    await vi.waitFor(() => expect(last(f).status).not.toBe('running'), { timeout: 90_000, interval: 100 })
    const st = await s.state()
    expect(last(f).error).toBeNull()
    expect(last(f)).toMatchObject({ status: 'done', rental: { destroyed: true } })
    expect(f.added).toHaveLength(1)
    const [number] = Object.keys(st.created)
    expect(st.created[number].label).toBe(records(f)[0].label)
    expect(st.deleted[number].by).toMatch(/^runner:/)
    expect(st.machines).toEqual([])
    expect(records(f)).toMatchObject([{ state: 'gone', instances: [Number(number)] }])
    expect(everything(f)).not.toContain('RULZ_RENT_')
    noKeys(f, s)
  })

  it('Cancel before the request that rents: the real marks say that nothing was asked for, and the record closes by itself', async () => {
    const s = await startServer({ offers_delay: 3 })
    const { f } = chain(s, {})
    const job = await f.svc.startMeasure(vreq(f))
    await vi.waitFor(async () => expect((await s.state()).requests.join()).toContain('bundles/'), { timeout: 60_000, interval: 50 })
    f.svc.cancelMeasure(job.id)
    await vi.waitFor(() => expect(last(f).status).not.toBe('running'), { timeout: 60_000, interval: 50 })
    expect(last(f)).toMatchObject({ status: 'cancelled', error: null, rental: { destroyed: null } })
    expect((await s.state()).created).toEqual({})
    expect(records(f)).toMatchObject([{ state: 'gone', instances: [] }])
    noKeys(f, s)
  })

  it('Cancel while it runs: one stop, the engine destroys the machine, and vast.ai confirms it', async () => {
    const s = await startServer()
    const { f } = chain(s, { complete_after: null })
    const job = await f.svc.startMeasure(vreq(f))
    await vi.waitFor(() => expect(last(f).stage).toBe('prepare'), { timeout: 90_000, interval: 50 })
    f.svc.cancelMeasure(job.id)
    await vi.waitFor(() => expect(last(f).status).not.toBe('running'), { timeout: 60_000, interval: 100 })
    expect(last(f)).toMatchObject({ status: 'cancelled', error: null, rental: { destroyed: true } })
    expect((await s.state()).machines).toEqual([])
    expect(f.svc.log(job.id)).not.toMatch(/RULZ_HOST_STOP|could not be delivered/)
    noKeys(f, s)
  })

  it('the app is gone while the machine loads: the engine cleans up without it, and the next start closes the record', async () => {
    const s = await startServer()
    const a = chain(s, { complete_after: null })
    await a.f.svc.startMeasure(vreq(a.f))
    await until(() => a.runs.length === 1, 'the engine')
    await vi.waitFor(() => expect(records(a.f)[0].instances).toHaveLength(1), { timeout: 90_000, interval: 50 })
    a.stage1[0].kill('SIGKILL') // what Windows does to it when the app is gone
    await a.runs[0].done
    expect((await s.state()).machines).toEqual([])
    await ended(a.f)
    // as a crash leaves it: the record was still open
    writeFileSync(win32.join(a.f.rentalsDir, `${records(a.f)[0].id}.json`), JSON.stringify({ ...records(a.f)[0], state: 'open', closedAt: null }))
    const b = chain(s, {}, a.f)
    await b.f.svc.checkOpenRentals()
    expect((await b.f.svc.rentals()).open).toEqual([])
    expect(records(b.f)).toMatchObject([{ state: 'gone' }])
    noKeys(b.f, s)
  })
})
