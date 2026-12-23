// Audit 2026-12-13: B9 (the LoRA merge's move into the models folder), B5 (rental check completeness), B8 (LoRA merge on quit),
// B12 (stale object_info at merge start).
import { spawnSync } from 'node:child_process'
import { existsSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { DEFAULT_LORA_MERGE_RECIPE, type LoraMergeJob, type LoraMergeRecipe } from '@shared/loraMerge'
import { DEFAULT_RECIPE, type MergeRecipe } from '@shared/merge'
import { DEFAULT_SETTINGS } from '@shared/types'
import { LoraMergeService, type WorkerHandle } from '../src/main/loras/service'
import type { LoraWorkerMessage, LoraWorkerRequest } from '../src/main/loras/workerTypes'
import { MoveUnfinishedError as WinMoveUnfinishedError } from '../src/main/merge/modelFiles'
import { MergeRunner, type MergeClient, type MergeConnection } from '../src/main/merge/runner'
import { parseDestroy, parseRentals, rentalVerdict } from '../src/main/quant/rentals'
import { makeLoraEnv, type LoraEnv } from './lora-env'

// The LoRA service's move into the models folder (Windows): the real move, except that a test can hold it back or make it fail.
const moveGate = vi.hoisted(() => ({ wait: null as Promise<void> | null, error: null as Error | null }))
vi.mock('../src/main/merge/modelFiles', async (importOriginal) => {
  const real = await importOriginal<typeof import('../src/main/merge/modelFiles')>()
  return {
    ...real,
    moveNoOverwrite: async (...a: Parameters<typeof real.moveNoOverwrite>) => {
      if (moveGate.wait) await moveGate.wait
      if (moveGate.error) throw moveGate.error
      return real.moveNoOverwrite(...a)
    }
  }
})

vi.mock('../src/main/loras/merge', () => ({
  describeMergeInput: (name: string, header: unknown, error: string | null) => ({ name, readable: !!header, error, sizeBytes: header ? 10 : null }),
  checkLoraMerge: (infos: unknown[]) => ({ inputs: infos, problems: [], warnings: [], totalModules: 1, sharedModules: 1, outputRank: null, estimatedBytes: null })
}))

const hasPython = spawnSync('python', ['--version']).status === 0

// ---- LoRA merge service (B9 caller, B8), on real temp folders ----

const loraEnvs: LoraEnv[] = []
afterEach(() => {
  for (const e of loraEnvs.splice(0)) e.cleanup()
  moveGate.wait = null
  moveGate.error = null
})

const loraRecipe = (): LoraMergeRecipe => ({
  ...DEFAULT_LORA_MERGE_RECIPE,
  inputs: [
    { name: 'a.safetensors', weight: 1 },
    { name: 'b.safetensors', weight: 0.5 }
  ],
  outputName: 'mine'
})
const doneMsg: LoraWorkerMessage = {
  type: 'done',
  sizeBytes: 1234,
  modules: 7,
  rank: { min: 8, max: 16 },
  energyKept: null,
  verify: { ok: true, message: 'ok' },
  metadata: {}
}

function loraSetup() {
  const env = makeLoraEnv()
  loraEnvs.push(env)
  const f = {
    env,
    events: [] as LoraMergeJob[],
    terminated: 0,
    req: null as LoraWorkerRequest | null,
    finish: (_m: LoraWorkerMessage): void => undefined
  }
  const svc = new LoraMergeService({
    settings: env.settings,
    appVersion: '9.9.9',
    newId: () => 'job1',
    readHeader: async (p) => ({ tensors: {}, metadata: {}, headerBytes: 1, fileBytes: 10, headerSha256: `sha:${p}` }),
    runWorker: (req) => {
      f.req = req
      let resolve!: (m: LoraWorkerMessage) => void
      const done = new Promise<LoraWorkerMessage>((r) => (resolve = r))
      // the real worker writes the merged file before it reports 'done'
      f.finish = (m) => {
        if (m.type === 'done') writeFileSync(req.outPath, 'LORA')
        resolve(m)
      }
      const h: WorkerHandle = {
        terminate: () => {
          f.terminated++
          resolve({ type: 'error', message: 'The merge was stopped.' })
        },
        done
      }
      return h
    }
  })
  svc.on('job', (j: LoraMergeJob) => f.events.push(j))
  return { svc, f }
}

const settle = async (cond: () => boolean = () => false): Promise<void> => {
  for (let i = 0; i < 400 && !cond(); i++) await new Promise((r) => setTimeout(r, 5))
}
const started = (f: { req: LoraWorkerRequest | null }): Promise<void> => settle(() => f.req !== null)

describe('B9: the LoRA merge keeps its staged file when the move did not finish', () => {
  it('does not delete the staged output and names where it is (a move that was stopped)', async () => {
    const { svc, f } = loraSetup()
    await svc.start(loraRecipe())
    await started(f)
    moveGate.error = new WinMoveUnfinishedError(f.req!.outPath, join(f.env.loras, 'merged'))
    f.finish(doneMsg)
    await settle(() => svc.jobs()[0].status === 'error')
    const last = f.events[f.events.length - 1]
    expect(last.status).toBe('error')
    expect(last.error).toContain(join(f.env.staging, 'job1', 'mine.safetensors'))
    expect(readFileSync(join(f.env.staging, 'job1', 'mine.safetensors'), 'utf8')).toBe('LORA')
    expect(existsSync(join(f.env.staging, 'job1', 'mine.safetensors.recipe.json'))).toBe(true)
  })
})

describe('B8: LoRA merge dispose on quit', () => {
  it('cancels a running merge and removes only its partial files; later starts are refused', async () => {
    const { svc, f } = loraSetup()
    await svc.start(loraRecipe())
    await started(f)
    writeFileSync(f.req!.outPath, 'PARTIAL')
    await svc.dispose()
    expect(f.terminated).toBe(1)
    expect(readdirSync(f.env.staging)).toEqual([])
    expect(svc.jobs()[0].status).toBe('cancelled')
    await expect(svc.start(loraRecipe())).rejects.toThrow(/closing/)
  })
  it('waits for a merge that is being moved and deletes nothing', async () => {
    let release!: () => void
    moveGate.wait = new Promise<void>((r) => (release = r))
    const { svc, f } = loraSetup()
    await svc.start(loraRecipe())
    await started(f)
    f.finish(doneMsg)
    await settle(() => svc.jobs()[0].status === 'saving')
    expect(svc.jobs()[0].status).toBe('saving')
    let disposed = false
    const p = svc.dispose().then(() => (disposed = true))
    await new Promise((r) => setTimeout(r, 50))
    expect(disposed).toBe(false)
    release()
    await p
    expect(svc.jobs()[0].status).toBe('done')
    expect(readFileSync(join(f.env.loras, 'merged', 'mine.safetensors'), 'utf8')).toBe('LORA')
    expect(f.terminated).toBe(0)
  })
  it('does not hold the quit past its limit when removing the partial file hangs (Codex review)', async () => {
    const { svc, f } = loraSetup()
    const d = (svc as unknown as { d: { unlinkFile: (p: string) => Promise<void>; disposeWaitMs?: number } }).d
    d.unlinkFile = () => new Promise<void>(() => undefined) // never settles
    d.disposeWaitMs = 50
    await svc.start(loraRecipe())
    await started(f)
    const t = Date.now()
    await svc.dispose()
    expect(Date.now() - t).toBeLessThan(2000)
  })
  it('the app quit path disposes the LoRA merge service', () => {
    const src = readFileSync(join(__dirname, '..', 'src', 'main', 'index.ts'), 'utf8')
    const quit = src.slice(src.indexOf("app.on('before-quit'"))
    expect(quit).toMatch(/Promise\.all\(\[[^\]]*loraMerge\.dispose\(\)[^\]]*\]\)/)
  })
  it('does nothing without a merge', async () => {
    const { svc } = loraSetup()
    await expect(svc.dispose()).resolves.toBeUndefined()
  })
})

// ---- B5: rental check ----

describe('B5: rental check completeness', () => {
  // Old: the bash script with its Python printed one RULZ_RENTAL row per marker and a RULZ_RENTAL_END line. Now
  // engine/win/rental_check.py prints one RULZ_RENTALS line, last, with "complete" for the whole list.
  const entry = { id: 'q-1', account: '42', instances: [7] }
  const good = { account: 42, complete: true, error: null, entries: [{ id: 'q-1', listed: [], known: [{ id: 7, state: 'gone' }] }], strangers: [] }
  const line = (o: object): string => `RULZ_RENTALS ${JSON.stringify(o)}\n`

  it('an answer counts only as a whole last line of its own', () => {
    expect(parseRentals(line(good))).not.toBeNull()
    expect(parseRentals(line(good).replace('\n', '\r\n'))).not.toBeNull()
    expect(parseRentals(line(good).slice(0, -5))).toBeNull()
    expect(parseRentals(`x${line(good)}`)).toBeNull()
    expect(parseRentals(line(good).replace('RULZ_RENTALS', 'RULZ_RENTALSX'))).toBeNull()
    expect(rentalVerdict(entry, null).state).toBe('unknown')
  })

  it('an answer with an error or a failed lookup never lets the verdict say gone', () => {
    const verdict = (o: object): string => rentalVerdict(entry, parseRentals(line({ ...good, ...o }))).state
    expect(verdict({ complete: false, error: 'vast.ai could not be reached' })).toBe('unknown')
    expect(verdict({ entries: [{ id: 'q-1', listed: [], known: [{ id: 7, state: 'unknown' }] }] })).toBe('unknown')
    expect(verdict({ entries: [] })).toBe('unknown')
    // Without the error the same evidence says gone.
    expect(verdict({})).toBe('gone')
  })

  // The real script and the engine's own code, with a stand-in for the requests module: no network.
  const script = join(__dirname, '..', 'engine', 'win', 'rental_check.py')
  const ask = (body: string, args: string[] = []): { status: number | null; stdout: string } => {
    const root = mkdtempSync(join(tmpdir(), 'rent-'))
    writeFileSync(join(root, 'requests.py'), `class RequestException(Exception):\n    pass\nclass Answer:\n    def __init__(self, status, data):\n        self.status_code, self.data = status, data\n    def json(self):\n        return self.data\n    def raise_for_status(self):\n        pass\ndef request(method, url, **k):\n${body}\ndef get(url, **k):\n    return request("GET", url)\n`)
    const file = join(root, 'request.json')
    writeFileSync(file, JSON.stringify({ entries: [{ id: 'q-1', label: 'mqo-rmm-q-1-0a1b2c3d', instances: [7] }], namespace: 'mqo-rmm-' }))
    const r = spawnSync('python', [script, ...(args.length ? args : ['--request', file])], {
      env: { SystemRoot: process.env.SystemRoot, PATH: process.env.PATH, PYTHONPATH: `${root}${process.platform === 'win32' ? ';' : ':'}${join(__dirname, '..', 'engine')}`, VAST_API_KEY: 'made-up-key-0123', HF_TOKEN: '', CIVITAI_TOKEN: '', PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' }
    })
    expect(r.stdout.toString() + r.stderr.toString()).not.toContain('made-up-key-0123')
    return { status: r.status, stdout: r.stdout.toString() }
  }

  it.skipIf(!hasPython)('the real script: what it prints is read here, and a raising lookup is "unknown"', () => {
    const down = ask('    raise RequestException("down made-up-key-0123")')
    expect(down.status).toBe(0)
    const a = parseRentals(down.stdout)!
    expect(a).toMatchObject({ complete: false, account: null })
    expect(a.entries.get('q-1')).toEqual({ listed: [], known: new Map([[7, 'unknown']]) })
    expect(rentalVerdict(entry, a, true).state).toBe('unknown')

    const answers = (list: string): string => `    if url.endswith("users/current/"):\n        return Answer(200, {"id": 42})\n    if url.endswith("instances/"):\n        return Answer(200, {"instances": ${list}})\n    return Answer(404, {})`
    const gone = parseRentals(ask(answers('[]')).stdout)!
    expect(gone).toMatchObject({ account: '42', complete: true, error: null })
    expect(rentalVerdict(entry, gone)).toEqual({ state: 'gone' })

    const there = parseRentals(ask(answers('[{"id": 7, "label": "mqo-rmm-q-1-0a1b2c3d", "actual_status": "running", "dph_total": 0.5}, {"id": 8, "label": "mqo-rmm-other-1", "actual_status": "loading", "dph_total": 0.4}, {"id": 9, "label": None}]')).stdout)!
    expect(rentalVerdict(entry, there)).toEqual({ state: 'alive', machines: [{ id: 7, status: 'running', dph: 0.5 }] })
    expect(there.strangers).toEqual([{ id: 8, label: 'mqo-rmm-other-1', status: 'loading', dph: 0.4 }])
  }, 60_000)

  it.skipIf(!hasPython)('the real script refuses to destroy a machine with another label', () => {
    const body = '    if method == "DELETE":\n        raise SystemExit("must not be asked")\n    return Answer(200, {"instances": {"id": 7, "label": "someone-else", "actual_status": "running"}})'
    const r = ask(body, ['--destroy', '7', '--label', 'mqo-rmm-q-1-0a1b2c3d'])
    expect(parseDestroy(r.stdout)).toMatchObject({ ok: false, error: expect.stringMatching(/does not have the label/) })
  }, 60_000)
})

// ---- B12: stale object_info at merge start ----

describe('B12: a model file added after the node lists were cached', () => {
  it('asks the server again once before refusing the merge', async () => {
    const info = (files: string[]): Record<string, unknown> => ({
      UNETLoader: { input: { required: { unet_name: [files] } } },
      ModelSave: {},
      ModelMergeSimple: {}
    })
    const lists = [info(['a.safetensors']), info(['a.safetensors', 'b.safetensors'])]
    const objectInfo = vi.fn(async () => lists.shift() ?? info(['a.safetensors', 'b.safetensors']))
    const client = {
      objectInfo,
      queuePrompt: vi.fn(async () => ({ promptId: 'p1', number: 1 })),
      history: vi.fn(async () => null),
      queue: vi.fn(async () => ({ running: [], pending: ['p1'] })),
      deletePending: vi.fn(async () => undefined),
      interrupt: vi.fn(async () => undefined),
      openEvents: vi.fn(() => ({ close: () => undefined }))
    } as unknown as MergeClient
    const conn: MergeConnection = { url: 'http://127.0.0.1:8288', reachable: true, own: false, sharedQueueAccepted: true, version: '0.46.0' }
    const runner = new MergeRunner({
      client: () => client,
      getConnection: async () => conn,
      getOwnRecord: () => null,
      ownSettings: () => DEFAULT_SETTINGS.ownServer,
      appVersion: '0.0.0',
      newId: () => 'job-1',
      pollMs: 3_600_000,
      findRetryMs: 1
    })
    // The first look fills the cache without b.
    await runner.inspect({ kind: 'diffusion', mode: 'weighted', a: 'a.safetensors', b: 'b.safetensors', c: null, loras: [] })
    const recipe: MergeRecipe = { ...DEFAULT_RECIPE, a: 'a.safetensors', b: 'b.safetensors', outputName: 'merged' }
    const job = await runner.start(recipe)
    expect(job.status).not.toBe('error')
    expect(objectInfo).toHaveBeenCalledTimes(2)
    await runner.cancel(job.id).catch(() => undefined)
  })
})
