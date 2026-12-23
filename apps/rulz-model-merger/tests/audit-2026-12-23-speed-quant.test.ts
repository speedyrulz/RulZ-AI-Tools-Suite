import { spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, statSync, utimesSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join, win32 } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_MEASURE, DEFAULT_VERIFY, type QuantMeasureRequest, type QuantVerifyRequest } from '@shared/quant'
import { engineSpec, fileIdentity, onlineSpec, sameIdentity, shaCacheText } from '../src/main/quant/winEngine'
import { called, codes, setupVast, TOKENS, vreq, workflow, type VastFake } from './quant-vast-fakes'
import { engineRun, finishBuild, GUARD, inspectData, lastJob, manifest, putLpips, setupWin, SHA, tick, until, type WinFake } from './quant-win-fakes'

// Speed audit of Quantize: one `mqo inspect` per unchanged model file, one custom node load per minute of form edits, and
// one checksum per build or verification. What guards a build or a rental is still read fresh.

const made: Array<WinFake | VastFake> = []
afterEach(async () => {
  for (const f of made.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
})
const win = (opts?: Parameters<typeof setupWin>[0]): WinFake => {
  const f = setupWin(opts)
  made.push(f)
  return f
}
const inspects = (f: WinFake): number => f.host.runs.filter((r) => r.spec.target[2] === 'inspect').length

describe('mqo inspect runs once for an unchanged file', () => {
  const measure = (over: Partial<QuantMeasureRequest>): QuantMeasureRequest => ({ ...DEFAULT_MEASURE, device: { kind: 'cpu' }, source: 'x.safetensors', workflowPath: '', prompts: ['a'], seeds: [1], ...over })

  it('ten prompt edits of the measure form start one inspect', async () => {
    const f = win()
    for (let i = 0; i < 10; i++) await f.svc.checkMeasure(measure({ prompts: [`a fox ${i}`] }))
    expect(inspects(f)).toBe(1)
  })

  it("the queue's precheck and the start after it share one inspect", async () => {
    const f = win()
    expect((await f.svc.inspect('x.safetensors')).problems).toEqual([])
    await f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'out' })
    await until(() => engineRun(f, 'build') !== null, 'build')
    finishBuild(f, engineRun(f, 'build')!)
    await until(() => lastJob(f).status !== 'running', 'end')
    expect(lastJob(f).status).toBe('done')
    expect(inspects(f)).toBe(1)
  })

  it('checks that overlap share the run; dispose() ends it for all of them', async () => {
    const f = win()
    f.holdInspect = true
    const all = Promise.all([1, 2, 3, 4].map(() => f.svc.inspect('x.safetensors')))
    await until(() => inspects(f) > 0, 'inspect')
    await tick(20)
    expect(inspects(f)).toBe(1)
    await f.svc.dispose()
    for (const r of await all) expect(r.problems).toEqual(['The app is closing.'])
    expect((await f.svc.inspect('x.safetensors')).problems).toEqual(['The app is closing.'])
    expect(inspects(f)).toBe(1)
  })

  it('a new size, a new time or another Python inspects again', async () => {
    const f = win()
    await f.svc.inspect('x.safetensors')
    writeFileSync(f.source, Buffer.alloc(4001))
    await f.svc.inspect('x.safetensors')
    expect(inspects(f)).toBe(2)
    utimesSync(f.source, 1_600_000_000, 1_600_000_000)
    await f.svc.inspect('x.safetensors')
    expect(inspects(f)).toBe(3)
    f.tree.settings.python = 'C:\\other\\python.exe'
    await f.svc.inspect('x.safetensors')
    expect(inspects(f)).toBe(4)
    await f.svc.inspect('x.safetensors')
    expect(inspects(f)).toBe(4)
  })

  it('an answer is not kept when the file changed while it was read', async () => {
    const f = win()
    f.holdInspect = true
    const first = f.svc.inspect('x.safetensors')
    await until(() => inspects(f) === 1, 'inspect')
    const before = statSync(f.source)
    writeFileSync(f.source, Buffer.alloc(4100))
    const h = engineRun(f, 'inspect')!
    h.say(`${f.inspectJson}\n`)
    h.exit(0)
    expect((await first).problems).toEqual([])
    // Even with the old size and time back: that answer may describe the other content.
    writeFileSync(f.source, Buffer.alloc(4000))
    utimesSync(f.source, before.atime, before.mtime)
    f.holdInspect = false
    await f.svc.inspect('x.safetensors')
    expect(inspects(f)).toBe(2)
  })

  it('a failed inspect is tried again', async () => {
    const f = win()
    f.inspectCode = 2
    expect((await f.svc.inspect('x.safetensors')).problems).toEqual(['not a safetensors file'])
    f.inspectCode = 0
    expect((await f.svc.inspect('x.safetensors')).problems).toEqual([])
    expect(inspects(f)).toBe(2)
  })

  it('free disk space is read on every call', async () => {
    let free = 999999999999
    const big = JSON.stringify(inspectData({ non_quantizable_bytes: 5000 }))
    const f = win({ over: { freeSpace: async () => free } })
    f.inspectJson = big
    expect((await f.svc.inspect('x.safetensors')).warnings).toEqual([])
    free = 10
    expect((await f.svc.inspect('x.safetensors')).warnings.join()).toMatch(/free; the result needs/)
    expect(inspects(f)).toBe(1)
  })
})

describe('custom node packs are read once for a row of form edits', () => {
  const packsOut = (bytes: number, over: Record<string, unknown> = {}, missing: string[] = []): { code: number; stdout: string } => ({
    code: 0,
    stdout: `${JSON.stringify({ schema: 'mqo/1', kind: 'node-packs', packs: [{ name: 'pack-a', path: 'C:\\c\\pack-a', method: 'git', files: 2, bytes, classes: ['X'], problem: null, modified: [], ...over }], missing, builtin: 11 })}\n`
  })
  const runs = (f: VastFake): number => called(f, 'node-packs').length
  const vast = (): VastFake => {
    const f = setupVast()
    f.nodePacksOut = packsOut(1000)
    made.push(f)
    return f
  }
  const packCode = (c: { issues: Array<{ code: string }> }): string => c.issues.find((i) => /^node-packs-[0-9a-f]{12}$/.test(i.code))!.code

  it('ten edits load the nodes once; after a minute they are loaded again', async () => {
    const f = vast()
    const seen = new Set<string>()
    for (let i = 0; i < 10; i++) seen.add(packCode(await f.svc.checkMeasure(vreq(f, { prompts: [`a fox ${i}`], seeds: [i + 1] }))))
    expect(runs(f)).toBe(1)
    expect(seen.size).toBe(1)
    f.clock += 60_000
    await f.svc.checkMeasure(vreq(f))
    expect(runs(f)).toBe(2)
  })

  it('the Check button reads the packs again within the minute', async () => {
    const f = vast()
    const old = packCode(await f.svc.checkMeasure(vreq(f)))
    f.nodePacksOut = packsOut(2000)
    expect(packCode(await f.svc.checkMeasure(vreq(f)))).toBe(old)
    const now = packCode(await f.svc.checkMeasure(vreq(f), true))
    expect(now).not.toBe(old)
    expect(runs(f)).toBe(2)
    expect(packCode(await f.svc.checkMeasure(vreq(f)))).toBe(now)
  })

  it('checks that overlap share one run', async () => {
    const f = vast()
    const all = await Promise.all([1, 2, 3, 4].map((i) => f.svc.checkMeasure(vreq(f, { prompts: [`p${i}`] }))))
    expect(runs(f)).toBe(1)
    expect(new Set(all.map(packCode)).size).toBe(1)
  })

  it('a workflow with other node types is looked up by itself', async () => {
    const f = vast()
    await f.svc.checkMeasure(vreq(f))
    const wf = JSON.parse(readFileSync(f.workflowPath, 'utf8')) as Record<string, { class_type: string; inputs: Record<string, unknown> }>
    wf['7'].class_type = 'OtherSampler'
    writeFileSync(f.workflowPath, JSON.stringify(wf))
    await f.svc.checkMeasure(vreq(f))
    expect(runs(f)).toBe(2)
  })

  it('the price check and the start always read the packs, and the next check shows what the price check found', async () => {
    const f = vast()
    const old = packCode(await f.svc.checkMeasure(vreq(f)))
    f.nodePacksOut = packsOut(2000)
    await f.svc.vastDryRun(vreq(f))
    expect(runs(f)).toBe(2)
    const now = packCode(await f.svc.checkMeasure(vreq(f)))
    expect(now).not.toBe(old)
    expect(runs(f)).toBe(2)
    await f.svc.startMeasure(vreq(f, { confirmed: [TOKENS, now] }))
    expect(runs(f)).toBe(3)
    await until(() => f.rentals.length === 1, 'the engine')
    f.rentals[0].close(2)
    await until(() => f.mjobs[f.mjobs.length - 1].status !== 'running', 'end')
  })

  it('a pack that changed after the check makes the start refuse, and the next check asks for the new one', async () => {
    const f = vast()
    const old = packCode(await f.svc.checkMeasure(vreq(f)))
    f.nodePacksOut = packsOut(2000)
    await expect(f.svc.startMeasure(vreq(f, { confirmed: [TOKENS, old] }))).rejects.toThrow(/Confirm first/)
    expect(f.rentals).toHaveLength(0)
    expect(packCode(await f.svc.checkMeasure(vreq(f)))).not.toBe(old)
  })

  it('a check that began before a fresh read never puts its older answer back', async () => {
    const f = vast()
    // The first run answers only when the test lets it.
    let answer: (a: VastFake['nodePacksOut']) => void = () => undefined
    f.nodePacksOut = new Promise((r) => (answer = r)) as unknown as VastFake['nodePacksOut']
    const slow = f.svc.checkMeasure(vreq(f))
    await until(() => runs(f) === 1, 'the first run')
    await tick(20)
    f.nodePacksOut = packsOut(2000)
    await f.svc.vastDryRun(vreq(f))
    const now = packCode(await f.svc.checkMeasure(vreq(f)))
    answer(packsOut(1000))
    expect(packCode(await slow)).not.toBe(now)
    expect(packCode(await f.svc.checkMeasure(vreq(f)))).toBe(now)
    expect(runs(f)).toBe(2)
  })

  it('what blocks a rental is not kept: a failure, a missing node, a pack problem, too large packs', async () => {
    const f = vast()
    const bad: Array<[{ code: number; stdout: string }, string]> = [
      [{ code: 1, stdout: '' }, 'block:node-packs-failed'],
      [packsOut(1, {}, ['Gone']), 'block:node-missing'],
      [packsOut(1, { problem: 'pack-a cannot be sent' }), 'block:pack-problem'],
      [packsOut(900 * 1024 ** 2), 'block:packs-too-large']
    ]
    let n = 0
    for (const [out, code] of bad) {
      f.nodePacksOut = out
      expect(codes(await f.svc.checkMeasure(vreq(f)))).toContain(code)
      expect(runs(f)).toBe(++n)
    }
    f.nodePacksOut = packsOut(1000)
    packCode(await f.svc.checkMeasure(vreq(f)))
    expect(runs(f)).toBe(5)
  })
})

const PYTHON = process.env.RULZ_TEST_PYTHON || 'python'
const pyEnv = { ...process.env, PYTHONUTF8: '1', PYTHONDONTWRITEBYTECODE: '1' }
// The engine's file helpers import torch. The app writes a Windows path, so this is for Windows only.
const hasEngine = process.platform === 'win32' && spawnSync(PYTHON, ['-c', 'import torch'], { env: pyEnv, windowsHide: true, timeout: 60_000 }).status === 0

describe('the checksum of the model is handed to the engine', () => {
  const cacheFile = (f: WinFake): string => win32.join(f.runDir, 'model.sha256.json')
  const expected = (path: string): string => {
    const st = statSync(path, { bigint: true })
    return `{"path": ${JSON.stringify(path)}, "size": ${st.size}, "mtime_ns": ${st.mtimeNs}, "sha256": "${SHA}"}\n`
  }
  const toBuild = async (f: WinFake): Promise<NonNullable<ReturnType<typeof engineRun>>> => {
    await f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'out' })
    await until(() => engineRun(f, 'build') !== null, 'build')
    return engineRun(f, 'build')!
  }

  it('the text keeps every digit of the time and wants a real sha256', () => {
    const id = { size: 25_769_803_776n, mtimeNs: 1_766_448_000_123_456_700n }
    expect(shaCacheText('C:/m/a.safetensors', id, SHA.toUpperCase())).toBe(
      `{"path": "C:\\\\m\\\\a.safetensors", "size": 25769803776, "mtime_ns": 1766448000123456700, "sha256": "${SHA}"}\n`
    )
    expect(shaCacheText('C:\\m\\a.safetensors', id, 'abc')).toBeNull()
  })

  // The real file on the real file system: Node and Python must read the same time and path.
  it.skipIf(!hasEngine)("the engine takes the app's file instead of hashing, until the model changes", async () => {
    const dir = realpathSync(mkdtempSync(join(tmpdir(), 'rulz-sha-')))
    try {
      const model = join(dir, 'm é.safetensors')
      const cache = join(dir, 'model.sha256.json')
      writeFileSync(model, 'x'.repeat(100))
      // Not the real digest, so the answer shows where it came from.
      const text = shaCacheText(model, (await fileIdentity(model))!, SHA)!
      const ask = (): string => {
        writeFileSync(cache, text)
        const code = 'import sys; sys.path.insert(0, sys.argv[1]); from mqo.inspect_model import file_sha256; print(file_sha256(sys.argv[2], sys.argv[3]))'
        const r = spawnSync(PYTHON, ['-c', code, join(__dirname, '..', 'engine'), model, cache], { env: pyEnv, windowsHide: true, encoding: 'utf8', timeout: 60_000 })
        expect(r.status, r.stderr).toBe(0)
        return r.stdout.trim()
      }
      expect(ask()).toBe(SHA)
      utimesSync(model, 1_600_000_000, 1_600_000_000)
      expect(ask()).not.toBe(SHA)
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  }, 120_000)

  it('a file that changed is another one; a folder or a missing file has no identity', async () => {
    const dir = realpathSync(mkdtempSync(win32.join(tmpdir(), 'rulz-sha-')))
    try {
      const p = win32.join(dir, 'a.bin')
      writeFileSync(p, 'one')
      const a = (await fileIdentity(p))!
      expect(sameIdentity(a, (await fileIdentity(p))!)).toBe(true)
      utimesSync(p, 1_600_000_000, 1_600_000_000)
      expect(sameIdentity(a, (await fileIdentity(p))!)).toBe(false)
      expect(await fileIdentity(dir)).toBeNull()
      expect(await fileIdentity(win32.join(dir, 'gone'))).toBeNull()
    } finally {
      rmSync(dir, { recursive: true, force: true })
    }
  })

  it('only a build gets the variable, and an inherited one reaches no run', () => {
    const s = { comfyDir: 'C:\\c', python: '' }
    const base = { RULZ_SHA_CACHE: 'C:\\evil.json', PATH: 'x' }
    const spec = (args: string[], shaCache?: string | null): string | undefined =>
      engineSpec(s, { helpersDir: 'C:\\h', cwd: 'C:\\r', args, device: { kind: 'cpu' }, shaCache }, base).env?.RULZ_SHA_CACHE
    expect(spec(['build', 'r.json'], 'C:\\r\\model.sha256.json')).toBe('C:\\r\\model.sha256.json')
    expect(spec(['build', 'r.json'])).toBeUndefined()
    expect(spec(['verify', 'job.json'], 'C:\\r\\model.sha256.json')).toBeUndefined()
    expect(onlineSpec(s, { helpersDir: 'C:\\h', cwd: 'C:\\r', args: ['run', 'job.json'], keys: {} }, base).env?.RULZ_SHA_CACHE).toBeUndefined()
  })

  it('a build finds the checksum file; the app still hashes the source itself', async () => {
    const f = win()
    const h = await toBuild(f)
    expect(f.hashCalls).toEqual([f.source])
    expect(readFileSync(cacheFile(f), 'utf8')).toBe(expected(f.source))
    expect(h.spec.env?.RULZ_SHA_CACHE).toBe(cacheFile(f))
    expect(engineRun(f, 'inspect')!.spec.env?.RULZ_SHA_CACHE).toBeUndefined()
    finishBuild(f, h)
    await until(() => lastJob(f).status !== 'running', 'end')
    expect(lastJob(f).status).toBe('done')
  })

  it('a source that changes while it is hashed gives no file: the engine hashes it and refuses', async () => {
    const f = win()
    let open: () => void = () => undefined
    f.hashGate = new Promise((r) => (open = r))
    await f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'out' })
    await until(() => f.hashCalls.length === 1, 'hash')
    writeFileSync(f.source, Buffer.alloc(4000, 1))
    utimesSync(f.source, 1_600_000_000, 1_600_000_000)
    open()
    await until(() => engineRun(f, 'build') !== null, 'build')
    const h = engineRun(f, 'build')!
    expect(existsSync(cacheFile(f))).toBe(false)
    expect(h.spec.env?.RULZ_SHA_CACHE).toBeUndefined()
    h.err(`${GUARD}\n`)
    h.exit(2)
    await until(() => lastJob(f).status === 'error', 'end')
  })

  const OUT = 'x_int8.safetensors'
  const verifySetup = (): WinFake => {
    const f = win({ files: ['text_encoders/enc.safetensors', 'vae/sub/vae.safetensors'], over: { readFileText: async () => JSON.stringify(workflow()) } })
    const target = win32.join(f.models, 'diffusion_models', 'quantized', OUT)
    mkdirSync(win32.dirname(target), { recursive: true })
    writeFileSync(target, 'quantized')
    writeFileSync(
      `${target}.recipe.json`,
      JSON.stringify({
        app: 'RulZ Model Merger',
        appVersion: '0.9.0',
        kind: 'quick-quantize',
        createdAt: '2026-11-30T10:00:00.000Z',
        recipe: { source: 'x.safetensors', format: 'int8_convrot', outputName: 'x_int8' },
        engineCommit: manifest.commit,
        sourceSha256: SHA,
        mqoRecipe: { schema: 'mqo/1', kind: 'recipe', model: { name: 'x.safetensors', sha256: SHA }, mode: 'reference', default_format: 'bf16', layers: { l0: 'int8_convrot' }, output_name: OUT }
      })
    )
    putLpips(f)
    return f
  }
  const verifyReq: QuantVerifyRequest = { ...DEFAULT_VERIFY, target: `quantized/${OUT}`, workflowPath: 'C:\\w\\flow.json', prompts: ['a fox'], seeds: [11], device: { kind: 'gpu', index: 0 } }

  it('a verification finds the checksum in its run folder, without a variable', async () => {
    const f = verifySetup()
    await f.svc.startVerify(verifyReq)
    await until(() => engineRun(f, 'verify') !== null, 'verify')
    expect(readFileSync(cacheFile(f), 'utf8')).toBe(expected(f.source))
    const h = engineRun(f, 'verify')!
    expect(h.spec.env?.RULZ_SHA_CACHE).toBeUndefined()
    // The engine looks for the very path that job.json names.
    const job = JSON.parse(readFileSync(win32.join(f.runDir, 'job.json'), 'utf8')) as { model: { source: string } }
    expect(JSON.parse(readFileSync(cacheFile(f), 'utf8')).path).toBe(job.model.source)
    h.exit(2)
    await until(() => f.verifyJobs[f.verifyJobs.length - 1].status === 'error', 'end')
  })

  it('an original with another checksum leaves no file', async () => {
    const f = verifySetup()
    f.hash = 'd'.repeat(64)
    await f.svc.startVerify(verifyReq)
    await until(() => f.verifyJobs[f.verifyJobs.length - 1]?.status === 'error', 'end')
    expect(f.verifyJobs[f.verifyJobs.length - 1].error).toMatch(/checksum differs/)
    expect(existsSync(cacheFile(f))).toBe(false)
  })
})
