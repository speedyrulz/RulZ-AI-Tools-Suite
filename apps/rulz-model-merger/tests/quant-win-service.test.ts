import { mkdirSync, readFileSync, symlinkSync, writeFileSync } from 'node:fs'
import { win32 } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { DEFAULT_MEASURE, QUANT_VAST_UNAVAILABLE, type QuantKeysStatus, type QuantMeasureRequest, type QuantMix, type QuantReport, type QuantReportMeta } from '@shared/quant'
import { relName, type QuantOptimizerApi, type QuantReportsApi, type QuantServiceDeps } from '../src/main/quant/service'
import { CTRL_C_EXIT, type FakeHosted } from './fixtures/fakeHosted'
import { MEMORY_GUARD_NOTE } from '../src/main/quant/logic'
import { pythonOf } from '../src/main/server/launch'
import { GPUS, HELPERS, PROBE_OUT, SHA, engineRun, finishBuild, lastJob, putLpips, setupWin, until, type WinFake } from './quant-win-fakes'

// The Windows parts of the Quantize service besides the quick build (quant-service.test.ts): the probe, the model list,
// the engine check, the report's source, mix builds, and the refusal of vast.ai rentals.

const made: WinFake[] = []
function setup(opts: Parameters<typeof setupWin>[0] = {}): WinFake {
  const f = setupWin(opts)
  made.push(f)
  return f
}
afterEach(async () => {
  for (const f of made.splice(0)) {
    await f.svc.dispose()
    f.tree.cleanup()
  }
})

const reportObj = (): QuantReport => ({
  schema: 'mqo/1',
  kind: 'report',
  model: { name: 'x.safetensors', sha256: SHA },
  non_quantizable_bytes: 10,
  layers: [{ name: 'l0', block: 'b', kind: 'attn', shape: [8, 8], params: 64, allowed: ['bf16', 'int8_convrot', 'nvfp4'], bytes: { bf16: 128, int8_convrot: 70, nvfp4: 40 }, error: {} }]
})

function fakeReports(): QuantReportsApi & { items: Map<string, { meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }> } {
  const items = new Map<string, { meta: QuantReportMeta; report: QuantReport; mixes: QuantMix[] }>()
  return {
    items,
    async list() {
      return [...items.values()].map((i) => i.meta)
    },
    async get(id: string) {
      const i = items.get(id)
      if (!i) throw new Error('That report is not known.')
      return i
    },
    async add(text: string, opts: { origin: 'measured' | 'imported'; source: string | null; measureJobId: string | null }) {
      const report = JSON.parse(text) as QuantReport
      const meta: QuantReportMeta = {
        id: `r-${items.size + 1}`,
        name: 'x',
        origin: opts.origin,
        source: opts.source,
        modelName: report.model.name,
        modelSha256: report.model.sha256,
        reportSha256: 'c'.repeat(64),
        createdAt: 1,
        layers: report.layers.length,
        hasTiming: false,
        measureJobId: opts.measureJobId
      }
      items.set(meta.id, { meta, report, mixes: [] })
      return meta
    },
    async setSource(id: string, source: string | null) {
      const i = items.get(id)!
      i.meta = { ...i.meta, source }
      return i.meta
    },
    async saveMixes(id: string, mixes: QuantMix[]) {
      items.get(id)!.mixes = mixes
      return mixes
    },
    async remove(id: string) {
      items.delete(id)
    }
  }
}

const fakeOptimizer: QuantOptimizerApi = {
  computeAssignments: () => ({ assignments: { l0: 'nvfp4' }, notes: [], effectiveSpeedWeight: 0 }),
  computeEstimates: () => ({ bytes: 1234, bf16Bytes: 5000, stepMs: 7, baselineStepMs: 9, sumRelMse: 0.02, counts: { bf16: 0, int8_convrot: 0, nvfp4: 1 }, slowerLayers: 0 }),
  makeRecipe: (_r, reportSha, settings, _a, stem) => ({ schema: 'mqo/1', kind: 'recipe', layers: { l0: 'nvfp4' }, report_sha256: reportSha, mode: settings.mode, output_name: `${stem}.safetensors`, model: { name: 'x.safetensors', sha256: SHA } })
}

const keysStatus = (): QuantKeysStatus =>
  ({
    encryptionAvailable: true,
    set: { VAST_API_KEY: true, HF_TOKEN: false, CIVITAI_TOKEN: false },
    from: { VAST_API_KEY: 'app', HF_TOKEN: null, CIVITAI_TOKEN: null },
    envVar: { VAST_API_KEY: null, HF_TOKEN: null, CIVITAI_TOKEN: null },
    sshKey: { exists: true, publicKey: 'ssh-ed25519 AAAA', fingerprint: 'SHA256:x' }
  }) as unknown as QuantKeysStatus

function withReports(opts: Parameters<typeof setupWin>[0] = {}): WinFake & { reports: ReturnType<typeof fakeReports> } {
  const reports = fakeReports()
  const f = setup({ ...opts, over: { reports, optimizer: fakeOptimizer, ...opts.over } }) as WinFake & { reports: ReturnType<typeof fakeReports> }
  f.reports = reports
  return f
}

async function reportWithMix(f: WinFake & { reports: ReturnType<typeof fakeReports> }, source: string | null): Promise<QuantReportMeta> {
  const meta = await f.reports.add(JSON.stringify(reportObj()), { origin: 'imported', source: null, measureJobId: null })
  if (source) await f.reports.setSource(meta.id, source)
  const mix: QuantMix = {
    id: 'm-1',
    name: 'Small',
    settings: { mode: 'error_budget', budget: 0.08, targetGb: 0, speedWeight: 0.25, int8Threshold: 0.01, pins: {} },
    createdAt: 1,
    updatedAt: 1
  }
  await f.svc.saveMixes(meta.id, [mix])
  return f.reports.items.get(meta.id)!.meta
}

describe('probe on Windows', () => {
  it('checks ComfyUI\'s Python without a GPU, and lists the GPUs, free disk and free memory', async () => {
    const f = setup()
    const p = await f.svc.probe()
    expect(p).toMatchObject({
      ok: true,
      installed: true,
      python: '3.12.3',
      torch: '2.8.0',
      psutil: '7.0.0',
      cuda: true,
      gpus: GPUS.map((g) => g.name),
      freeDiskBytes: 999999999999,
      freeRamBytes: 64 * 1024 ** 3,
      systemdRun: false,
      problems: []
    })
    expect(p.warnings).toContain(MEMORY_GUARD_NOTE)
    expect(p.warnings.join(' ')).not.toMatch(/systemd|WSL/)
    expect(f.pythonCalls).toHaveLength(1)
    expect(f.pythonCalls[0].python).toBe(pythonOf(f.tree.settings))
    expect(f.pythonCalls[0].args[0]).toBe('-c')
    expect(f.pythonCalls[0].args[1]).toContain('import psutil')
    expect(f.pythonCalls[0].env.CUDA_VISIBLE_DEVICES).toBe('-1')
  })

  it("lpips is read from the app's own folder (what Verify uses), not ComfyUI's Python (item 11)", async () => {
    const f = setup()
    const LPIPS_NOTE = 'The lpips package is not installed. Quantizing and measuring do not need it; Verify uses it for its LPIPS score. Install lpips adds it to a folder of this app.'
    // ComfyUI's Python has lpips, the app folder has not: the warning shows.
    f.python = { code: 0, stdout: PROBE_OUT.replace('RULZ_LPIPS=\n', 'RULZ_LPIPS=0.1.4\n'), stderr: '' }
    const none = await f.svc.probe()
    expect(none.lpips).toBeNull()
    expect(none.warnings).toContain(LPIPS_NOTE)
    // The app folder has it, ComfyUI's Python has not: no warning, and its version.
    f.python = { code: 0, stdout: PROBE_OUT, stderr: '' }
    putLpips(f, '0.1.5')
    const there = await f.svc.probe()
    expect(there.lpips).toBe('0.1.5')
    expect(there.warnings.join(' ')).not.toMatch(/lpips/)
  })

  it('a Python without psutil, a missing ComfyUI folder and a broken engine are problems', async () => {
    const f = setup()
    f.python = { code: 0, stdout: 'RULZ_PYTHON=3.12.3\nRULZ_TORCH=2.8.0\nRULZ_SAFETENSORS=0.6\nRULZ_PSUTIL_ERR=No module named \'psutil\'\n', stderr: '' }
    f.verifyError = new Error('The bundled engine file mqo/a.py does not match its checksum. Reinstall the app.')
    const p = await f.svc.probe()
    expect(p.ok).toBe(false)
    expect(p.installed).toBe(false)
    expect(p.problems).toEqual(
      expect.arrayContaining([
        'The bundled engine cannot be used: The bundled engine file mqo/a.py does not match its checksum. Reinstall the app.',
        "Python has no working psutil, which the memory guard needs: No module named 'psutil'."
      ])
    )
    const g = setup({ over: { settings: () => ({ ...f.tree.settings, comfyDir: win32.join(f.tree.dir, 'nope') }) } })
    expect((await g.svc.probe()).problems.join(' ')).toMatch(/ComfyUI folder was not found/)
  })

  it('a failed engine check is tried again next time; a passed one is not repeated', async () => {
    const f = setup()
    f.verifyError = new Error('missing')
    expect((await f.svc.probe()).installed).toBe(false)
    f.verifyError = null
    expect((await f.svc.probe()).installed).toBe(true)
    await f.svc.probe()
    expect(f.verifyCalls).toHaveLength(2)
  })
})

describe('model list and source check on Windows', () => {
  it('follows junctions and links into other folders, skips loops, and names files with "/"', async () => {
    const f = setup()
    const outside = win32.join(f.tree.dir, 'elsewhere')
    mkdirSync(win32.join(outside, 'deep'), { recursive: true })
    writeFileSync(win32.join(outside, 'deep', 'far.SAFETENSORS'), '')
    symlinkSync(outside, win32.join(f.models, 'diffusion_models', 'linked'), 'junction')
    // A junction back up to the folder itself: a loop.
    symlinkSync(win32.join(f.models, 'diffusion_models'), win32.join(f.models, 'diffusion_models', 'loop'), 'junction')
    const list = await f.svc.list()
    expect(list).toContain('linked/deep/far.SAFETENSORS')
    expect(list).toContain('x.safetensors')
    expect(list.some((n) => n.includes('\\'))).toBe(false)
    expect(list.filter((n) => n.startsWith('loop/'))).toEqual([])
  })

  it('an engine that cannot be used is a problem of the source check; no engine run is started', async () => {
    const f = setup()
    f.verifyError = new Error("The engine's Windows helper mqo_run.py is missing from this app (C:\\app\\engine\\win\\mqo_run.py). Reinstall the app.")
    const info = await f.svc.inspect('x.safetensors')
    expect(info.problems[0]).toMatch(/^The engine cannot be used: The engine's Windows helper mqo_run\.py is missing/)
    expect(f.specs).toEqual([])
  })

  it('a quantize needs a base folder for its run folders', async () => {
    const f = setup()
    const g = setup({ over: { settings: () => ({ ...f.tree.settings, baseDir: '' }) } })
    await expect(g.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'o' })).rejects.toThrow(/^The base folder is not set/)
    expect((await g.svc.inspect('x.safetensors')).problems).toEqual(['The base folder is not set. Set it on the Server page first.'])
  })
})

describe('report source and mix builds on Windows', () => {
  it('sets the source only when the file exists and its sha256 matches', async () => {
    const f = withReports({ files: ['diffusion_models/sub/y.safetensors'] })
    const meta = await f.reports.add(JSON.stringify(reportObj()), { origin: 'imported', source: null, measureJobId: null })
    f.hash = 'b'.repeat(64)
    await expect(f.svc.setReportSource(meta.id, 'x.safetensors')).rejects.toThrow(/checksum differs/)
    f.hash = SHA
    await expect(f.svc.setReportSource(meta.id, 'missing.safetensors')).rejects.toThrow(/not found/)
    await expect(f.svc.setReportSource(meta.id, '../x.safetensors')).rejects.toThrow(/not a name inside/)
    const next = await f.svc.setReportSource(meta.id, 'sub//y.safetensors')
    expect(next.source).toBe('sub/y.safetensors')
    expect(f.hashCalls).toContain(win32.join(f.models, 'diffusion_models', 'sub', 'y.safetensors'))
    expect(f.wslScripts).toEqual([])
  })

  it('buildMix refuses a report without a source, then builds the recipe the main process made', async () => {
    const f = withReports()
    const meta = await reportWithMix(f, null)
    await expect(f.svc.buildMix({ reportId: meta.id, mixId: 'm-1', outputName: 'out' })).rejects.toThrow('Pick the model file this report was measured on first.')
    await expect(f.svc.buildMix({ reportId: meta.id, mixId: 'nope', outputName: 'out' })).rejects.toThrow(/not known/)
    await f.reports.setSource(meta.id, 'x.safetensors')

    const job = await f.svc.buildMix({ reportId: meta.id, mixId: 'm-1', outputName: 'out' })
    expect(job).toMatchObject({
      kind: 'mix',
      runDir: f.runDir,
      recipe: { source: 'x.safetensors', format: 'mix', outputName: 'out' },
      mix: { reportId: meta.id, mixId: 'm-1', mixName: 'Small', estimate: { bytes: 1234, stepMs: 7, sumRelMse: 0.02 } }
    })
    await until(() => engineRun(f, 'build') !== null, 'build start')
    const written = JSON.parse(readFileSync(win32.join(f.runDir, 'recipe.json'), 'utf8'))
    expect(written).toMatchObject({ layers: { l0: 'nvfp4' }, output_name: 'out.safetensors', report_sha256: 'c'.repeat(64) })
    finishBuild(f, engineRun(f, 'build')!, 'out', '{"bytes": 999, "layers": {"nvfp4": 1}}\n')
    await until(() => lastJob(f).status !== 'running', 'done')
    expect(lastJob(f).error).toBeNull()
    const side = JSON.parse(readFileSync(win32.join(f.models, 'diffusion_models', 'quantized', 'out.safetensors.recipe.json'), 'utf8'))
    expect(side).toMatchObject({ kind: 'mix-quantize', mix: { mixId: 'm-1', mixName: 'Small' }, sourceSha256: SHA })
    expect(side.mqoRecipe.layers).toEqual({ l0: 'nvfp4' })
    expect(lastJob(f).output?.modelName).toBe('quantized/out.safetensors')
    const b = engineRun(f, 'build')!
    expect(b.spec.target.slice(1)).toEqual([win32.join(HELPERS, 'mqo_run.py'), 'build', win32.join(f.runDir, 'recipe.json'), '--model', f.source, '--out', win32.join(f.runDir, 'out.safetensors')])
  })

  it('buildMix stops before building when the source file is not the measured one', async () => {
    const f = withReports()
    const meta = await reportWithMix(f, 'x.safetensors')
    f.hash = 'd'.repeat(64)
    await f.svc.buildMix({ reportId: meta.id, mixId: 'm-1', outputName: 'out' })
    await until(() => lastJob(f)?.status === 'error', 'error')
    expect(lastJob(f).error).toMatch(/not the one this report was measured on/)
    expect(engineRun(f, 'build')).toBeNull()
  })
})

describe('vast.ai rentals are refused on Windows', () => {
  const vastReq = (): QuantMeasureRequest =>
    ({ ...DEFAULT_MEASURE, source: 'x.safetensors', workflowPath: 'C:\\w\\flow.json', prompts: ['a fox'], seeds: [1], target: 'vast' }) as unknown as QuantMeasureRequest

  it('every rental, SSH-key and dry-run entry point answers with the same sentence, before touching WSL', async () => {
    const f = setup({ over: { keys: { status: keysStatus, get: () => 'secret-key', read: () => ({ value: 'secret-key', from: 'app', envVar: null }) } } })
    await expect(f.svc.startMeasure(vastReq())).rejects.toThrow(QUANT_VAST_UNAVAILABLE)
    await expect(f.svc.vastDryRun(vastReq())).rejects.toThrow(QUANT_VAST_UNAVAILABLE)
    await expect(f.svc.checkRental('q-1')).rejects.toThrow(QUANT_VAST_UNAVAILABLE)
    await expect(f.svc.checkEarlierRentals()).rejects.toThrow(QUANT_VAST_UNAVAILABLE)
    await expect(f.svc.createSshKey()).rejects.toThrow(QUANT_VAST_UNAVAILABLE)
    await expect(f.svc.addSshKeyToVast()).rejects.toThrow(QUANT_VAST_UNAVAILABLE)
    const check = await f.svc.checkMeasure(vastReq())
    expect(check.issues).toContainEqual({ level: 'block', code: 'vast-unavailable', message: QUANT_VAST_UNAVAILABLE })
    expect(QUANT_VAST_UNAVAILABLE).toBe('vast.ai rentals are not available on Windows yet.')
    // No error job was added for the earlier rentals, and no script reached WSL.
    expect(f.svc.jobs()).toEqual([])
    expect(f.wslScripts).toEqual([])
    expect(f.measureJobs).toEqual([])
  })

  it('the key status still answers; the SSH key (which lived in WSL) shows as not made', async () => {
    const f = setup({ over: { keys: { status: keysStatus, get: () => null, read: () => ({ value: null, from: null, envVar: null }) } } })
    const st = await f.svc.keysStatus()
    expect(st.set.VAST_API_KEY).toBe(true)
    expect(st.sshKey).toEqual({ exists: false, publicKey: null, fingerprint: null })
    expect(f.wslScripts).toEqual([])
  })

  it('a local measurement is not refused by the vast rule', async () => {
    const f = setup()
    const check = await f.svc.checkMeasure({ ...vastReq(), target: 'local' } as QuantMeasureRequest)
    expect(check.issues.map((i) => i.code)).not.toContain('vast-unavailable')
  })
})

describe('relName: only a ".." part is outside (fix round item 7)', () => {
  it('keeps names that only start with two dots', () => {
    const d = 'C:\\m\\diffusion_models'
    expect(relName(d, 'C:\\m\\diffusion_models\\..x.safetensors')).toBe('..x.safetensors')
    expect(relName(d, 'C:\\m\\diffusion_models\\sub\\..a.safetensors')).toBe('sub/..a.safetensors')
    expect(relName(d, 'C:\\m\\x.safetensors')).toBeNull()
    expect(relName(d, 'C:\\m')).toBeNull()
    expect(relName(d, 'C:\\other\\x.safetensors')).toBeNull()
    expect(relName(d, 'D:\\m\\diffusion_models\\x.safetensors')).toBeNull()
    expect(relName(d, d)).toBeNull()
  })
})

describe('children that are no job process are stopped and waited for (fix round item 8)', () => {
  /** A stop that ends the program only after a moment, so a dispose() that does not wait would return first. */
  const slowStop = (h: FakeHosted): void => {
    h.onStop = (x) =>
      new Promise((resolve) =>
        setTimeout(() => {
          x.exit(CTRL_C_EXIT)
          resolve({ exited: true, step: 'ctrl-c' })
        }, 30)
      )
  }

  it('dispose() stops the mqo inspect of a quantize that is starting, waits for it, and starts no build', async () => {
    const f = setup()
    f.holdInspect = true
    const starting = f.svc.start({ source: 'x.safetensors', format: 'nvfp4', outputName: 'o' }).then(
      () => null,
      (e: Error) => e
    )
    await until(() => engineRun(f, 'inspect') !== null, 'inspect')
    const h = engineRun(f, 'inspect')!
    slowStop(h)
    await f.svc.dispose()
    expect(h.stops).toHaveLength(1)
    expect(h.hasExited()).toBe(true)
    expect(await starting).toBeInstanceOf(Error)
    expect(f.host.runs.filter((r) => r !== h)).toHaveLength(0)
  })

  it('the probe runs through the process host (no GPU); dispose() stops it and waits for it', async () => {
    const f = setup()
    ;(f.svc as unknown as { d: QuantServiceDeps }).d.runPython = undefined
    const probing = f.svc.probe()
    await until(() => f.host.runs.some((r) => r.spec.target[1] === '-c'), 'probe')
    const h = f.host.runs.find((r) => r.spec.target[1] === '-c')!
    expect(h.spec.target[0]).toBe(pythonOf(f.tree.settings))
    expect(h.spec.env?.CUDA_VISIBLE_DEVICES).toBe('-1')
    slowStop(h)
    await f.svc.dispose()
    expect(h.stops).toHaveLength(1)
    expect(h.hasExited()).toBe(true)
    expect((await probing).ok).toBe(false)
  })

  it('the probe through the process host reads what the program printed', async () => {
    const f = setup()
    ;(f.svc as unknown as { d: QuantServiceDeps }).d.runPython = undefined
    const probing = f.svc.probe()
    await until(() => f.host.runs.some((r) => r.spec.target[1] === '-c'), 'probe')
    const h = f.host.runs.find((r) => r.spec.target[1] === '-c')!
    h.say(f.python.stdout)
    h.exit(0)
    const p = await probing
    expect(p.python).not.toBeNull()
    expect(h.stops).toHaveLength(0)
  })

  it('after dispose() no probe child is started', async () => {
    const f = setup()
    ;(f.svc as unknown as { d: QuantServiceDeps }).d.runPython = undefined
    await f.svc.dispose()
    await f.svc.probe()
    expect(f.host.runs).toHaveLength(0)
  })
})
