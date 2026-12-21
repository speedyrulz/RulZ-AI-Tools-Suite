// Audit 2026-12-13: B9/B17 (move into the models folder), B5 (rental check completeness), B8 (LoRA merge on quit),
// B12 (stale object_info at merge start).
import { execFileSync, spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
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
import { MoveUnfinishedError, buildMoveScript, moveNoOverwrite, resolveModelsDir } from '../src/main/merge/wslFiles'
import { buildRentalCheckScript, parseRentalCheck, rentalCheckComplete, rentalVerdict } from '../src/main/quant/vast'
import type { WslResult, WslRunner } from '../src/main/server/wsl'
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

const GIT_BASH = 'C:/Program Files/Git/bin/bash.exe'
const BASH = process.platform === 'win32' ? (existsSync(GIT_BASH) ? GIT_BASH : null) : 'bash'
const hasPython = spawnSync('python', ['--version']).status === 0

function fakeWsl(reply: (script: string) => Partial<WslResult> | Promise<Partial<WslResult>>): WslRunner & { scripts: string[] } {
  const scripts: string[] = []
  return {
    scripts,
    run: async (_d, script) => {
      scripts.push(script)
      return { code: 0, stdout: '', stderr: '', ...(await reply(script)) }
    },
    spawn: () => {
      throw new Error('not used')
    }
  }
}

describe('B9: move script', () => {
  const sc = buildMoveScript('/o/a.safetensors', '/m/loras/merged')
  it('checks the device and keeps an atomic mv -n on the same filesystem', () => {
    expect(sc).toContain('stat -c %d -- "$SRCDIR"')
    expect(sc).toContain('stat -c %d -- "$DIRABS"')
    expect(sc).toContain('mv -n -- "$SRC" "$TARGET"')
    expect(sc).not.toContain('\r')
  })
  it('copies across filesystems to a hidden part file with a trap, and deletes the source only after the checks', () => {
    expect(sc).toContain('PART="$DIRABS/.rulz-part-$SRCKEY"')
    expect(sc).toContain('SRCKEY="$(printf \'%s\' "$SRCDIR/$BASE" | sha256sum | cut -c 1-32)"')
    expect(sc).toMatch(/trap 'rm -f -- "\$PART"' EXIT/)
    expect(sc).toContain('cp -- "$SRC" "$PART"')
    expect(sc).toContain('mv -n -- "$PART" "$TARGET"')
    const rmSrc = sc.indexOf('rm -f -- "$SRC"')
    expect(rmSrc).toBeGreaterThan(0)
    expect(sc.indexOf('rm -f -- "$SRC"', rmSrc + 1)).toBe(-1)
    const sizeCheck = sc.indexOf('"$SRCSIZE" != "$PARTSIZE"')
    const finalCheck = sc.indexOf('[ "$(stat -c %s -- "$TARGET" 2>/dev/null)" != "$SRCSIZE" ]')
    expect(sizeCheck).toBeGreaterThan(0)
    expect(finalCheck).toBeGreaterThan(sizeCheck)
    expect(rmSrc).toBeGreaterThan(finalCheck)
    // The part name never ends in .safetensors (ComfyUI would list it) and the free-name loop is unchanged.
    expect(sc).not.toMatch(/PART="[^"]*\.safetensors"/)
    expect(sc).toContain('while [ -e "$TARGET" ] || [ -L "$TARGET" ] || [ -e "$TARGET.recipe.json" ]; do')
  })
})

describe('B9: move script in a real bash', () => {
  const run = (script: string): string => {
    const d = mkdtempSync(join(tmpdir(), 'mvs-'))
    const f = join(d, 'move.sh')
    writeFileSync(f, script)
    return execFileSync(BASH as string, [f]).toString()
  }
  const slash = (p: string): string => p.replace(/\\/g, '/')
  it.skipIf(!BASH)('cross-filesystem branch: replaces a leftover part file, never overwrites, removes the source', () => {
    const d = mkdtempSync(join(tmpdir(), 'mvx-'))
    writeFileSync(join(d, 'a.safetensors'), 'new-data')
    writeFileSync(join(d, 'a.safetensors.recipe.json'), '{}')
    mkdirSync(join(d, 'merged'))
    writeFileSync(join(d, 'merged', 'a.safetensors'), 'old')
    writeFileSync(join(d, 'merged', '.a.safetensors.rulz-part'), 'stale partial')
    // Force the copy branch (both folders are on one filesystem here).
    const script = buildMoveScript(slash(join(d, 'a.safetensors')), slash(join(d, 'merged'))).replace('SRCDEV="$(stat -c %d -- "$SRCDIR" 2>/dev/null)"', 'SRCDEV=other')
    const out = run(script)
    expect(out).toMatch(/RULZ_MOVED=.*a-2\.safetensors/)
    expect(readFileSync(join(d, 'merged', 'a.safetensors'), 'utf8')).toBe('old')
    expect(readFileSync(join(d, 'merged', 'a-2.safetensors'), 'utf8')).toBe('new-data')
    expect(existsSync(join(d, 'a.safetensors'))).toBe(false)
    expect(existsSync(join(d, 'merged', 'a-2.safetensors.recipe.json'))).toBe(true)
    expect(readdirSync(join(d, 'merged')).filter((n) => n.includes('rulz-part'))).toEqual([])
  }, 60_000)
  it.skipIf(!BASH)('part names differ per source folder; each move removes only its own leftover', () => {
    const d = mkdtempSync(join(tmpdir(), 'mvk-'))
    for (const sub of ['one', 'two', 'merged']) mkdirSync(join(d, sub))
    writeFileSync(join(d, 'one', 'a.safetensors'), 'data-one')
    writeFileSync(join(d, 'two', 'a.safetensors'), 'data-two')
    const force = (s: string): string => s.replace('SRCDEV="$(stat -c %d -- "$SRCDIR" 2>/dev/null)"', 'SRCDEV=other')
    const script = (sub: string): string => force(buildMoveScript(slash(join(d, sub, 'a.safetensors')), slash(join(d, 'merged'))))
    // Stop each script before the copy to learn its part name.
    const partName = (sub: string): string => {
      const probe = script(sub).replace('  rm -f -- "$PART"', '  echo "PARTNAME=$PART"; exit 9\n  rm -f -- "$PART"')
      const p = /PARTNAME=(.*)/.exec(spawnSync(BASH as string, ['-c', probe]).stdout.toString())![1].trim()
      return p.slice(p.lastIndexOf('/') + 1)
    }
    const one = partName('one')
    const two = partName('two')
    expect(one).toMatch(/^\.rulz-part-[0-9a-f]{32}$/)
    expect(two).toMatch(/^\.rulz-part-[0-9a-f]{32}$/)
    expect(one).not.toBe(two)
    expect(partName('one')).toBe(one) // a retry of the same source finds its own leftover
    // The other source's move is in progress; this source left a part behind earlier.
    writeFileSync(join(d, 'merged', two), 'other move in progress')
    writeFileSync(join(d, 'merged', one), 'stale partial')
    const out = run(script('one'))
    expect(out).toMatch(/RULZ_MOVED=.*merged\/a\.safetensors/)
    expect(readFileSync(join(d, 'merged', 'a.safetensors'), 'utf8')).toBe('data-one')
    expect(existsSync(join(d, 'merged', one))).toBe(false)
    expect(readFileSync(join(d, 'merged', two), 'utf8')).toBe('other move in progress')
  }, 60_000)
  it.skipIf(!BASH)('a model name near the 255-byte limit still moves across filesystems', () => {
    const d = mkdtempSync(join(tmpdir(), 'mvl-'))
    const name = `${'n'.repeat(240)}.safetensors` // 252 bytes: fits, but name + a suffix would not
    writeFileSync(join(d, name), 'long')
    mkdirSync(join(d, 'merged'))
    const out = run(buildMoveScript(slash(join(d, name)), slash(join(d, 'merged'))).replace('SRCDEV="$(stat -c %d -- "$SRCDIR" 2>/dev/null)"', 'SRCDEV=other'))
    expect(out).toContain('RULZ_MOVED=')
    expect(readFileSync(join(d, 'merged', name), 'utf8')).toBe('long')
    expect(existsSync(join(d, name))).toBe(false)
  }, 60_000)
  it.skipIf(!BASH)('a target name taken during the copy fails the move and keeps the source', () => {
    const d = mkdtempSync(join(tmpdir(), 'mvt-'))
    writeFileSync(join(d, 'a.safetensors'), 'mine')
    mkdirSync(join(d, 'merged'))
    const script = buildMoveScript(slash(join(d, 'a.safetensors')), slash(join(d, 'merged')))
      .replace('SRCDEV="$(stat -c %d -- "$SRCDIR" 2>/dev/null)"', 'SRCDEV=other')
      .replace('  mv -n -- "$PART" "$TARGET"', '  echo theirs > "$TARGET"\n  mv -n -- "$PART" "$TARGET"')
    const f = join(mkdtempSync(join(tmpdir(), 'mvt-s-')), 'move.sh')
    writeFileSync(f, script)
    const r = spawnSync(BASH as string, [f])
    expect(r.status).toBe(4)
    expect(r.stdout.toString()).toContain('RULZ_ERR=The move could not be verified.')
    expect(readFileSync(join(d, 'a.safetensors'), 'utf8')).toBe('mine')
    expect(readFileSync(join(d, 'merged', 'a.safetensors'), 'utf8')).toBe('theirs\n')
    expect(readdirSync(join(d, 'merged')).filter((n) => n.includes('rulz-part'))).toEqual([])
  }, 60_000)
  it.skipIf(!BASH)('same-filesystem branch still renames', () => {
    const d = mkdtempSync(join(tmpdir(), 'mvs-'))
    writeFileSync(join(d, 'b.safetensors'), 'x')
    const out = run(buildMoveScript(slash(join(d, 'b.safetensors')), slash(join(d, 'merged'))))
    expect(out).toMatch(/RULZ_MOVED=.*merged\/b\.safetensors/)
    expect(readFileSync(join(d, 'merged', 'b.safetensors'), 'utf8')).toBe('x')
    expect(existsSync(join(d, 'b.safetensors'))).toBe(false)
  }, 60_000)
})

describe('B9/B17: moveNoOverwrite and resolveModelsDir', () => {
  it('throws MoveUnfinishedError naming the source when the move timed out, with a one-hour limit', async () => {
    const seen: number[] = []
    const w: WslRunner = {
      run: async (_d, _s, opts) => {
        seen.push(opts?.timeoutMs ?? 0)
        return { code: null, stdout: '', stderr: 'Timed out after 3600 s' }
      },
      spawn: () => {
        throw new Error('not used')
      }
    }
    const err = await moveNoOverwrite(w, 'U', '/stage/x.safetensors', '/m/loras/merged/').catch((e: unknown) => e)
    expect(err).toBeInstanceOf(MoveUnfinishedError)
    expect((err as Error).message).toContain('/stage/x.safetensors')
    expect((err as Error).message).toContain('/m/loras/merged')
    expect(seen).toEqual([3_600_000])
    // Other failures stay plain errors.
    const plain = await moveNoOverwrite(fakeWsl(() => ({ code: 4, stdout: 'RULZ_ERR=The move could not be verified.\n' })), 'U', '/a', '/b').catch((e: unknown) => e)
    expect(plain).not.toBeInstanceOf(MoveUnfinishedError)
  })
  it('says WSL did not answer instead of "not found" on a timeout', async () => {
    await expect(resolveModelsDir(fakeWsl(() => ({ code: null })), 'U', DEFAULT_SETTINGS.ownServer)).rejects.toThrow(/did not answer in time/)
    await expect(resolveModelsDir(fakeWsl(() => ({ code: 1 })), 'U', DEFAULT_SETTINGS.ownServer)).rejects.toThrow(/not found/)
  })
})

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
  const S = DEFAULT_SETTINGS.ownServer
  it('rentalCheckComplete needs the END line on its own', () => {
    expect(rentalCheckComplete('RULZ_RENTAL|{}\nRULZ_RENTAL_END\n')).toBe(true)
    expect(rentalCheckComplete('RULZ_RENTAL|{}\r\nRULZ_RENTAL_END\r\n')).toBe(true)
    expect(rentalCheckComplete('RULZ_RENTAL|{}\n')).toBe(false)
    expect(rentalCheckComplete('xRULZ_RENTAL_END\n')).toBe(false)
    expect(rentalCheckComplete('RULZ_RENTAL_ENDED\n')).toBe(false)
  })
  it('the script prints END from Python (also after an import failure) and no longer ends in a bare true', () => {
    const sc = buildRentalCheckScript(S, '/i', { dirs: ['/d'], labels: ['mqo-x'], always: true })
    expect(sc.match(/print\("RULZ_RENTAL_END", flush=True\)/g)).toHaveLength(2)
    expect(sc.indexOf('print("RULZ_RENTAL_END"')).toBeLessThan(sc.indexOf('sys.exit(0)'))
    expect(sc.trimEnd().endsWith('RULZ_PY')).toBe(true)
    expect(sc).toContain('"check failed (" + type(exc).__name__ + ")"')
  })
  it('an error row never lets the verdict say destroyed', () => {
    const row = (o: object): string => `RULZ_RENTAL|${JSON.stringify(o)}`
    const gone = { dir: '/d', run: 'a', state: 'destroyed', listed: [], alive: [] }
    const goneLabel = { label: 'mqo-x', listed: [4], alive: [] }
    const errDir = { dir: '/d', run: 'b', state: 'active', listed: null, alive: null, error: 'check failed (ConnectionError)' }
    const errLabel = { label: 'mqo-y', listed: null, alive: null, error: 'check failed (ConnectionError)' }
    expect(rentalVerdict(parseRentalCheck([row(gone), row(errDir)].join('\n')), true).destroyed).toBe(false)
    expect(rentalVerdict(parseRentalCheck([row(goneLabel), row(errLabel)].join('\n')), true).destroyed).toBe(false)
    expect(rentalVerdict(parseRentalCheck([row(gone), row(errLabel)].join('\n')), true).destroyed).toBe(false)
    expect(rentalVerdict(parseRentalCheck([row(goneLabel), row(errDir)].join('\n')), true).destroyed).toBe(false)
    // Without the error row the same evidence still says destroyed.
    expect(rentalVerdict(parseRentalCheck(row(gone)), true).destroyed).toBe(true)
    expect(rentalVerdict(parseRentalCheck(row(goneLabel)), true).destroyed).toBe(true)
  })

  it.skipIf(!hasPython)('a raising lookup gives an error row and the check still ends with END', () => {
    const sc = buildRentalCheckScript(S, '/i', { dirs: [], labels: [], always: true })
    const start = sc.indexOf("<<'RULZ_PY'\n")
    const end = sc.lastIndexOf('\nRULZ_PY')
    const body = sc.slice(start + "<<'RULZ_PY'\n".length, end + 1)
    const root = mkdtempSync(join(tmpdir(), 'rent-'))
    const lib = join(root, 'lib')
    mkdirSync(join(lib, 'mqo', 'remote'), { recursive: true })
    writeFileSync(join(lib, 'requests.py'), 'def request(*a, **k):\n    raise RuntimeError("no network")\n')
    writeFileSync(join(lib, 'mqo', '__init__.py'), '')
    writeFileSync(join(lib, 'mqo', 'remote', '__init__.py'), '')
    writeFileSync(
      join(lib, 'mqo', 'remote', 'vast.py'),
      'def _label(job, run):\n    return job["label"]\ndef _find_by_label(label, key):\n    if "boom" in label:\n        raise ConnectionError("down")\n    return [7]\n'
    )
    writeFileSync(join(lib, 'mqo', 'remote', 'reaper.py'), 'def _gone(i, key, req):\n    return True\n')
    const run = join(root, 'run')
    mkdirSync(run)
    writeFileSync(join(run, '.mqo-r1.state'), 'active')
    writeFileSync(join(run, 'job.json'), JSON.stringify({ label: 'mqo-boom-r1' }))
    const py = join(root, 'check.py')
    writeFileSync(py, body)
    const r = spawnSync('python', [py, 'label=mqo-boom', 'label=mqo-ok', `dir=${run}`], {
      env: { ...process.env, PYTHONPATH: lib, VAST_API_KEY: 'k', PYTHONUTF8: '1' }
    })
    const stdout = r.stdout.toString()
    expect(r.status).toBe(0)
    expect(rentalCheckComplete(stdout)).toBe(true)
    const rows = parseRentalCheck(stdout)
    expect(rows).toHaveLength(3)
    expect(rows[0]).toMatchObject({ label: 'mqo-boom', listed: null, alive: null, error: 'check failed (ConnectionError)' })
    expect(rows[1]).toMatchObject({ label: 'mqo-ok', listed: [7], alive: [], error: null })
    expect(rows[2]).toMatchObject({ dir: run, run: 'r1', state: 'active', label: 'mqo-boom-r1', listed: null, alive: null, error: 'check failed (ConnectionError)' })
    expect(rentalVerdict(rows, true).destroyed).toBe(false)
    // No confirmation was written for the failed run.
    expect(existsSync(join(run, '.rulz-rental-confirmed-r1'))).toBe(false)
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

// ------------------------------------------------------------------ B9 review: a stopped move stops its copy

describe('B9 the copy stops with the script', () => {
  it('runs cp in the background and waits, so the stop trap kills it at once', () => {
    const s = buildMoveScript('/tmp/a b/m.safetensors', '/mnt/d/models/checkpoints')
    // A foreground cp kept copying for minutes after wsl.exe was killed (bash defers traps until it ends).
    expect(s).toMatch(/cp -- "\$SRC" "\$PART" &\n\s*CPPID=\$!\n\s*wait "\$CPPID"/)
    expect(s).toMatch(/trap '[^']*kill "\$CPPID"[^']*rm -f -- "\$PART"; exit 5' HUP INT TERM/)
  })
})
