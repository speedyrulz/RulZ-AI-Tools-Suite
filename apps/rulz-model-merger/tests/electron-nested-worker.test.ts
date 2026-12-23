// A worker thread that starts more workers from its own file, and shares memory with them: works in the packaged app too?
// There the files are in app.asar and the first worker is started by Electron's main process. This packs a tiny app with
// the real workers and runs it in the installed Electron (Windows only). A run in plain node checks the test itself.
import { execFile } from 'node:child_process'
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { createPackage, extractAll } from '@electron/asar'
import { afterAll, beforeAll, describe, expect, it } from 'vitest'
import { readSafetensorsHeader } from '../src/main/models/safetensors'
import { bundleWorker, writeSmallLora } from './nested-worker-env'

const require = createRequire(import.meta.url)
const FIXTURE = join(__dirname, 'fixtures', 'electron-nested')
const LAYERS = 8

const isSet = (v: string | undefined): boolean => !!v && v !== '0' && v !== 'false'

/** Whether Electron's program is there. Looked up by hand, as require('electron') downloads it when it is not. */
function electronIsHere(): boolean {
  const dir = dirname(require.resolve('electron/package.json'))
  const name = join(dir, 'path.txt')
  return existsSync(name) && existsSync(join(dir, 'dist', readFileSync(name, 'utf8')))
}
// In CI and with RULZ_REQUIRE_ELECTRON a missing Electron is a failure, not a reason to skip.
const runElectron = process.platform === 'win32' && (isSet(process.env.CI) || isSet(process.env.RULZ_REQUIRE_ELECTRON) || electronIsHere())

interface Answer {
  type: string
  message?: string
  helperLayers?: number
  verify?: { ok: boolean }
  table?: unknown
  value?: number
}
interface Result {
  dir: string
  electron: string | null
  type: string | null
  error: string | null
  answers: Record<string, Answer>
}

let dir = ''
let archive = ''
const at = (...p: string[]): string => join(dir, ...p)

beforeAll(async () => {
  dir = realpathSync.native(mkdtempSync(join(tmpdir(), 'rulz-nested-')))
  const app = at('app')
  mkdirSync(app)
  writeFileSync(join(app, 'package.json'), JSON.stringify({ name: 'rulz-nested-test', version: '1.0.0', main: 'main.cjs' }))
  for (const f of ['main.cjs', 'nested.cjs', 'combine-noted.cjs']) copyFileSync(join(FIXTURE, f), join(app, f))
  bundleWorker('src/main/loras/worker.ts', join(app, 'lora-worker.cjs'))
  bundleWorker('src/main/combine/worker.ts', join(app, 'combine-worker.cjs'))
  archive = at('app.asar')
  await createPackage(app, archive)
  await writeSmallLora(at('a.safetensors'), { layers: LAYERS, rank: 6, out: 64, in: 48, seed: 3 })
  await writeSmallLora(at('b.safetensors'), { layers: LAYERS, rank: 5, out: 64, in: 48, seed: 77 })
}, 60_000)

afterAll(() => {
  try {
    // Windows keeps files locked for a moment after a program has ended.
    rmSync(dir, { recursive: true, force: true, maxRetries: 20, retryDelay: 250 })
  } catch (e) {
    console.warn(`The temporary folder ${dir} could not be removed: ${String(e)}`)
  }
}, 120_000)

function loraJob(name: string, out: string, helpers?: number): { name: string; worker: string; data: object } {
  const inputs = ['a.safetensors', 'b.safetensors'].map((n, i) => ({ name: n, path: at(n), weight: i ? 0.6 : 1 }))
  const recipe = { inputs: inputs.map(({ name: n, weight }) => ({ name: n, weight })), mode: 'shrink', rank: 4, dtype: 'source', outputName: 'm' }
  return { name, worker: 'lora-worker.cjs', data: { inputs, recipe, outPath: out, appVersion: '0', inputHeaderSha256: [null, null], helpers } }
}

function tableJob(name: string, helpers: number): { name: string; worker: string; data: object } {
  const inputs = ['a.safetensors', 'b.safetensors'].map((n) => ({ name: n, path: at(n), weight: 1 }))
  return { name, worker: 'lora-worker.cjs', data: { kind: 'rankTable', inputs, rank: 4, helpers } }
}

/** A model the script really combined (see combine-golden.py), for the app's own check. */
async function combineJob(notes: string): Promise<{ name: string; worker: string; data: object }> {
  const all = JSON.parse(readFileSync(join(__dirname, 'fixtures', 'combine', 'script-output.json'), 'utf8'))
  const data = (all.files ?? [all])[0]
  const run = data.runs[0]
  const write = (name: string, base64: string): string => {
    writeFileSync(at(name), Buffer.from(base64, 'base64'))
    return at(name)
  }
  const paths: string[] = [data.a, ...data.tunes].map((text: string, i: number) => write(`combine-${i}.safetensors`, text))
  return {
    name: 'combine',
    worker: 'combine-noted.cjs',
    data: {
      ...run,
      a: paths[0],
      tunes: paths.slice(1).map((path, i) => ({ path, weight: data.weights[i] })),
      saved: write('combine-saved.safetensors', run.saved),
      headerSha256: await Promise.all(paths.map(async (p) => (await readSafetensorsHeader(p)).headerSha256)),
      tensors: data.tensors,
      kinds: run.result.kinds,
      bytes: run.result.bytes,
      nonFinite: run.result.nonFinite,
      notes
    }
  }
}

/** The tensor data of a saved file (its header holds the time of the merge). */
function tensorBytes(path: string): Buffer {
  const all = readFileSync(path)
  return all.subarray(8 + Number(all.readBigUInt64LE(0)))
}

/** Runs the tiny app and checks every answer. */
async function check(name: string, program: string, app: string): Promise<Result> {
  const file = (n: string): string => at(`${name}-${n}`)
  const [alone, threads, notes, resultPath, jobsPath] = ['alone.safetensors', 'threads.safetensors', 'notes.txt', 'result.json', 'jobs.json'].map(file)
  const jobs = [
    { name: 'nested', worker: 'nested.cjs', data: {} },
    loraJob('alone', alone, 0),
    loraJob('threads', threads, 3),
    tableJob('table alone', 0),
    tableJob('table threads', 3),
    await combineJob(notes)
  ]
  writeFileSync(jobsPath, JSON.stringify({ jobs, resultPath, userData: file('user-data') }))
  const env: NodeJS.ProcessEnv = { ...process.env, RULZ_NESTED_JOBS: jobsPath }
  // Either would make it something else than the app a user starts.
  delete env.ELECTRON_RUN_AS_NODE
  delete env.NODE_OPTIONS
  const output = await new Promise<string>((resolve) =>
    execFile(program, [app], { env, timeout: 120_000, windowsHide: true }, (e, stdout, stderr) => resolve(`${e ?? 'ended well'}\n${stdout}\n${stderr}`))
  )
  if (!existsSync(resultPath)) throw new Error(`The app wrote no result: ${output}`)
  const result = JSON.parse(readFileSync(resultPath, 'utf8')) as Result
  expect(result.error, output).toBeNull()
  const { answers } = result
  expect(answers.nested).toEqual({ type: 'done', value: 42 })
  // The helpers worked out every layer: not one was left to the fallback on the worker's own thread.
  expect(answers.alone).toMatchObject({ type: 'done', helperLayers: 0, verify: { ok: true } })
  expect(answers.threads).toMatchObject({ type: 'done', helperLayers: LAYERS, verify: { ok: true } })
  expect(tensorBytes(threads).equals(tensorBytes(alone))).toBe(true)
  expect(answers['table alone']).toMatchObject({ type: 'tableDone', helperLayers: 0 })
  expect(answers['table threads']).toEqual({ ...answers['table alone'], helperLayers: LAYERS })
  expect(answers.combine).toMatchObject({ type: 'done', message: expect.stringContaining('bit for bit') })
  expect(existsSync(notes), 'no helper of the combine worker ran').toBe(true)
  const noted = readFileSync(notes, 'utf8').trim().split('\n').map((l) => JSON.parse(l) as { reads: number | null })
  const picked = Number(/computed (\d+) of/.exec(answers.combine.message ?? '')?.[1])
  expect(noted.map((n) => n.reads)).toEqual(Array(picked).fill(1))
  return result
}

describe('workers that start workers from their own file', () => {
  it('in plain node, from the unpacked archive (checks this test)', async () => {
    extractAll(archive, at('unpacked'))
    const r = await check('node', process.execPath, join(at('unpacked'), 'main.cjs'))
    expect(r.electron).toBeNull()
  }, 150_000)

  it.skipIf(!runElectron)(
    'in the main process of Electron, from app.asar',
    async () => {
      // Downloads Electron when it is missing, and throws when that fails.
      const program = require('electron') as unknown as string
      expect(existsSync(program), `${program} is missing`).toBe(true)
      const r = await check('electron', program, archive)
      expect(r.electron).toBe((require('electron/package.json') as { version: string }).version)
      expect(r.type).toBe('browser')
      expect(r.dir.toLowerCase()).toBe(archive.toLowerCase())
    },
    600_000
  )
})
