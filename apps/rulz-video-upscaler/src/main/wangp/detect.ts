// A WanGP the person has: where its Python is, which version it is and where its models are. Nothing in it is changed.
import { promises as fs } from 'node:fs'
import { dirname, isAbsolute, join, resolve } from 'node:path'
import type { Check } from '@shared/types'
import { UserError } from '../errors'
import { isFile, isFolder, isRecord } from '../files'
import { isOlder, type Pins } from './pins'
import { inspectPython, type Inspected } from './probe'
import { versionOf } from './install'
import type { Run } from './run'

/** The LoRA every upscale needs. Where it is, WanGP finds and keeps its LoRAs. */
export const DETAILS_LORA = join('ltx2', 'ltx-2.5-22b-ic-lora-refine-details-1.0.safetensors')

export interface OwnWangp {
  /** The folder with wgp.py. */
  root: string
  version: string
  tested: boolean
  python: string
  /** Folders the Python needs first on the PATH. */
  path: string[]
  /** The folders its settings look for models in. */
  models: string[]
  /** Its LoRA folder, when the LoRA the engine needs is in it already; else null. */
  loras: string | null
  checks: Check[]
}

export interface DetectDeps {
  run: Run
  pins: Pins
  /** For development: use this Python and look for no environment. */
  python?: string
  platform?: string
}

/** The folder with WanGP in what the person picked, or null. */
export async function findWangp(picked: string): Promise<string | null> {
  for (const root of [picked, join(picked, 'app')]) {
    const needed = ['wgp.py', 'setup_config.json', join('shared', 'api.py')].map((f) => isFile(join(root, f)))
    if ((await Promise.all(needed)).every(Boolean)) return root
  }
  return null
}

async function readJson(path: string): Promise<unknown> {
  try {
    return JSON.parse((await fs.readFile(path, 'utf8')).replace(/^\uFEFF/, '')) as unknown
  } catch {
    return null
  }
}

interface Environment {
  folder: string
  kind: 'venv' | 'conda'
}

const interpreter = (e: Environment, platform: string): string =>
  platform === 'win32' ? (e.kind === 'conda' ? join(e.folder, 'python.exe') : join(e.folder, 'Scripts', 'python.exe')) : join(e.folder, 'bin', 'python')

/** The environments WanGP registered, the active one first, and then the usual names. */
async function environments(root: string): Promise<{ registered: Environment[]; usual: Environment[]; systemPython: boolean }> {
  const file = await readJson(join(root, 'envs.json'))
  const entries = isRecord(file) && isRecord(file.envs) ? Object.entries(file.envs) : []
  const active = isRecord(file) ? file.active : null
  const registered: Environment[] = []
  let systemPython = false
  for (const [name, entry] of entries.toSorted(([a], [b]) => Number(b === active) - Number(a === active))) {
    if (!isRecord(entry) || typeof entry.path !== 'string') continue
    if (entry.type === 'none') systemPython ||= name === active
    // WanGP writes Windows paths such as .\env_uv.
    else registered.push({ folder: resolve(root, process.platform === 'win32' ? entry.path : entry.path.replaceAll('\\', '/')), kind: entry.type === 'conda' ? 'conda' : 'venv' })
  }
  const usual: Environment[] = []
  for (const name of ['env_uv', 'env_venv', 'venv', '.venv', 'env', 'environment']) {
    const folder = join(root, name)
    usual.push({ folder, kind: (await isFolder(join(folder, 'conda-meta'))) ? 'conda' : 'venv' })
  }
  return { registered, usual, systemPython }
}

async function findPython(root: string, d: DetectDeps): Promise<{ python: string; path: string[]; found: Inspected }> {
  const { registered, usual, systemPython } = await environments(root)
  const look = async (e: Environment): Promise<{ python: string; path: string[]; found: Inspected } | null> => {
    const python = interpreter(e, d.platform ?? process.platform)
    if (!(await isFile(python))) return null
    const found = (await inspectPython(d.run, python, root)).value
    if (!found?.packages.torch) return null
    return { python, path: e.kind === 'conda' ? [e.folder, join(e.folder, 'Library', 'bin'), join(e.folder, 'Scripts')] : [], found }
  }
  for (const e of registered) {
    const hit = await look(e)
    if (hit) return hit
  }
  if (systemPython) throw new UserError('This WanGP runs in a Python outside its folder, which the app cannot find by itself. Use the copy the app installs.')
  const hits = []
  for (const e of usual) {
    const hit = await look(e)
    if (hit) hits.push(hit)
  }
  if (hits.length === 1) return hits[0]
  if (hits.length > 1) throw new UserError('This WanGP has several Python environments and does not say which one it uses. Start WanGP once with its own program, or use the copy the app installs.')
  throw new UserError(`No working Python environment was found in ${root}. Install WanGP there completely, or use the copy the app installs.`)
}

/** The folders in WanGP's own settings, made absolute. Only those that exist. */
async function ownFolders(root: string): Promise<{ models: string[]; loras: string | null }> {
  const config = await readJson(join(root, 'wgp_config.json'))
  const given = isRecord(config) ? config : {}
  const full = (p: string): string => (isAbsolute(p) ? p : resolve(root, p))
  const listed = Array.isArray(given.checkpoints_paths) ? given.checkpoints_paths.filter((p): p is string => typeof p === 'string' && p.trim() !== '') : []
  const models: string[] = []
  for (const p of listed.length ? listed : ['ckpts', '.']) {
    const folder = full(p)
    if (!models.includes(folder) && (await isFolder(folder))) models.push(folder)
  }
  const loras = full(typeof given.loras_root === 'string' && given.loras_root.trim() ? given.loras_root : 'loras')
  return { models, loras: (await isFile(join(loras, DETAILS_LORA))) ? loras : null }
}

function versionCheck(version: string, pins: Pins): Check {
  if (pins.wangp.tested.includes(version)) return { id: 'version', status: 'ok', text: `WanGP ${version}, which was tested with this app.` }
  return { id: 'version', status: 'warn', text: `WanGP ${version} was not tested with this app, which was made for ${pins.wangp.version}. It may work. If a render fails, use the copy the app installs.` }
}

function pythonChecks(found: Inspected, pins: Pins): Check[] {
  const torch = found.packages.torch ?? ''
  const wantedTorch = pins.torch.packages[0].split('==')[1]
  const wantedPython = pins.python.split('.').slice(0, 2).join('.')
  const same = torch.split('+')[0] === wantedTorch && found.cuda === pins.torch.cuda && found.python.startsWith(`${wantedPython}.`)
  const has = `Python ${found.python}, PyTorch ${torch.split('+')[0]}${found.cuda ? ` for CUDA ${found.cuda}` : ' without CUDA'}`
  if (!found.cuda) return [{ id: 'python', status: 'fail', text: `${has}. The engine needs a PyTorch for CUDA. Install WanGP again for your card, or use the copy the app installs.` }]
  if (same) return [{ id: 'python', status: 'ok', text: `${has}.` }]
  return [{ id: 'python', status: 'warn', text: `${has}. The app was made for Python ${wantedPython}, PyTorch ${wantedTorch} and CUDA ${pins.torch.cuda}, so a render may fail.` }]
}

/** Throws a sentence when this WanGP cannot be used. */
export async function detectOwn(picked: string, d: DetectDeps): Promise<OwnWangp> {
  const root = await findWangp(picked)
  if (!root) throw new UserError(`There is no WanGP in ${picked}. Choose the folder that holds wgp.py.`)
  for (const folder of [root, dirname(root)]) {
    if (await isFile(join(folder, '.manager', 'active_operation.json'))) throw new UserError('WanGP Manager is changing this WanGP right now, or was stopped while it did. Let it finish, then check again.')
  }
  const version = versionOf(root)
  if (!version) throw new UserError(`The version of the WanGP in ${root} could not be read. Install WanGP there again, or use the copy the app installs.`)
  if (isOlder(version, d.pins.wangp.minimum)) throw new UserError(`WanGP ${version} is too old for this app, which needs ${d.pins.wangp.minimum} or newer. Update WanGP, or use the copy the app installs.`)
  const folders = await ownFolders(root)
  const place = { root, version, tested: d.pins.wangp.tested.includes(version), ...folders }
  if (d.python) return { ...place, python: d.python, path: [], checks: [versionCheck(version, d.pins)] }
  const { python, path, found } = await findPython(root, d)
  return { ...place, python, path, checks: [versionCheck(version, d.pins), ...pythonChecks(found, d.pins)] }
}
