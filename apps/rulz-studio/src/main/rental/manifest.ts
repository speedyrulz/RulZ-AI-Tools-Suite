// The list of files a rental needs and the exact versions of what gets installed on it (rentals/manifest.json, shipped
// with the app). The rental downloads these files from Hugging Face by revision, so a model file is the same file on
// every rental. This module only reads and checks the list; it never touches the network.
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import type { Recipe } from '@shared/types'

/** The folders under models/ that a rental holds (the ones the recipes use). */
export const MANIFEST_FOLDERS = ['checkpoints', 'diffusion_models', 'text_encoders', 'vae', 'loras', 'upscale_models'] as const

export interface ManifestFile {
  /** The ComfyUI models folder: 'diffusion_models', 'vae', ... */
  folder: string
  /** The name a recipe uses for the file inside that folder, with a subfolder when it has one ('krea2/x.safetensors'). */
  name: string
  /** Hugging Face repo and the file's path inside it. */
  repo: string
  path: string
  /** A full commit id: the same bytes every time. */
  revision: string
  size: number
  sha256: string
  /** true when Hugging Face asks for a licence click: the download needs a link signed on this PC. */
  gated: boolean
}

export interface RepoPin {
  /** 'owner/name' on GitHub. */
  repo: string
  commit: string
}

export interface PackPin extends RepoPin {
  /** The folder name under custom_nodes. */
  name: string
  /** Whether to install the pack's requirements.txt (the one E1 installed and checked: RulZnodes only). */
  requirements: boolean
}

export interface TorchPin {
  torch: string
  torchvision: string
  torchaudio: string
  indexUrl: string
}

export interface ManifestPins {
  comfyui: RepoPin
  packs: PackPin[]
  torch: TorchPin
  /** The vast.ai image the rental is made from. */
  image: string
}

export interface Manifest {
  schema: 1
  pins: ManifestPins
  files: ManifestFile[]
}

/** A file a job needs: the folder and the name the recipe gives. */
export interface FileRef {
  folder: string
  file: string
}

export class ManifestError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ManifestError'
  }
}

const HEX40 = /^[0-9a-f]{40}$/
const HEX64 = /^[0-9a-f]{64}$/
/** One path segment: starts with a letter or digit, so '..' and '.' and hidden names can never match. */
const SEGMENT = '[A-Za-z0-9][A-Za-z0-9._+-]*'
const REL_PATH = new RegExp(`^${SEGMENT}(/${SEGMENT})*$`)
const REPO = /^[A-Za-z0-9][A-Za-z0-9._-]*\/[A-Za-z0-9][A-Za-z0-9._-]*$/
const PACK_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]*$/
const VERSION = /^[0-9]+(\.[0-9]+){1,3}([A-Za-z0-9.+-]*)?$/
const IMAGE = /^[a-z0-9][a-z0-9._/-]*:[A-Za-z0-9][A-Za-z0-9._-]*$/
const TORCH_INDEX = /^https:\/\/download\.pytorch\.org\/whl\/[A-Za-z0-9._-]+$/

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)

function str(o: Record<string, unknown>, key: string, where: string): string {
  const v = o[key]
  if (typeof v !== 'string' || v === '') throw new ManifestError(`${where}: ${key} must be text`)
  return v
}

function repoPin(o: unknown, where: string): RepoPin {
  if (!isRecord(o)) throw new ManifestError(`${where} must be an object`)
  const repo = str(o, 'repo', where)
  const commit = str(o, 'commit', where)
  if (!REPO.test(repo)) throw new ManifestError(`${where}: repo must look like owner/name`)
  if (!HEX40.test(commit)) throw new ManifestError(`${where}: commit must be 40 hex characters`)
  return { repo, commit }
}

/** Checks the pins (ComfyUI, packs, PyTorch, image) strictly and returns them typed. */
export function checkPins(raw: unknown): ManifestPins {
  if (!isRecord(raw)) throw new ManifestError('pins must be an object')
  const comfyui = repoPin(raw.comfyui, 'pins.comfyui')
  if (!Array.isArray(raw.packs)) throw new ManifestError('pins.packs must be a list')
  const names = new Set<string>()
  const packs = raw.packs.map((p, i): PackPin => {
    const where = `pins.packs[${i}]`
    const pin = repoPin(p, where)
    const o = p as Record<string, unknown>
    const name = str(o, 'name', where)
    if (!PACK_NAME.test(name)) throw new ManifestError(`${where}: name has characters that are not allowed`)
    if (names.has(name)) throw new ManifestError(`${where}: the pack ${name} is listed twice`)
    names.add(name)
    if (typeof o.requirements !== 'boolean') throw new ManifestError(`${where}: requirements must be true or false`)
    return { ...pin, name, requirements: o.requirements }
  })
  const t = raw.torch
  if (!isRecord(t)) throw new ManifestError('pins.torch must be an object')
  const torch: TorchPin = {
    torch: str(t, 'torch', 'pins.torch'),
    torchvision: str(t, 'torchvision', 'pins.torch'),
    torchaudio: str(t, 'torchaudio', 'pins.torch'),
    indexUrl: str(t, 'indexUrl', 'pins.torch')
  }
  for (const k of ['torch', 'torchvision', 'torchaudio'] as const) {
    if (!VERSION.test(torch[k])) throw new ManifestError(`pins.torch: ${k} is not a version number`)
  }
  if (!TORCH_INDEX.test(torch.indexUrl)) throw new ManifestError('pins.torch: indexUrl must be an https address on download.pytorch.org')
  const image = str(raw, 'image', 'pins')
  if (!IMAGE.test(image)) throw new ManifestError('pins: image is not a valid image name')
  return { comfyui, packs, torch, image }
}

/** The address a rental downloads a file from. Throws when it is not an https address on huggingface.co. */
export function fileUrl(f: Pick<ManifestFile, 'repo' | 'revision' | 'path'>): string {
  const path = f.path.split('/').map(encodeURIComponent).join('/')
  const text = `https://huggingface.co/${f.repo}/resolve/${f.revision}/${path}`
  let u: URL
  try {
    u = new URL(text)
  } catch {
    throw new ManifestError(`${f.repo}/${f.path}: the download address is not valid`)
  }
  if (u.protocol !== 'https:' || u.hostname !== 'huggingface.co' || u.username || u.password || u.port) {
    throw new ManifestError(`${f.repo}/${f.path}: the download address must be https on huggingface.co`)
  }
  return u.toString()
}

const FILE_KEYS = new Set(['folder', 'name', 'repo', 'path', 'revision', 'size', 'sha256', 'gated'])

function parseFile(raw: unknown, i: number): ManifestFile {
  if (!isRecord(raw)) throw new ManifestError(`files[${i}] must be an object`)
  const label = typeof raw.name === 'string' ? raw.name : String(i)
  const where = `files[${i}] (${label})`
  // the address is always built from repo, revision and path: a file that brings its own address is refused
  for (const k of Object.keys(raw)) if (!FILE_KEYS.has(k)) throw new ManifestError(`${where}: unknown field ${k}`)
  const folder = str(raw, 'folder', where)
  const name = str(raw, 'name', where)
  const repo = str(raw, 'repo', where)
  const path = str(raw, 'path', where)
  const revision = str(raw, 'revision', where)
  const sha256 = str(raw, 'sha256', where)
  if (!(MANIFEST_FOLDERS as readonly string[]).includes(folder)) throw new ManifestError(`${where}: folder ${folder} is not one the rental holds`)
  if (!REL_PATH.test(name)) throw new ManifestError(`${where}: name must be a relative path with plain characters (no .., no leading slash)`)
  if (!REPO.test(repo)) throw new ManifestError(`${where}: repo must look like owner/name`)
  if (!REL_PATH.test(path)) throw new ManifestError(`${where}: path must be a relative path with plain characters (no .., no leading slash)`)
  if (!HEX40.test(revision)) throw new ManifestError(`${where}: revision must be 40 hex characters`)
  if (!HEX64.test(sha256)) throw new ManifestError(`${where}: sha256 must be 64 hex characters`)
  const size = raw.size
  if (typeof size !== 'number' || !Number.isSafeInteger(size) || size <= 0) throw new ManifestError(`${where}: size must be a whole number of bytes above 0`)
  if (typeof raw.gated !== 'boolean') throw new ManifestError(`${where}: gated must be true or false`)
  const f: ManifestFile = { folder, name, repo, path, revision, size, sha256, gated: raw.gated }
  fileUrl(f) // the address it would download from must be https on huggingface.co
  return f
}

/** Checks a parsed manifest.json strictly and returns it typed; throws a ManifestError that says what is wrong. */
export function parseManifest(raw: unknown): Manifest {
  if (!isRecord(raw)) throw new ManifestError('the manifest must be an object')
  for (const k of Object.keys(raw)) if (k !== 'schema' && k !== 'pins' && k !== 'files') throw new ManifestError(`the manifest has an unknown field ${k}`)
  if (raw.schema !== 1) throw new ManifestError('the manifest has an unknown schema number')
  const pins = checkPins(raw.pins)
  if (!Array.isArray(raw.files) || raw.files.length === 0) throw new ManifestError('files must be a list with at least one file')
  const files = raw.files.map(parseFile)
  const seen = new Set<string>()
  for (const f of files) {
    const key = `${f.folder}/${f.name}`
    if (seen.has(key)) throw new ManifestError(`${key} is listed twice`)
    seen.add(key)
  }
  return { schema: 1, pins, files }
}

/** Reads <dir>/manifest.json (the shipped rentals folder) and checks it. */
export function loadManifest(dir: string): Manifest {
  let raw: unknown
  try {
    raw = JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8'))
  } catch (e) {
    throw new ManifestError(`the rental file list could not be read: ${e instanceof Error ? e.message : String(e)}`)
  }
  return parseManifest(raw)
}

/** Reads <dir>/constraints.txt: the package versions the install holds to (name==version lines only). */
export function loadConstraints(dir: string): string {
  return readFileSync(join(dir, 'constraints.txt'), 'utf8')
}

const keyOf = (folder: string, name: string): string => `${folder}/${name}`

/** The manifest entries for the files a job needs, and the ones it has no entry for (the rental cannot get those). */
export function filesFor(manifest: Manifest, selection: readonly FileRef[]): { files: ManifestFile[]; missing: FileRef[] } {
  const byKey = new Map(manifest.files.map((f) => [keyOf(f.folder, f.name), f]))
  const files: ManifestFile[] = []
  const missing: FileRef[] = []
  const seen = new Set<string>()
  for (const ref of selection) {
    const k = keyOf(ref.folder, ref.file)
    if (seen.has(k)) continue
    seen.add(k)
    const f = byKey.get(k)
    if (f) files.push(f)
    else missing.push({ folder: ref.folder, file: ref.file })
  }
  return { files, missing }
}

export interface ManifestTotals {
  count: number
  bytes: number
  gatedCount: number
  gatedBytes: number
}

export function totals(files: readonly Pick<ManifestFile, 'size' | 'gated'>[]): ManifestTotals {
  const t: ManifestTotals = { count: files.length, bytes: 0, gatedCount: 0, gatedBytes: 0 }
  for (const f of files) {
    t.bytes += f.size
    if (f.gated) {
      t.gatedCount += 1
      t.gatedBytes += f.size
    }
  }
  return t
}

/** What the install itself takes on the disk, GB: the Python environment with PyTorch, ComfyUI and the packs. */
export const INSTALL_GB = 10
/** The least disk worth renting, GB. */
export const MIN_DISK_GB = 60

/** Disk to ask for, GB: the models + 10 GB install + the LoRAs, plus 20 % headroom, at least 60, up to a multiple of 10.
 *  A GB here is 10^9 bytes, which is the larger count, so the disk is never short. */
export function diskGbFor(files: readonly Pick<ManifestFile, 'size'>[], loraBytes: number): number {
  if (!Number.isFinite(loraBytes) || loraBytes < 0) throw new ManifestError('the LoRA size must be a number of bytes, 0 or more')
  const modelBytes = files.reduce((n, f) => n + f.size, 0)
  const gb = ((modelBytes + loraBytes) / 1e9 + INSTALL_GB) * 1.2
  return Math.max(MIN_DISK_GB, Math.ceil(gb / 10) * 10)
}

/** The files a recipe loads for one variant (all variants when none is given), as folder and name. The folder comes
 *  from the model slot the file is chosen for. */
export function recipeFileRefs(recipe: Pick<Recipe, 'modelSlots' | 'variants'>, variantId?: string): FileRef[] {
  const folderOf = new Map(recipe.modelSlots.map((s) => [s.slot, s.folder]))
  const out: FileRef[] = []
  for (const v of recipe.variants) {
    if (variantId !== undefined && v.id !== variantId) continue
    for (const [slot, file] of Object.entries(v.models)) {
      const folder = folderOf.get(slot)
      if (folder && file) out.push({ folder, file })
    }
  }
  return out
}
