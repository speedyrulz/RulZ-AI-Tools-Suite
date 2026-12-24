// The files a sweep on the app's own server reads. That server runs with --base-directory, so LoadImage and the like read
// <base>\input, while the user's workflows name files in <ComfyUI folder>\input. What is missing is copied over before the
// sweep, under a name made from its content, and the prompts are pointed at the copy. Also: the records of the model, LoRA
// and input files a sweep read.
import { createHash, randomBytes } from 'node:crypto'
import { constants as fsConstants, createReadStream, type Stats } from 'node:fs'
import { copyFile, lstat, mkdir, readdir, realpath, stat, unlink } from 'node:fs/promises'
import { win32, type PlatformPath } from 'node:path'
import type { GridFileRecord } from '@shared/grid'
import type { OwnServerSettings } from '@shared/types'
import { modelsPath, subfolderOf } from '../merge/modelFiles'
import { readSafetensorsHeader } from '../models/safetensors'
import { baseName, workflowInputFiles, type WorkflowInputFile } from '../quant/measure'
import { baseDirOf, comfyDirOf } from '../server/launch'
import type { SecondServerFiles } from '../server/secondServer'
import { relativeNameParts } from '../win/paths'
import { renameWithRetry } from '../win/retry'

/** The folders of the own server that runs. */
export interface OwnFolders {
  base: string
  comfy: string
  models: string
  /** Path functions for these folders: Windows ones by default. Tests pass those of their own system. */
  path?: PlatformPath
}

/** From the launch settings of the running server (never the settings form, which may have changed since). */
export function ownFoldersOf(s: OwnServerSettings | null): OwnFolders | null {
  return s ? { base: baseDirOf(s), comfy: comfyDirOf(s), models: modelsPath(s) } : null
}

/** One input of one node that has to name the copy. */
export interface InputRename {
  nodeId: string
  input: string
  from: string
  to: string
}

export interface StagedInputs {
  renames: InputRename[]
  records: GridFileRecord[]
}

type Nodes = Record<string, { class_type: string; inputs: Record<string, unknown> }>

/** The prompt with every renamed input file in it. */
export function applyInputNames(prompt: Record<string, unknown>, renames: InputRename[]): Record<string, unknown> {
  if (!renames.length) return prompt
  const out = structuredClone(prompt) as Nodes
  for (const r of renames) {
    const node = out[r.nodeId]
    if (node && node.inputs[r.input] === r.from) node.inputs[r.input] = r.to
  }
  return out
}

/** Videos can be large, so the file is read in pieces. */
async function fileSha256(file: string): Promise<string> {
  const hash = createHash('sha256')
  for await (const chunk of createReadStream(file, { highWaterMark: 4 * 1024 * 1024 })) hash.update(chunk as Buffer)
  return hash.digest('hex')
}

async function fileStat(file: string): Promise<Stats | null> {
  const st = await stat(file).catch(() => null)
  return st?.isFile() ? st : null
}

interface Wanted {
  folder: WorkflowInputFile['folder']
  relativePath: string
  /** By node and input. */
  readers: Map<string, { nodeId: string; input: string; from: string; classType: string }>
}

function wantedFiles(prompts: Array<Record<string, unknown>>): Wanted[] {
  const out = new Map<string, Wanted>()
  for (const prompt of prompts) {
    const nodes = prompt as Nodes
    for (const f of workflowInputFiles(nodes)) {
      const key = `${f.folder}\0${f.relativePath.replace(/\\/g, '/')}`
      const w = out.get(key) ?? { folder: f.folder, relativePath: f.relativePath, readers: new Map() }
      out.set(key, w)
      for (const r of f.readers) {
        const node = nodes[r.nodeId]
        w.readers.set(`${r.nodeId}\0${r.input}`, { ...r, from: node.inputs[r.input] as string, classType: node.class_type })
      }
    }
  }
  return [...out.values()]
}

/** The name a copy has until it is complete. */
const PART_NAME = /^\.rulz-input-[0-9a-f]{16}\.tmp$/

/** Removes what a copy left behind when the app was closed in the middle of it. Only one copy runs at a time: a sweep does
 *  not start while a reference image renders, and the other way round. */
async function removeOldParts(dir: string, path: PlatformPath): Promise<void> {
  const names = await readdir(dir).catch(() => [] as string[])
  for (const name of names) if (PART_NAME.test(name)) await unlink(path.join(dir, name)).catch(() => undefined)
}

/** The name a record has: the one the workflow uses. */
function recordName(w: Wanted): string {
  const name = w.relativePath.replace(/\\/g, '/')
  return w.folder === 'input' ? name : `${name} [${w.folder}]`
}

/**
 * Makes `source` a file of `dir` named after its content and returns that name. A file with the same content that is there
 * already is used; a file with other content is never replaced.
 */
async function copyIn(source: string, dir: string, tail: string, size: number, hash: string, path: PlatformPath): Promise<string> {
  await mkdir(dir, { recursive: true })
  for (let n = 1; n < 100; n++) {
    // The end of a very long name is kept (with its extension), so the whole stays a name Windows can hold.
    const name = `rulz_${hash.slice(0, 16)}_${n === 1 ? '' : `${n}_`}${tail.slice(-200)}`
    const target = path.join(dir, name)
    const there = await lstat(target).catch((e: NodeJS.ErrnoException) => {
      if (e.code === 'ENOENT') return null
      throw e
    })
    if (there) {
      if (there.isFile() && there.size === size && (await fileSha256(target)) === hash) return name
      continue
    }
    // Under another name first: a copy that stops half way must not look like the file.
    const part = path.join(dir, `.rulz-input-${randomBytes(8).toString('hex')}.tmp`)
    try {
      await copyFile(source, part, fsConstants.COPYFILE_EXCL)
      if ((await fileSha256(part)) !== hash) throw new Error('It changed while it was copied. Try again.')
      await renameWithRetry(part, target)
    } finally {
      await unlink(part).catch(() => undefined)
    }
    return name
  }
  throw new Error('No free file name was found.')
}

/**
 * Brings over the input files the prompts read (only the loaders that are really sent count) and says which inputs have to
 * name a copy. A file that is in <base>\input is used as it is. Files of the output and temp folders are always copied,
 * because the second server of a sweep on two cards has its own of those but reads the first one's input folder.
 * Throws a plain message when a file is found nowhere, is not inside its folder, or cannot be copied.
 */
export async function stageInputs(prompts: Array<Record<string, unknown>>, folders: OwnFolders): Promise<StagedInputs> {
  const path = folders.path ?? win32
  const inputDir = path.join(folders.base, 'input')
  const records: GridFileRecord[] = []
  const toCopy: Array<{ wanted: Wanted; source: string }> = []
  const missing = new Map<WorkflowInputFile['folder'], string[]>()

  // Every file is looked up before the first one is copied, so a refused start leaves nothing behind.
  for (const w of wantedFiles(prompts)) {
    // A full path does not depend on the server's folders: ComfyUI judges it, as before.
    if (win32.isAbsolute(w.relativePath)) continue
    let parts: string[]
    try {
      parts = relativeNameParts(w.relativePath)
    } catch {
      throw new Error(`The workflow names an input file ("${w.relativePath}") that is not inside a ComfyUI folder. Use the name of a file inside the ${w.folder} folder.`)
    }
    if (w.folder === 'input') {
      const file = path.join(inputDir, ...parts)
      const st = await fileStat(file)
      if (st) {
        try {
          records.push({ kind: 'input', name: recordName(w), size: st.size, mtimeMs: st.mtimeMs, hash: await fileSha256(file) })
        } catch {
          /* no record; the sweep goes on */
        }
        continue
      }
    }
    let source: string | null = null
    let leadsOut: string | null = null
    for (const root of [folders.base, folders.comfy]) {
      const dir = path.join(root, w.folder)
      const file = path.join(dir, ...parts)
      if (!(await fileStat(file))) continue
      // A link in the folder must not bring in a file from somewhere else.
      const [real, realDir] = await Promise.all([realpath(file), realpath(dir)])
      const rel = path.relative(realDir, real)
      if (rel !== '..' && !rel.startsWith(`..${path.sep}`) && !path.isAbsolute(rel)) {
        source = real
        break
      }
      leadsOut = dir
    }
    if (source) toCopy.push({ wanted: w, source })
    else if (leadsOut) throw new Error(`"${w.relativePath}" in ${leadsOut} is a link that leads outside that folder, so it is not copied. Put the file itself there.`)
    else missing.set(w.folder, [...(missing.get(w.folder) ?? []), w.relativePath])
  }
  if (missing.size) {
    const list = [...missing]
      .map(([folder, names]) => `${names.map((n) => `"${n}"`).join(', ')} (looked in ${path.join(folders.base, folder)} and ${path.join(folders.comfy, folder)})`)
      .join('; ')
    throw new Error(`The workflow reads files that were not found: ${list}. Put each file in one of those folders, or change the workflow.`)
  }

  if (toCopy.length) await removeOldParts(inputDir, path)
  const renames: InputRename[] = []
  for (const { wanted: w, source } of toCopy) {
    let name: string
    try {
      const st = await stat(source)
      const hash = await fileSha256(source)
      name = await copyIn(source, inputDir, baseName(w.relativePath), st.size, hash, path)
      records.push({ kind: 'input', name: recordName(w), size: st.size, mtimeMs: st.mtimeMs, hash })
    } catch (e) {
      throw new Error(`The input file "${w.relativePath}" could not be copied to ${inputDir}: ${(e as Error).message}`)
    }
    for (const { nodeId, input, from, classType } of w.readers.values()) {
      // LoadImageOutput is told the folder, as its own file list would.
      renames.push({ nodeId, input, from, to: classType === 'LoadImageOutput' ? `${name} [input]` : name })
    }
  }
  return { renames, records }
}

/** Records of the models and LoRAs a sweep loads. A file whose header cannot be read is left out. */
export async function modelRecords(files: SecondServerFiles, folders: OwnFolders): Promise<GridFileRecord[]> {
  const path = folders.path ?? win32
  const wanted = [
    ...files.models.map((m) => ({ kind: 'model' as const, sub: subfolderOf(m.kind), name: m.name.replace(/\\/g, '/') })),
    ...files.loras.map((name) => ({ kind: 'lora' as const, sub: subfolderOf('lora'), name: name.replace(/\\/g, '/') }))
  ]
  const unique = new Map(wanted.map((w) => [`${w.sub}/${w.name}`, w]))
  const read = await Promise.all(
    [...unique.values()].map(async ({ kind, sub, name }): Promise<GridFileRecord | null> => {
      try {
        const file = path.join(folders.models, sub, ...relativeNameParts(name))
        const [st, header] = await Promise.all([stat(file), readSafetensorsHeader(file)])
        return { kind, name, size: st.size, mtimeMs: st.mtimeMs, hash: header.headerSha256 }
      } catch {
        return null
      }
    })
  )
  return read.filter((r) => r !== null)
}
