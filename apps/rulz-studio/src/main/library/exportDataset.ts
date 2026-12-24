// "Export for training": pictures copied to a folder the user picked, numbered, each with its caption file. Nothing that
// is already there is ever replaced or removed.
import { existsSync } from 'node:fs'
import { readdir, readFile, realpath, rm } from 'node:fs/promises'
import { join, relative, resolve, isAbsolute, sep } from 'node:path'
import { crc32 } from 'node:zlib'
import type {
  DatasetFolder,
  DatasetOptions,
  DatasetPicture,
  DatasetPreview,
  DatasetRequest,
  DatasetResult,
  DatasetsApi
} from '@shared/datasetExport'
import type { LibraryItem, RecipeTask } from '@shared/types'
import { WORKFLOW_RECIPE_ID } from '@shared/workflows'
import { createExclusive, extOf } from './files'

export interface DatasetExportDeps {
  getItem: (id: string) => LibraryItem | null
  /** The task of an installed recipe; undefined when it is not installed. */
  recipeTask: (recipeId: string) => RecipeTask | undefined
  libraryDir: () => string
  /** Folder dialog for the pictures; null when cancelled. */
  chooseDirectory: () => Promise<string | null>
  /** Electron's shell.openPath: '' on success, else what went wrong. */
  openPath: (path: string) => Promise<string>
}

type Kind = 'instruction' | 'inpaint' | 'scene'

/** What the prompt of a picture is. When the recipe is no longer installed: the tag the queue gave an edit, then the
 *  recipe's id, then whether it was made from a picture. A wrong caption spoils a training, so in doubt there is none. */
function promptKind(item: LibraryItem, recipeTask: DatasetExportDeps['recipeTask']): Kind {
  const s = item.settings
  if (s.workflow || s.recipeId === WORKFLOW_RECIPE_ID) {
    // the prompt of a workflow is a guess among its texts, and with a picture going in it may well be an instruction
    const nodes = Object.values(item.apiPrompt ?? {})
    const fromPicture = nodes.length === 0 || nodes.some((n) => /load.?(image|video)|(image|video).?load/i.test(String(n?.class_type)))
    return fromPicture ? 'instruction' : 'scene'
  }
  const task =
    recipeTask(s.recipeId) ??
    item.tags.map((t) => /^edit: (.+)$/.exec(t)?.[1]).find(Boolean) ??
    /-(edit|inpaint)$/.exec(s.recipeId)?.[1]
  if (task) return task === 'edit' ? 'instruction' : task === 'inpaint' ? 'inpaint' : 'scene'
  if (s.values.mask) return 'inpaint'
  return s.values.image ? 'instruction' : 'scene'
}

const promptOf = (item: LibraryItem): string => String(item.settings.values.prompt ?? '').replace(/\s+/g, ' ').trim()

/** An upscale of an edited picture carries the instruction along: the same prompt as an instruction further back.
 *  'unknown' when a picture on the way back is gone. */
function inheritedInstruction(item: LibraryItem, deps: DatasetExportDeps): boolean | 'unknown' {
  const prompt = promptOf(item)
  let from = item.sourceItemId
  for (let hop = 0; from && hop < 20; hop++) {
    const source = deps.getItem(from)
    if (!source) return 'unknown'
    if (promptOf(source) === prompt && promptKind(source, deps.recipeTask) === 'instruction') return true
    from = source.sourceItemId
  }
  return false
}

/** `caption` on one line without `word` (literal, any case, whole words only), and without the commas and spaces it
 *  leaves behind. A hyphen or apostrophe joins: "man" stays in "man-made" and "man's". */
export function removeWord(caption: string, word: string): string {
  const line = caption.replace(/\s+/g, ' ').trim()
  const parts = word.trim().split(/\s+/).filter(Boolean)
  if (parts.length === 0) return line
  const pattern = parts.map((p) => p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join(' ')
  const inWord = '[\\p{L}\\p{M}\\p{N}_]'
  const re = new RegExp(`(?<!${inWord}|${inWord}[-'’])${pattern}(?!${inWord}|[-'’]${inWord})`, 'giu')
  const cut = line.replace(re, '')
  if (cut === line) return line
  return cut
    .replace(/\(\s*\)|\[\s*\]/g, '')
    .replace(/\s+/g, ' ')
    .replace(/ ([,.;:!?])(?= |,|$)/g, '$1')
    .replace(/,( ?,)+/g, ',')
    .replace(/^[ ,;:]+|[ ,;:]+$/g, '')
}

function describe(item: LibraryItem, options: DatasetOptions, deps: DatasetExportDeps): DatasetPicture {
  const out: DatasetPicture = { id: item.id, caption: null }
  if (extOf(item.file) !== 'png') out.keepsText = true
  const kind = promptKind(item, deps.recipeTask)
  const inherited = promptOf(item) !== '' && inheritedInstruction(item, deps)
  if (kind === 'instruction' || inherited === true) return { ...out, noCaption: 'instruction' }
  const caption = removeWord(promptOf(item), options.removeWord)
  // nothing but punctuation is no caption either
  if (!/[\p{L}\p{N}\p{S}]/u.test(caption)) return { ...out, noCaption: 'no-prompt' }
  return { ...out, caption, ...(kind === 'inpaint' ? { inpaint: true as const } : {}), ...(inherited === 'unknown' ? { sourceGone: true as const } : {}) }
}

function plan(ids: string[], options: DatasetOptions, deps: DatasetExportDeps): DatasetPreview {
  const out: DatasetPreview = { pictures: [], skipped: [] }
  for (const id of new Set(ids)) {
    const item = deps.getItem(id)
    if (item?.kind === 'video') out.skipped.push({ id, reason: 'clip' })
    else if (item?.kind === 'grid') out.skipped.push({ id, reason: 'grid' })
    else if (!item || !existsSync(item.file)) out.skipped.push({ id, reason: 'missing' })
    else out.pictures.push(describe(item, options, deps))
  }
  return out
}

const PNG_SIG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
const TEXT_CHUNKS = new Set(['tEXt', 'zTXt', 'iTXt', 'eXIf'])
const DAMAGED = 'The PNG file is damaged or cut off.'

/** The PNG without its text chunks; every other chunk byte for byte. Anything after the end chunk goes too. Throws on a
 *  file that is cut off or whose kept chunks do not match their checksums. */
export function cleanPng(png: Buffer): Buffer {
  if (png.length < 8 || !png.subarray(0, 8).equals(PNG_SIG)) throw new Error(DAMAGED)
  const keep: Buffer[] = [PNG_SIG]
  let pixels = false
  for (let at = 8; at + 12 <= png.length; ) {
    const end = at + 12 + png.readUInt32BE(at)
    if (end > png.length) break
    const type = png.toString('latin1', at + 4, at + 8)
    if (at === 8 && type !== 'IHDR') break
    if (!TEXT_CHUNKS.has(type)) {
      if (crc32(png.subarray(at + 4, end - 4)) !== png.readUInt32BE(end - 4)) break
      keep.push(png.subarray(at, end))
    }
    if (type === 'IDAT') pixels = true
    if (type === 'IEND') {
      if (!pixels) break
      return Buffer.concat(keep)
    }
    at = end
  }
  throw new Error(DAMAGED)
}

/** The number a file name starts with, when its stem is a number: '007.png', '007.txt', '007.caption.txt'. */
const numberOf = (name: string): number | undefined => {
  const m = /^(\d{1,12})(\.|$)/.exec(name)
  return m ? Number(m[1]) : undefined
}

async function namesIn(dir: string): Promise<string[]> {
  try {
    return await readdir(dir)
  } catch {
    throw new Error('The folder cannot be read. Choose it again.')
  }
}

async function nextNumber(dir: string): Promise<number> {
  let highest = 0
  for (const name of await namesIn(dir)) highest = Math.max(highest, numberOf(name) ?? 0)
  return highest + 1
}

async function refuseLibrary(dir: string, libraryDir: string): Promise<void> {
  // through links and junctions, or a folder inside the library could be reached under another name
  const real = (p: string): Promise<string> => realpath(p).catch(() => resolve(p))
  const rel = relative(await real(libraryDir), await real(dir))
  if (rel === '' || (rel !== '..' && !rel.startsWith(`..${sep}`) && !isAbsolute(rel))) {
    throw new Error("That folder is part of RulZ Render's picture library. Choose a folder outside the library.")
  }
}

/** Writes the picture and its caption under the next free number; returns the picture's file name. */
async function writeNumbered(dir: string, from: number, ext: string, data: Buffer, caption: string | null): Promise<{ name: string; number: number }> {
  let number = from
  for (let attempt = 0; attempt < 1000; attempt++, number++) {
    const taken = new Set((await namesIn(dir)).map(numberOf))
    while (taken.has(number)) number++
    const stem = String(number).padStart(3, '0')
    const name = `${stem}.${ext}`
    const mine = [name]
    if (!(await createExclusive(join(dir, name), data))) continue
    try {
      if (caption !== null) {
        if (!(await createExclusive(join(dir, `${stem}.txt`), caption))) {
          await rm(join(dir, name), { force: true })
          continue
        }
        mine.push(`${stem}.txt`)
      }
      // another program may have used the number meanwhile: its caption must not end up beside this picture
      if ((await namesIn(dir)).some((n) => numberOf(n) === number && !mine.includes(n))) {
        for (const n of mine) await rm(join(dir, n), { force: true })
        continue
      }
    } catch (e) {
      for (const n of mine) await rm(join(dir, n), { force: true }).catch(() => undefined)
      throw e
    }
    return { name, number }
  }
  throw new Error('No free number was found in that folder.')
}

function failure(e: unknown): string {
  const code = (e as { code?: string } | null)?.code
  if (code === 'ENOSPC') return 'The disk is full.'
  if (code === 'EACCES' || code === 'EPERM') return 'Access was denied.'
  if (code) return `The file could not be copied (${code}).`
  return e instanceof Error ? e.message : String(e)
}

export function createDatasetExport(deps: DatasetExportDeps): DatasetsApi {
  /** The folder of the dialog; `run` writes there and nowhere else. */
  let chosen: string | undefined
  let lastRun: string | undefined
  // one run after another, or two would hand out the same numbers
  let chain: Promise<unknown> = Promise.resolve()

  async function runNow(dir: string, request: DatasetRequest): Promise<DatasetResult> {
    await refuseLibrary(dir, deps.libraryDir()) // the library may have moved since the folder was picked
    let number = await nextNumber(dir)
    const { pictures, skipped } = plan(request.ids, request, deps)
    const result: DatasetResult = { path: dir, written: [], captions: 0, skipped, failed: [] }
    lastRun = dir
    for (const p of pictures) {
      try {
        const file = deps.getItem(p.id)?.file
        if (!file) throw new Error('The picture is no longer in the library.')
        let data = await readFile(file)
        const ext = extOf(file)
        if (ext === 'png') {
          const clean = cleanPng(data) // also the check that the file is whole
          if (!request.keepText) data = clean
        }
        const written = await writeNumbered(dir, number, ext, data, p.caption)
        number = written.number + 1
        result.written.push(written.name)
        if (p.caption !== null) result.captions++
      } catch (e) {
        result.failed.push({ id: p.id, error: failure(e) })
      }
    }
    return result
  }

  return {
    preview: async (ids, options) => plan(ids, options, deps),
    async chooseFolder(): Promise<DatasetFolder | null> {
      const dir = await deps.chooseDirectory()
      if (!dir) return null
      await refuseLibrary(dir, deps.libraryDir())
      const firstNumber = await nextNumber(dir)
      chosen = dir
      return { path: dir, firstNumber }
    },
    run(request) {
      const dir = chosen
      if (!dir) return Promise.reject(new Error('Choose a folder for the pictures first.'))
      const next = chain.then(() => runNow(dir, request))
      chain = next.catch(() => undefined)
      return next
    },
    async openFolder() {
      if (!lastRun) throw new Error('Nothing has been exported yet.')
      const problem = await deps.openPath(lastRun)
      if (problem) throw new Error(`The folder could not be opened: ${problem}`)
    }
  }
}
