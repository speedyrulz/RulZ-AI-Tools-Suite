// The rules of "Finish missing images": which cells have no image, whether the files the sweep read are still the same, and
// what the user has to agree to. The run itself is GridService's (service.ts); nothing here changes a file.
import { createHash } from 'node:crypto'
import { stat } from 'node:fs/promises'
import { join, win32 } from 'node:path'
import { gridRowCount, type GridFileRecord, type GridJob, type GridRequest } from '@shared/grid'
import { resumedAtOf, type GridFinishConfirm } from '@shared/gridFinish'
import { normalizeServerUrl } from '@shared/serverUrl'
import { subfolderOf } from '../merge/modelFiles'
import { readSafetensorsHeader } from '../models/safetensors'
import { relativeNameParts } from '../win/paths'
import { inputFilesNow, type OwnFolders } from './inputs'
import { filesOf, loraNamesOf } from './twoGpu'

export const FINISH_TWO_CARDS = 'This sweep ran on two cards, so its missing images cannot be made later. Reopen it from History and start it again as a new sweep.'
export const FINISH_NOTHING = 'No image of this sweep is missing.'
export const FINISH_DAMAGED = 'The saved record of this sweep is damaged, so its missing images cannot be made. Reopen it from History and start it again as a new sweep.'

/**
 * The first app version that builds the cells of a sweep as this one does (0.31.0 changed which inputs of the workflow get the
 * prompt and the seed, and the order of the block values). RAISE IT to the version being released whenever that changes:
 * another prompt for the same request, from template.ts, merge/graph.ts, shared/grid.ts or cellPrompt in service.ts. New names
 * for copied input files (0.34.0) do not count, since the content is the same.
 */
export const CELLS_BUILT_ALIKE_SINCE = '0.31.0'

/** A confirm, and what the sweep keeps as a note once an image was made in spite of it. */
export interface FinishDifference extends GridFinishConfirm {
  note: string
}

/** The code holds a hash of the text, so a yes never counts for another file or version than the one that was shown. */
function difference(kind: string, message: string, note: string): FinishDifference {
  return { code: `${kind}:${createHash('sha256').update(message).digest('hex').slice(0, 12)}`, message, note }
}

const quoted = (names: string[]): string => names.map((n) => `"${n}"`).join(', ')
const slashes = (name: string): string => name.replace(/\\/g, '/')
const goneCode = (e: unknown): boolean => ['ENOENT', 'ENOTDIR'].includes((e as NodeJS.ErrnoException).code ?? '')

// ---------------------------------------------------------------- cells

/** One cell for every column and row, each once: anything else would leave holes or write one image twice. */
export function cellsSound(job: GridJob): boolean {
  const cols = job.request.axis.values.length
  const rows = gridRowCount(job.request)
  const seen = new Set<string>()
  for (const { col, row } of job.cells) {
    if (!Number.isInteger(col) || !Number.isInteger(row) || col < 0 || col >= cols || row < 0 || row >= rows) return false
    seen.add(`${row}:${col}`)
  }
  return seen.size === job.cells.length && job.cells.length === cols * rows
}

/**
 * The places in job.cells that have no image: everything that is not done, and done cells whose file is gone or empty. A file
 * that is there but cannot be looked at now counts as an image: it is never made again.
 */
export async function missingCells(job: GridJob, dir: string, isImageName: (name: string) => boolean): Promise<number[]> {
  const out: number[] = []
  for (const [i, c] of job.cells.entries()) {
    if (c.status === 'done' && typeof c.file === 'string' && isImageName(c.file)) {
      const there = await stat(join(dir, c.file)).then(
        (st) => st.size > 0,
        (e) => !goneCode(e)
      )
      if (there) continue
    }
    out.push(i)
  }
  return out
}

/** The job as it is while its missing images are made. The other cells, the stars and the first start stay. */
export function resumedJob(job: GridJob, missing: number[], now: number, notes: string[]): GridJob {
  const next = structuredClone(job)
  for (const i of missing) {
    const { col, row } = next.cells[i]
    next.cells[i] = { col, row, status: 'pending', file: null, error: null, seconds: null }
  }
  next.status = 'running'
  next.progress = null
  next.error = null
  next.finishedAt = null
  // Always later than the last time, also when the clock was set back: the window tells a new run from an old one by it.
  next.resumedAt = Math.max(now, resumedAtOf(job) + 1)
  for (const n of notes) addNote(next, n)
  return next
}

/** Adds a sentence to the sweep's notes once. */
export function addNote(job: GridJob, note: string): void {
  const have = Array.isArray(job.notes) ? job.notes : []
  if (!have.includes(note)) job.notes = [...have, note]
}

export const LATER_HEAD = 'Some images were made later, with Finish missing images, and not under the same conditions as the others: '

/** The note about the differences the user agreed to, or null when there are none. */
export function laterNote(found: FinishDifference[]): string | null {
  return found.length ? `${LATER_HEAD}${found.map((f) => f.note).join('; ')}.` : null
}

/** Throws when the user has not agreed to every difference. */
export function mustAgree(found: FinishDifference[], confirmed: string[]): void {
  const open = found.filter((d) => !confirmed.includes(d.code))
  if (open.length) throw new Error(`Agree to this first: ${open.map((d) => d.message).join(' ')}`)
}

// ---------------------------------------------------------------- app

function versionParts(version: string): number[] | null {
  return /^\d+\.\d+\.\d+$/.test(version) ? version.split('.').map(Number) : null
}

/** What is different about the app itself. `was`: the version in the sweep's record, which may hold any text. `images`: what the
 *  images are called that would be made now ("Add to this sweep" makes new ones). */
export function appDifferences(was: string, now: string, images = 'missing images'): FinishDifference[] {
  const made = versionParts(was)
  const limit = versionParts(CELLS_BUILT_ALIKE_SINCE) as number[]
  const first = made ? made.findIndex((n, i) => n !== limit[i]) : -1
  if (made && (first < 0 || made[first] > limit[first])) return []
  const message = made
    ? `This sweep was made with version ${was} of this app, which built the images in another way than this version does.`
    : `It is not known which version of this app made this sweep. Versions before ${CELLS_BUILT_ALIKE_SINCE} built the images in another way than this version does.`
  return [
    difference(
      'app',
      `${message} With the same settings, the ${images} can look different from the others.`,
      `${made ? `version ${was}` : 'an unknown version'} of this app before, version ${now} later, which can build the images in another way`
    )
  ]
}

// ---------------------------------------------------------------- server

const versionText = (v: string | null): string => (v ? `ComfyUI ${v}` : 'an unknown ComfyUI version')

/** What is different about the server. `job` says where the sweep was made. */
export function serverDifferences(job: Pick<GridJob, 'own' | 'serverUrl'>, was: string | null, now: { own: boolean; url: string; version: string | null }, images = 'missing images'): FinishDifference[] {
  const out: FinishDifference[] = []
  const clean = (url: unknown): string | null => {
    try {
      return typeof url === 'string' ? normalizeServerUrl(url) : null
    } catch {
      return null
    }
  }
  const place = (own: boolean, url: string | null): string => (own ? "the app's own server" : (url ?? 'another server'))
  const before = clean(job.serverUrl)
  // The own server may get another port at every start, so its address says nothing.
  const moved = typeof job.own === 'boolean' && (job.own !== now.own || (!now.own && before !== null && before !== clean(now.url)))
  if (moved) {
    const [from, to] = [place(job.own, before), place(now.own, clean(now.url))]
    out.push(difference('server', `This sweep was made on ${from}. The ${images} would be made on ${to}.`, `another server (${from} before, ${to} later)`))
  }
  if (!was || !now.version || was !== now.version) {
    const [from, to] = [versionText(was), versionText(now.version)]
    out.push(difference('version', `This sweep was made with ${from}, and the server now runs ${to}. The ${images} can look a little different.`, `${from} before, ${to} later`))
  }
  return out
}

// ---------------------------------------------------------------- files

/** The records of a saved sweep that can be used (a saved file may hold anything). */
export function soundRecords(files: unknown): GridFileRecord[] {
  if (!Array.isArray(files)) return []
  return files.filter((f): f is GridFileRecord => {
    if (f === null || typeof f !== 'object') return false
    const r = f as Record<string, unknown>
    return (r.kind === 'model' || r.kind === 'lora' || r.kind === 'input') && typeof r.name === 'string' && r.name !== '' && typeof r.hash === 'string' && Number.isFinite(r.size) && Number.isFinite(r.mtimeMs)
  })
}

const changedText = (names: string[]): string =>
  `${quoted(names)} ${names.length === 1 ? 'has' : 'have'} changed since this sweep was made, so new images would not fit the others. Put the old ${names.length === 1 ? 'file' : 'files'} back, or start the sweep again as a new one.`

/** The input files that have other content than their records say. `now`: what is there (hash null: it cannot be read). */
function changedInputs(records: GridFileRecord[], now: Array<{ name: string; hash: string | null }>): { changed: string[]; unknown: string[] } {
  const old = new Map(records.filter((r) => r.kind === 'input').map((r) => [r.name, r.hash]))
  const changed: string[] = []
  const unknown: string[] = []
  for (const f of now) {
    const hash = old.get(f.name)
    if (hash === undefined || f.hash === null) unknown.push(f.name)
    else if (hash !== f.hash) changed.push(f.name)
  }
  return { changed, unknown }
}

/** Throws when an input file changed between the check and the copy that is really used. */
export function checkStagedInputs(job: GridJob, staged: GridFileRecord[]): void {
  const { changed } = changedInputs(soundRecords(job.files), staged)
  if (changed.length) throw new Error(changedText(changed))
}

/**
 * Compares the files the sweep reads with the records it kept. `blocks`: a file is gone or is another one now. `differences`:
 * what cannot be told. The header hash of a model says nothing about its weights, so another modified time is asked about.
 * `folders` null: the server is not the app's own, or its folders are not known.
 */
export async function compareFiles(job: GridJob, req: GridRequest, prompts: Array<Record<string, unknown>>, folders: OwnFolders | null): Promise<{ blocks: string[]; differences: FinishDifference[] }> {
  const records = soundRecords(job.files)
  // Looked up without records too: the start copies these files, so a missing one stops it either way.
  const blocks: string[] = []
  let inputs: Awaited<ReturnType<typeof inputFilesNow>> = { files: [], outside: [] }
  if (folders) {
    try {
      inputs = await inputFilesNow(prompts, folders)
    } catch (e) {
      blocks.push((e as Error).message)
    }
  }
  if (!records.length) {
    return {
      blocks,
      differences: [
        difference(
          'no-records',
          'The app kept no record of the files this sweep used, so it cannot check that they are still the same.',
          'it is not known whether the model and input files were still the same'
        )
      ]
    }
  }
  if (!folders) {
    return {
      blocks: [],
      differences: [
        difference(
          'files-unchecked',
          'The app does not read the files of this server, so it cannot check that they are the ones the sweep was made with.',
          'it is not known whether the model and input files were still the same'
        )
      ]
    }
  }
  const path = folders.path ?? win32
  const used = filesOf(req)
  const { models } = used
  /** What the sweep loads and no record was seen of yet: the name, by kind and name. */
  const wanted = new Map<string, string>()
  for (const m of models) wanted.set(`model\0${slashes(m.name)}`, slashes(m.name))
  for (const n of loraNamesOf(used)) wanted.set(`lora\0${slashes(n)}`, slashes(n))
  const modelFolder = subfolderOf(models[0]?.kind ?? 'diffusion')
  const gone: string[] = []
  const changed: string[] = []
  const unknown: string[] = []
  const touched: string[] = []
  for (const r of records) {
    if (r.kind === 'input') continue
    wanted.delete(`${r.kind}\0${r.name}`)
    try {
      const file = path.join(folders.models, r.kind === 'lora' ? subfolderOf('lora') : modelFolder, ...relativeNameParts(r.name))
      const st = await stat(file).catch((e) => {
        if (goneCode(e)) return null
        throw e
      })
      if (!st?.isFile()) gone.push(file)
      else if (st.size !== r.size || (await readSafetensorsHeader(file)).headerSha256 !== r.hash) changed.push(r.name)
      else if (Math.abs(st.mtimeMs - r.mtimeMs) >= 1) touched.push(r.name)
    } catch {
      unknown.push(r.name)
    }
  }
  unknown.push(...wanted.values())

  const found = changedInputs(records, inputs.files)
  changed.push(...found.changed)
  unknown.push(...found.unknown, ...inputs.outside)
  if (gone.length) blocks.push(`${quoted(gone)} ${gone.length === 1 ? 'is' : 'are'} not there any more. Put ${gone.length === 1 ? 'it' : 'them'} back first.`)
  if (changed.length) blocks.push(changedText(changed))

  const differences: FinishDifference[] = []
  if (touched.length) {
    const names = quoted(touched)
    differences.push(
      difference(
        'file-time',
        `${names} ${touched.length === 1 ? 'was' : 'were'} saved again since this sweep was made. The size and the layer list are the same, but the app does not compare the weights.`,
        `${names} saved again in between`
      )
    )
  }
  if (unknown.length) {
    const names = quoted([...new Set(unknown)])
    differences.push(difference('files-unchecked', `The app cannot check whether ${names} is still what the sweep was made with.`, `not known whether ${names} was still the same`))
  }
  return { blocks, differences }
}
