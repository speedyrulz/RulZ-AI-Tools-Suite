// The rules of "Add to this sweep": which images of the old sweep a new one can take over, and what its record says about them.
// The run itself is GridService's (service.ts); nothing here changes a file.
import { open } from 'node:fs/promises'
import { join } from 'node:path'
import { EARLIER_SWEEP_RAN, gridCellPrompt, gridCellSeed, gridRowCount, loraNotLoadedText, lorasOfSweep, recipeForCell, type GridCell, type GridCellRef, type GridFileRecord, type GridJob, type GridRequest } from '@shared/grid'
import { completeBlocks } from '../merge/graph'
import { LATER_HEAD, soundRecords, type FinishDifference } from './finish'
import { isLoraCheckNote } from './loraCheck'
import { filesOf, loraNamesOf } from './twoGpu'

export const ADD_NOTHING_NEW = 'There is nothing left to make: every image of the new sweep is in this one already.'
export const ADD_NOTHING_OLD = 'No image of this sweep fits the new one, so there is nothing to copy. Reopen it from History, change it and start it as a new sweep.'
export const ADD_DAMAGED = 'The saved record of this sweep is damaged, so nothing can be added to it. Reopen it from History and start it again as a new sweep.'

const slashes = (name: string): string => name.replace(/\\/g, '/')

// ---------------------------------------------------------------- which image is which

/** JSON with the keys of every object in order, so the same content is the same text. */
function stable(v: unknown): string {
  return JSON.stringify(v, (_, x: unknown) =>
    x !== null && typeof x === 'object' && !Array.isArray(x) ? Object.fromEntries(Object.entries(x).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) : x
  )
}

/**
 * Everything that made the image of a cell and can differ inside one sweep and the ones made from it: the merge as it is sent
 * (or the model file), the prompt and the seed. The rest is the same by construction: the new sweep gets the source's workflow.
 * Two cells with the same key show the same picture; a position never says that. The whole recipe counts, also the parts this
 * mode does not use, so a doubt makes an image again. Throws when the cell has no value.
 */
export function cellKey(req: GridRequest, cell: GridCellRef, blockInputs: string[] | null): string {
  const { axis, axisY } = req
  const words = [gridCellPrompt(req, cell.row), gridCellSeed(req, cell.row)]
  if (axis.kind === 'modelFile') {
    const model = axis.models?.[axis.values[cell.col]]
    if (!model) throw new Error('This column has no model file.')
    return stable(['model', slashes(model.trim()), ...words])
  }
  // JSON has no NaN: two of them would pass for the same value.
  if (![axis.values[cell.col], ...(axisY?.values ?? [])].every(Number.isFinite)) throw new Error('This cell has no value.')
  let recipe = recipeForCell(req, cell)
  if (recipe.mode === 'blocks' && blockInputs) recipe = completeBlocks(recipe, blockInputs)
  const { outputName: _, ...rest } = recipe
  const file = (name: string | null): string | null => (typeof name === 'string' ? slashes(name) : name)
  return stable(['merge', { ...rest, a: file(rest.a), b: file(rest.b), c: file(rest.c), loras: (rest.loras ?? []).map((l) => ({ ...l, name: slashes(l.name) })) }, ...words])
}

/** One cell of the new sweep: the place in the source's cells of the image it gets (null: it is made), and its star. */
export interface Take extends GridCellRef {
  from: number | null
  starred: boolean
}

/** Where every cell of the new sweep gets its image from. `usable`: the places in source.cells whose image can be copied. */
export function takesFor(source: GridJob, usable: number[], stars: GridCellRef[], req: GridRequest, blockInputs: string[] | null): Take[] {
  const can = new Set(usable)
  const star = new Set(stars.map((c) => `${c.row}:${c.col}`))
  const byKey = new Map<string, { images: number[]; next: number; starred: boolean }>()
  const starred = (i: number): boolean => star.has(`${source.cells[i].row}:${source.cells[i].col}`)
  for (const [i, c] of source.cells.entries()) {
    const key = cellKey(source.request, c, blockInputs)
    const have = byKey.get(key) ?? { images: [], next: 0, starred: false }
    byKey.set(key, have)
    if (can.has(i)) have.images.push(i)
    have.starred ||= starred(i)
  }
  const out: Take[] = []
  for (let row = 0; row < gridRowCount(req); row++) {
    for (let col = 0; col < req.axis.values.length; col++) {
      const have = byKey.get(cellKey(req, { col, row }, blockInputs))
      // A value that is in the sweep twice has two images: each cell gets its own, with its own star.
      const from = have?.images.length ? have.images[have.next++ % have.images.length] : null
      out.push({ col, row, from, starred: from !== null ? starred(from) : (have?.starred ?? false) })
    }
  }
  return out
}

// ---------------------------------------------------------------- the image files

const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
const PNG_END = Buffer.from([0, 0, 0, 0, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82])
const EDGE = 12

/** Whether a file starts and ends like an image, so that one that is empty, cut off or something else is made again. */
function looksWhole(head: Buffer, tail: Buffer, size: number): boolean {
  if (size < 2 * EDGE) return false
  if (head.subarray(0, PNG.length).equals(PNG)) return tail.equals(PNG_END)
  if (head[0] === 0xff && head[1] === 0xd8) return tail.includes(Buffer.from([0xff, 0xd9]))
  return head.toString('latin1', 0, 4) === 'RIFF' && head.toString('latin1', 8, 12) === 'WEBP' && head.readUInt32LE(4) + 8 <= size
}

/** The places in job.cells whose image can be taken over: done, under the cell's own file name, and a whole image. */
export async function usableImages(job: GridJob, dir: string, isImageName: (name: string) => boolean): Promise<number[]> {
  const out: number[] = []
  for (const [i, c] of job.cells.entries()) {
    // A file named after another cell would be a picture of other settings.
    if (c.status !== 'done' || typeof c.file !== 'string' || !isImageName(c.file) || !c.file.startsWith(`c${c.col}-r${c.row}.`)) continue
    try {
      const f = await open(join(dir, c.file), 'r')
      try {
        const { size } = await f.stat()
        const [head, tail] = [Buffer.alloc(EDGE), Buffer.alloc(EDGE)]
        await f.read(head, 0, EDGE, 0)
        await f.read(tail, 0, EDGE, Math.max(0, size - EDGE))
        if (looksWhole(head, tail, size)) out.push(i)
      } finally {
        await f.close()
      }
    } catch {
      /* gone, or it cannot be read: made again */
    }
  }
  return out
}

/** The same check on the bytes that were read for the copy. */
export const wholeImage = (bytes: Buffer): boolean => looksWhole(bytes.subarray(0, EDGE), bytes.subarray(-EDGE), bytes.length)

// ---------------------------------------------------------------- the model, LoRA and input files

const recordKey = (kind: string, name: string): string => `${kind}\0${slashes(name)}`

function usedFiles(req: GridRequest): Set<string> {
  const files = filesOf(req)
  return new Set([...files.models.map((m) => recordKey('model', m.name)), ...loraNamesOf(files).map((n) => recordKey('lora', n))])
}

/**
 * What compareFiles has to look at: the files both sweeps read. A file that was added has no record and is new anyway; one that
 * was taken out made none of the copied images.
 */
export function sharedFiles(source: GridJob, req: GridRequest): { job: GridJob; req: GridRequest } {
  const [before, after] = [usedFiles(source.request), usedFiles(req)]
  const both = structuredClone(req)
  both.axis.models = both.axis.models?.filter((m) => before.has(recordKey('model', m)))
  both.axis.loraFiles = both.axis.loraFiles?.filter((f) => before.has(recordKey('lora', f)))
  return { job: { ...source, files: soundRecords(source.files).filter((r) => r.kind === 'input' || after.has(recordKey(r.kind, r.name))) }, req: both }
}

/**
 * The file records of the new sweep: those of the source, since they say what the copied images were made with, and new ones
 * only for files the source did not read. A file the source kept no record of stays without one, so that is asked again later.
 */
export function recordsForBoth(source: GridJob, req: GridRequest, now: GridFileRecord[]): GridFileRecord[] {
  const before = usedFiles(source.request)
  return [...(sharedFiles(source, req).job.files ?? []), ...now.filter((r) => r.kind !== 'input' && !before.has(recordKey(r.kind, r.name)))]
}

// ---------------------------------------------------------------- the record

const ADDED_HEAD = 'Some images were copied from an earlier sweep, and the others were not made under the same conditions: '
/** What the two notes about conditions are called in a sweep that copied such images. */
const MAY_BE = 'Some of the copied images may have been made later, with '
const COPIED_HEADS: Array<[string, string]> = [
  [LATER_HEAD, `${MAY_BE}Finish missing images, and not under the same conditions as the others: `],
  [ADDED_HEAD, `${MAY_BE}Add to this sweep, and not under the same conditions as the others: `]
]

/** The note about the differences the user agreed to, or null when there are none. */
export function addedNote(found: FinishDifference[]): string | null {
  return found.length ? `${ADDED_HEAD}${found.map((f) => f.note).join('; ')}.` : null
}

/** Whether ComfyUI can have looked for LoRA weights for this image. It does not read a LoRA whose strengths are 0. */
function loadsLoras(req: GridRequest, cell: GridCellRef): boolean {
  // Then the warning is about something else, which is in the new sweep too.
  if (req.axis.kind === 'modelFile' || !lorasOfSweep(req).length) return true
  const { kind, loras } = recipeForCell(req, cell)
  return loras.some((l) => l.strength !== 0 || (kind === 'checkpoint' && l.clipStrength !== 0))
}

/**
 * The warnings of the source that can be about the images copied from it, in words that are true in the new sweep. `copied`: the
 * source's cells of those images. `workflowLoras`: the workflow, which is the same in both, loads LoRAs itself. The notes of the
 * LoRA check stay behind: the new sweep has its own, about its own files. Only when its check was not possible the old ones about
 * `unchecked`, the LoRAs of the new sweep, are all that is known.
 */
export function carriedNotes(source: GridJob, copied: GridCell[], workflowLoras: boolean, unchecked: string[] = []): string[] {
  const own = copied.filter((c) => !c.reused)
  // A record does not say which of the images a sweep copied its notes were about.
  const older = copied.filter((c) => c.reused)
  const withLoras = (cells: GridCell[]): boolean => cells.some((c) => workflowLoras || loadsLoras(source.request, c))
  const out: string[] = []
  for (const note of (Array.isArray(source.notes) ? source.notes : []) as unknown[]) {
    if (typeof note !== 'string') continue
    if (isLoraCheckNote(note)) {
      if (unchecked.some((name) => note.startsWith(`${name} `))) out.push(note)
      continue
    }
    const head = COPIED_HEADS.find(([h]) => note.startsWith(h))
    if (head) {
      // With several rounds of Finish missing images it is not known which round made an image, so the note says "may".
      const concerned = own.some((c) => (c.madeAt !== undefined) === (head[0] === LATER_HEAD))
      if (concerned) out.push(head[1] + note.slice(head[0].length))
    } else if (note.startsWith(MAY_BE)) {
      if (older.length) out.push(note)
    } else if (note.startsWith(EARLIER_SWEEP_RAN)) {
      if (withLoras(older)) out.push(note)
    } else out.push(note)
  }
  const weights = loraNotLoadedText(source.loraNotLoaded, true)
  if (weights && withLoras(own)) out.push(weights)
  return out
}

/** Only hints about where images came from: damaged ones are dropped, not the sweep. */
export function dropDamagedReuse(job: GridJob, isId: (id: string) => boolean): void {
  const from: unknown = job.continuedFrom
  if (from !== undefined) {
    const { id, reused } = (from ?? {}) as Record<string, unknown>
    if (typeof id === 'string' && isId(id) && typeof reused === 'number' && Number.isInteger(reused) && reused >= 0 && reused <= job.cells.length) job.continuedFrom = { id, reused }
    else delete job.continuedFrom
  }
  for (const c of job.cells) if ((c.reused as unknown) !== undefined && (c.reused as unknown) !== true) delete c.reused
}
