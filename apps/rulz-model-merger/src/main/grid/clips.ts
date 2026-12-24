// "Keep video clips": the clip of a video workflow next to each image of a sweep. The app's own ComfyUI saves it as an mp4 in
// its output folder (the nodes are added in template.ts); from there it is copied into the sweep's folder and removed. Here are
// the rules for those files. A clip is an extra: nothing that goes wrong with one may cost an image.
import { randomBytes, randomUUID } from 'node:crypto'
import { lstat, readFile, readdir, realpath, unlink, writeFile } from 'node:fs/promises'
import { join, win32, type PlatformPath } from 'node:path'
import { gridClipName, type GridCell, type GridClipInfo, type GridJob, type GridRequest } from '@shared/grid'
import { comboOptions } from '../comfy/parse'
import { renameWithRetry, unlinkWithRetry } from '../win/retry'
import type { OwnFolders } from './inputs'
import { quietly } from './references'
import type { ClipServer } from './template'

/** One clip, and all clips of one sweep. */
export const CLIP_MAX_BYTES = 100 * 1024 * 1024
export const CLIPS_MAX_BYTES = 2 * 1024 * 1024 * 1024
/** The app's own subfolder of ComfyUI's output folder. */
export const CLIP_FOLDER = 'rulz-clips'
export const CLIP_NAME = /^c\d+-r\d+\.mp4$/
const PART_NAME = /^\.rulz-clip-[0-9a-f]{16}\.tmp$/
const SERVER_NAME = /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}_00001_\.mp4$/

const firstLine = (why: string): string => why.split('\n')[0].slice(0, 300)
export const CLIPS_NONE = 'No video clips were kept: '
/** The start of the three below, and what it is in a sweep that copied clips. */
export const CLIPS_NONE_NEW = 'No video clips were kept for the new images: '
export const CLIPS_NOT_OWN = 'No video clips were kept: the app did not start this server, so it cannot reach the files it saves. Each image shows the first frame.'
export const CLIPS_NO_FOLDERS = 'No video clips were kept: the folders of the own server are not known.'
export const CLIPS_NO_NODES = 'No video clips were kept: this ComfyUI cannot save an H.264 mp4 with its own nodes (CreateVideo and SaveVideo). A newer version can.'
export const CLIPS_RATE_ASSUMED = 'The workflow does not say how many frames per second its video has, so the clips play at 24.'
export const CLIPS_RATE_UNREAD = 'The app cannot read how many frames per second the workflow uses for its video, so the clips play at 24.'
export const CLIPS_NO_SOUND = "The clips have no sound: what the workflow's sound needs is not there."
export const clipsMutedNote = (why: string): string => `Some clips have no sound: ComfyUI could not save a clip with the workflow's sound, so the sweep went on without it. The reason: ${firstLine(why)}`
export const CLIP_TOO_LARGE = 'Some clips were left out: a clip can have at most 100 MB. The images are all kept.'
export const CLIPS_TOO_MANY = 'Some clips were left out: the clips of one sweep can take at most 2 GB. The images are all kept.'
export const CLIP_GONE = 'The clip of this image is missing or damaged, so only the image is shown.'
export const clipFailedNote = (why: string): string => `Some clips could not be made or saved. Their images are not affected. The first reason: ${firstLine(why)}`
/** How clipFailedNote starts: one such note is enough for a sweep. */
export const CLIP_FAILED = clipFailedNote('').trimEnd()

/** What the notes about clips of a sweep are in one that copied images from it, or null when they no longer hold. `keeps`: the
 *  new sweep keeps clips. `lacks`: a copied image has no clip. Anything else stays as it is. */
export function carriedClipNote(note: string, keeps: boolean, lacks: boolean): string | null {
  if (keeps && (note.startsWith(CLIPS_NONE) || note.startsWith(CLIPS_NONE_NEW))) return null
  if (!note.startsWith(CLIP_FAILED)) return note
  return lacks ? `Some of the copied images have no clip, because it could not be made or saved.${note.slice(CLIP_FAILED.length - 'The first reason:'.length - 1)}` : null
}

// ---------------------------------------------------------------- what the server can do

const recOf = (v: unknown): Record<string, unknown> => (v !== null && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : {})

function inputOf(info: Record<string, unknown>, node: string, input: string): unknown {
  const inputs = recOf(recOf(info[node]).input)
  return recOf(inputs.required)[input] ?? recOf(inputs.optional)[input]
}

/** The option `key` of a list whose choices bring inputs of their own ("COMFY_DYNAMICCOMBO_V3"), or null. */
function nestedOption(spec: unknown, key: string): Record<string, unknown> | null {
  if (!Array.isArray(spec) || spec[0] !== 'COMFY_DYNAMICCOMBO_V3') return null
  const options = recOf(spec[1]).options
  return (Array.isArray(options) ? options.map(recOf) : []).find((o) => o.key === key) ?? null
}

/** How this server saves an H.264 mp4 with its core nodes, or null when it cannot. Read from its own node list. */
export function clipServerOf(info: Record<string, unknown>): ClipServer | null {
  if (!inputOf(info, 'CreateVideo', 'images') || !inputOf(info, 'CreateVideo', 'fps') || !inputOf(info, 'SaveVideo', 'video')) return null
  const even = nestedOption(inputOf(info, 'ResizeImageMaskNode', 'resize_type'), 'scale to multiple') !== null
  const format = inputOf(info, 'SaveVideo', 'format')
  const mp4 = nestedOption(format, 'mp4')
  if (mp4) {
    const codec = recOf(recOf(mp4.inputs).required).codec
    return nestedOption(codec, 'h264') || comboOptions(codec).includes('h264') ? { nested: true, even } : null
  }
  return comboOptions(format).includes('mp4') && comboOptions(inputOf(info, 'SaveVideo', 'codec')).includes('h264') ? { nested: false, even } : null
}

/** Whether CreateVideo takes the link the workflow gets its frame rate from: only one number with decimals fits, any other
 *  type is refused. `template`: the workflow the link is in. */
export function rateLinkFits(info: Record<string, unknown>, template: Record<string, unknown>, link: GridClipInfo['fpsLink']): boolean {
  if (!link) return false
  const node = recOf(info[String(recOf(template[link[0]]).class_type)])
  const at = (list: unknown): unknown => (Array.isArray(list) ? list[link[1]] : undefined)
  // A list of rates would make a clip of each.
  return at(node.output) === 'FLOAT' && at(node.output_is_list) !== true
}

// ---------------------------------------------------------------- the file

/** The part of an mp4 at `at`: its type, where its content starts and where it ends (which can be past the end of the file). */
function boxAt(b: Uint8Array, at: number, end: number): { type: string; from: number; to: number } | null {
  if (at + 8 > end) return null
  const view = new DataView(b.buffer, b.byteOffset, b.byteLength)
  const type = String.fromCharCode(b[at + 4], b[at + 5], b[at + 6], b[at + 7])
  let size = view.getUint32(at)
  let head = 8
  // 0: up to the end. 1: the size is in the 8 bytes that follow.
  if (size === 0) size = end - at
  else if (size === 1) {
    if (at + 16 > end) return null
    size = Number(view.getBigUint64(at + 8))
    head = 16
  }
  return size < head ? null : { type, from: at + head, to: at + size }
}

/** True for a whole mp4: its parts fill the file to the last byte, and the index a player needs is one of them. */
export function wholeMp4(b: Uint8Array): boolean {
  const seen = new Set<string>()
  let at = 0
  while (at + 8 <= b.length) {
    const box = boxAt(b, at, b.length)
    if (!box || (at === 0 && box.type !== 'ftyp')) return false
    seen.add(box.type)
    at = box.to
  }
  return at === b.length && seen.has('moov') && seen.has('mdat')
}

/** What a look for a sound track reads at most. An mp4 ComfyUI saves has a handful of parts on that way. */
const MAX_BOXES = 1000

/** True when one of the tracks of an mp4 is sound. What cannot be read counts as none. */
export function hasSound(b: Uint8Array): boolean {
  let left = MAX_BOXES
  // A track says what it is in moov > trak > mdia > hdlr.
  const find = (path: string[], from: number, end: number): boolean => {
    for (let at = from; left-- > 0; ) {
      const box = boxAt(b, at, end)
      if (!box || box.to > end) return false
      if (box.type === path[0]) {
        // After a version and an empty field of 4 bytes each.
        if (path.length === 1) return box.from + 12 <= box.to && String.fromCharCode(...b.subarray(box.from + 8, box.from + 12)) === 'soun'
        if (find(path.slice(1), box.from, box.to)) return true
      }
      at = box.to
    }
    return false
  }
  return find(['moov', 'trak', 'mdia', 'hdlr'], 0, b.length)
}

/** Puts a clip into a sweep's folder: under another name first, so a clip that is there is always a whole one. */
export async function storeClip(dir: string, name: string, bytes: Uint8Array, stopped: () => boolean = () => false): Promise<boolean> {
  const part = join(dir, `.rulz-clip-${randomBytes(8).toString('hex')}.tmp`)
  const target = join(dir, name)
  let moved = false
  try {
    if (stopped()) return false
    await writeFile(part, bytes, { flush: true, flag: 'wx' })
    if (stopped()) return false
    await renameWithRetry(part, target)
    moved = true
    // Nothing is awaited after this answer, so a cancel cannot come between the file and the record that names it.
    if (!stopped()) return true
    // Nothing will name it any more.
    await quietly(() => unlinkWithRetry(target))
    return false
  } finally {
    if (!moved) await quietly(() => unlinkWithRetry(part))
  }
}

/** The bytes of a clip of a sweep, or null when it is missing or damaged. */
export async function readClip(dir: string, name: string): Promise<Buffer | null> {
  if (!CLIP_NAME.test(name)) return null
  try {
    const file = join(dir, name)
    const st = await lstat(file)
    if (!st.isFile() || st.size > CLIP_MAX_BYTES) return null
    const bytes = await readFile(file)
    return wholeMp4(bytes) ? bytes : null
  } catch {
    return null
  }
}

/** Removes what a clip that was being written left behind when the app was closed or crashed. */
export async function removeClipParts(dir: string): Promise<void> {
  for (const name of await readdir(dir).catch(() => [] as string[])) if (PART_NAME.test(name)) await quietly(() => unlink(join(dir, name)))
}

// ---------------------------------------------------------------- the copy ComfyUI saves

/** One clip in the output folder of the own server. Its name is new for every image, so it is known before ComfyUI makes it
 *  and ComfyUI never answers from its cache with a file that is gone. */
export interface ServerClip {
  folders: OwnFolders
  /** SaveVideo's filename_prefix. */
  prefix: string
  name: string
}

export function newServerClip(folders: OwnFolders): ServerClip {
  const id = randomUUID()
  return { folders, prefix: `${CLIP_FOLDER}/${id}`, name: `${id}_00001_.mp4` }
}

/** The second server of a sweep on two cards has a base folder of its own (secondServer.ts). */
export const secondFolders = (f: OwnFolders): OwnFolders => ({ ...f, base: `${f.base}-2` })

interface ClipPlace {
  folders: Pick<OwnFolders, 'base' | 'path'>
  name: string
}

/** The file, or null when there is none. Throws when it is not a plain file right inside the app's own subfolder. */
async function findServerClip(c: ClipPlace): Promise<{ file: string; size: number } | null> {
  const path = c.folders.path ?? win32
  if (!SERVER_NAME.test(c.name)) throw new Error('That is not the name of a clip.')
  const output = path.join(c.folders.base, 'output')
  const dir = path.join(output, CLIP_FOLDER)
  const file = path.join(dir, c.name)
  try {
    const [inDir, st] = [await lstat(dir), await lstat(file)]
    // The output folder itself may be a link the user made. The app's subfolder and the clip may not: they could lead anywhere.
    const rel = path.relative(await realpath(output), await realpath(dir))
    if (!inDir.isDirectory() || !st.isFile() || rel.toLowerCase() !== CLIP_FOLDER) throw new Error(`${dir} is not a plain folder, so nothing in it is touched.`)
    return { file, size: st.size }
  } catch (e) {
    if ((e as NodeJS.ErrnoException).code === 'ENOENT') return null
    throw e
  }
}

/** Removes exactly this file. A missing one counts as removed; false: it could not be removed (now). */
export async function removeServerClip(c: ServerClip): Promise<boolean> {
  try {
    const found = await findServerClip(c)
    if (found) await unlinkWithRetry(found.file)
    return true
  } catch {
    return false
  }
}

/** The own server is about to start: removes the clips a crash left in its output folder. Never rejects. What is locked now goes
 *  at a later start, so a start does not wait for it. */
export async function removeOldServerClips(base: string, path: PlatformPath = win32): Promise<void> {
  for (const name of await readdir(path.join(base, 'output', CLIP_FOLDER)).catch(() => [] as string[])) {
    if (!SERVER_NAME.test(name)) continue
    await quietly(async () => {
      const found = await findServerClip({ folders: { base, path }, name })
      if (found) await unlink(found.file)
    })
  }
}

/** The bytes of the clip ComfyUI saved. Throws a plain message when there is none to keep. `room`: what the sweep may still take. */
export async function fetchServerClip(c: ServerClip, room: number): Promise<Buffer> {
  const found = await findServerClip(c)
  if (!found) throw new Error('ComfyUI did not save a clip.')
  if (found.size > CLIP_MAX_BYTES) throw new ClipLeftOut(CLIP_TOO_LARGE)
  if (found.size > room) throw new ClipLeftOut(CLIPS_TOO_MANY)
  const bytes = await readFile(found.file)
  if (bytes.length !== found.size || !wholeMp4(bytes)) throw new Error('ComfyUI did not save a whole clip.')
  return bytes
}

/** A limit was reached; the message is the sweep's note. */
export class ClipLeftOut extends Error {}

// ---------------------------------------------------------------- the record

/** What the clips of a sweep take. */
export const clipBytes = (cells: GridCell[]): number => cells.reduce((sum, c) => sum + (c.clip?.bytes ?? 0), 0)

/** Drops what a damaged record says about clips. The sweep and its images stay. */
export function dropDamagedClips(job: GridJob): void {
  const req = job.request as GridRequest & { clips?: unknown }
  if (req.clips !== undefined && typeof req.clips !== 'boolean') delete req.clips
  for (const c of job.cells) {
    if ((c.clip as unknown) === undefined) continue
    const { file, bytes, sound } = recOf(c.clip)
    if (c.status === 'done' && c.file && file === gridClipName(c) && CLIP_NAME.test(gridClipName(c)) && typeof bytes === 'number' && Number.isInteger(bytes) && bytes > 0 && bytes <= CLIP_MAX_BYTES) {
      c.clip = { file: gridClipName(c), bytes, ...(sound === true ? { sound } : {}) }
    } else delete c.clip
  }
}
