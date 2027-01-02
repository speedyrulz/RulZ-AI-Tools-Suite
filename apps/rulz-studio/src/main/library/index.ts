// The picture library: pictures + settings files on disk are the truth, the sqlite index is a cache of them.
import { existsSync, readdirSync, readFileSync } from 'node:fs'
import { mkdir, readdir, readFile, rm, stat } from 'node:fs/promises'
import { join } from 'node:path'
import type { GalleryQuery } from '@shared/gallery'
import type { ClipUpscaleHow, LibraryItem, LibraryPage, PromptPattern, StudioSettings, TestRun, VideoInfo } from '@shared/types'
import { EXTEND_MAX_TOTAL_FRAMES, VIDEO_FPS } from '@shared/video'
import { WORKFLOW_RECIPE_ID } from '@shared/workflows'
import { writeAtomic } from '../atomicFile'
import type { Library, NewResult } from '../contracts'
import { makeId } from '../scheduler/ids'
import { readMp4FileFacts } from '../workflows/mp4'
import { LibraryIndex } from './db'
import {
  copyExclusive,
  createExclusive,
  dateFolder,
  extOf,
  imageSize,
  insideDir,
  isItemId,
  PICTURE_EXTS,
  pictureForSidecar,
  safeName,
  timePrefix,
  uniqueStem
} from './files'

export interface LibraryOptions {
  appDataDir: string
  getSettings: () => StudioSettings
  trash: (path: string) => Promise<void>
  makeThumbnail: (src: string, dest: string, maxPx: number) => Promise<void>
  /** Family and label of a recipe, for a test grid's settings file (the grid has no job to take them from). */
  recipeInfo?: (recipeId: string) => { family: string; label: string } | undefined
  now?: () => number
}

type Skipped = { file: string; reason: string }

const THUMB_PX = 384
/** How long a scan or a clean-up may hold the main process at a time: the window stays usable while it goes on. */
const SLICE_MS = 15
/** Items written to the index in one go by a rebuild. */
const REBUILD_STEP = 100

/** Resolves at once while the slice lasts, and lets everything else run when it is used up. */
function slices(): () => Promise<void> | undefined {
  let since = performance.now()
  return () => {
    if (performance.now() - since < SLICE_MS) return undefined
    return new Promise((resolve) =>
      setImmediate(() => {
        since = performance.now()
        resolve()
      })
    )
  }
}

/** The form of an item id (same as ITEM_ID in files.ts, without the job-id match). */
const ITEM_ID_FORM = /^\d{8}-\d{6}-[0-9a-z]{4}-[1-9]\d{0,5}$/

function msg(e: unknown): string {
  return e instanceof Error ? e.message : String(e)
}

/** Every .json file under dir; stops after each folder (see scan). A folder that cannot be read throws (with its name):
 *  a scan that silently skipped it would drop its pictures from the index. Only a missing library folder itself counts
 *  as empty. */
function* listJson(dir: string, out: string[], root = true): Generator<undefined, void> {
  let entries
  try {
    entries = readdirSync(dir, { withFileTypes: true })
  } catch (e) {
    if (root && (e as { code?: string }).code === 'ENOENT') return
    throw new Error(`The library folder ${dir} cannot be read (${msg(e)}); the index was kept as it was`)
  }
  for (const e of entries) {
    const p = join(dir, e.name)
    if (e.isDirectory()) yield* listJson(p, out, false)
    else if (e.isFile() && /\.json$/i.test(e.name)) out.push(p)
  }
  yield
}

/** Thrown by add() when the picture and its settings file are written but the index would not take them. */
export class IndexWriteError extends Error {
  readonly code = 'STUDIO_INDEX_WRITE'
}

/** Reads one settings file; the picture path is re-derived from where the file is, so a moved library still works. */
function readSidecar(file: string): { item: LibraryItem } | { reason: string; unreadable?: true } {
  let text: string
  try {
    text = readFileSync(file, 'utf8')
  } catch (e) {
    // the file is there but cannot be read right now (locked by a scanner, no access): not the same as damaged
    return { reason: `Could not be read: ${msg(e)}`, unreadable: true }
  }
  let raw: unknown
  try {
    raw = JSON.parse(text)
  } catch (e) {
    return { reason: `Not readable JSON: ${msg(e)}` }
  }
  const it = raw as Partial<LibraryItem> | null
  const ok =
    it !== null &&
    typeof it === 'object' &&
    typeof it.id === 'string' &&
    typeof it.jobId === 'string' &&
    typeof it.createdAt === 'number' &&
    typeof it.settings === 'object' &&
    it.settings !== null &&
    typeof it.settings.recipeId === 'string' &&
    typeof it.settings.values === 'object'
  if (!ok) return { reason: 'Not a RulZ Render settings file' }
  // ids name thumbnail files, so only the form the scheduler makes is accepted
  if (!isItemId(it.id, it.jobId)) return { reason: `Not a valid picture id: ${String(it.id).slice(0, 80)}` }
  const item = it as LibraryItem
  const picture = pictureForSidecar(file, extOf(String(item.file ?? '')))
  if (!picture) return { reason: 'The picture next to this settings file is missing' }
  item.file = picture
  item.sidecar = file
  item.tags = Array.isArray(item.tags) ? item.tags.filter((t) => typeof t === 'string') : []
  item.rating = typeof item.rating === 'number' ? item.rating : 0
  item.settings.loras = Array.isArray(item.settings.loras) ? item.settings.loras : []
  item.settings.models = item.settings.models ?? {}
  item.sentPrompt = typeof item.sentPrompt === 'string' ? item.sentPrompt : ''
  item.family = item.family ?? ''
  item.batchId = item.batchId ?? ''
  item.kind = item.kind === 'grid' ? 'grid' : item.kind === 'video' ? 'video' : 'image'
  if (item.kind === 'video' && item.settings.recipeId === WORKFLOW_RECIPE_ID) {
    // nothing is made up for a workflow's video: without its facts it has none
    if (!completeVideo(item.video)) delete item.video
  } else if (item.kind === 'video') {
    const v = (item as { video?: Partial<VideoInfo> }).video
    item.video = {
      fps: typeof v?.fps === 'number' && v.fps > 0 ? v.fps : VIDEO_FPS,
      frames: typeof v?.frames === 'number' ? v.frames : 0,
      durationS: typeof v?.durationS === 'number' ? v.durationS : 0
    }
  } else delete item.video
  // An extended clip's join list: a bad one is dropped, the clip stays (it plays as an ordinary video).
  if (item.clip !== undefined) {
    const joins = validJoins((item.clip as { joins?: unknown } | null)?.joins)
    if (item.kind === 'video' && item.settings.recipeId !== WORKFLOW_RECIPE_ID && joins) item.clip = { joins }
    else delete item.clip
  }
  // How RulZ Video Upscaler made a clip: a bad one is dropped like the join list.
  if (item.upscaled !== undefined) {
    const how = validHow(item.upscaled)
    if (item.kind === 'video' && how) item.upscaled = how
    else delete item.upscaled
  }
  if (typeof item.testId !== 'string' || !item.testId) delete item.testId
  // M3: the gallery picture an edit started from; settings files from before M3 have none
  if (typeof item.sourceItemId !== 'string' || !item.sourceItemId) delete item.sourceItemId
  // Wildcards: the prompt text a picture's prompt was picked from. A bad one is dropped; the picture stays.
  if (item.promptPattern !== undefined) {
    const p = validPattern(item.promptPattern)
    if (p) item.promptPattern = p
    else delete item.promptPattern
  }
  return { item }
}

/** The join list of an extended clip as it was written to a settings file: whole frame numbers, each above the one
 *  before, within the 60-second limit; undefined when it is not one (or empty: an unextended clip has no list). */
function validJoins(v: unknown): number[] | undefined {
  if (!Array.isArray(v) || v.length === 0 || v.length > 200) return undefined
  const ok = v.every((j, i) => Number.isInteger(j) && j > 0 && j <= EXTEND_MAX_TOTAL_FRAMES && (i === 0 || j > v[i - 1]))
  return ok ? (v as number[]) : undefined
}

function validHow(v: unknown): ClipUpscaleHow | undefined {
  const { size, speed } = (v ?? {}) as Partial<ClipUpscaleHow>
  return (size === 'fullhd' || size === '2k') && (speed === 'fast' || speed === 'full') ? { size, speed } : undefined
}

/** A prompt pattern as it was written to a settings file, or undefined when it is not one. */
function validPattern(v: unknown): PromptPattern | undefined {
  const p = v as Partial<PromptPattern> | null
  if (!p || typeof p !== 'object' || Array.isArray(p)) return undefined
  const modeOk = p.mode === 'random' || p.mode === 'every'
  const seedModeOk = p.seedMode === 'random' || p.seedMode === 'fixed' || p.seedMode === 'increment'
  const ok =
    typeof p.text === 'string' &&
    p.text.length <= 20_000 &&
    modeOk &&
    seedModeOk &&
    typeof p.seed === 'number' &&
    Number.isSafeInteger(p.seed) &&
    p.seed >= 0 &&
    typeof p.count === 'number' &&
    Number.isInteger(p.count) &&
    p.count >= 1 &&
    p.count <= 64
  return ok ? { text: p.text!, mode: p.mode!, seed: p.seed!, seedMode: p.seedMode!, count: p.count! } : undefined
}

const positive = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0

/** A video's facts when all of them are known. */
function completeVideo(v: Partial<VideoInfo> | undefined): v is VideoInfo {
  return !!v && positive(v.fps) && positive(v.frames) && positive(v.durationS)
}

const posInt = (v: unknown): number | undefined => (typeof v === 'number' && Number.isFinite(v) && v > 0 ? Math.round(v) : undefined)

/** Picture size of a video result: the server's metadata, else the job's width and height settings. */
function videoSize(r: NewResult): { width: number; height: number } {
  const v = r.job.settings.values
  return {
    width: posInt(r.video?.width) ?? posInt(v.width) ?? 0,
    height: posInt(r.video?.height) ?? posInt(v.height) ?? 0
  }
}

/** fps, frames and length of a workflow's video: only what the server or the file says. With two of the three the third
 *  is worked out; with less there are none. */
function workflowVideo(r: NewResult): VideoInfo | undefined {
  let { fps, frames, durationS } = r.video ?? {}
  if (positive(frames) && positive(fps) && !positive(durationS)) durationS = frames / fps
  else if (positive(frames) && positive(durationS) && !positive(fps)) fps = frames / durationS
  else if (positive(fps) && positive(durationS) && !positive(frames)) frames = Math.max(1, fps * durationS)
  const v = { fps, frames, durationS }
  if (!completeVideo(v)) return undefined
  return { fps: Math.round(v.fps * 1000) / 1000, frames: Math.round(v.frames), durationS: Math.round(v.durationS * 1000) / 1000 }
}

/** fps, frames and length of a video result: the server's metadata first, then the job's length setting at 24 fps. */
function videoInfo(r: NewResult): VideoInfo | undefined {
  if (r.job.settings.recipeId === WORKFLOW_RECIPE_ID) return workflowVideo(r)
  if (r.clip) {
    // An extended clip is longer than the job's length setting (that is only what was rendered, with the cut part in
    // it): never taken from there. Its frames come from the file or the server, or it is not filed.
    const frames = posInt(r.video?.frames)
    if (!frames) throw new Error('The length of the extended clip could not be read')
    const fps = r.video?.fps !== undefined && r.video.fps > 0 ? r.video.fps : VIDEO_FPS
    const durationS = r.video?.durationS !== undefined && r.video.durationS > 0 ? r.video.durationS : frames / fps
    return { fps, frames, durationS: Math.round(durationS * 1000) / 1000 }
  }
  const fps = r.video?.fps !== undefined && r.video.fps > 0 ? r.video.fps : VIDEO_FPS
  const frames = posInt(r.video?.frames) ?? posInt(r.job.settings.values.length) ?? 0
  const durationS = r.video?.durationS !== undefined && r.video.durationS > 0 ? r.video.durationS : frames / fps
  return { fps, frames, durationS: Math.round(durationS * 1000) / 1000 }
}

function cleanTags(tags: string[]): string[] {
  const seen = new Set<string>()
  const out: string[] = []
  for (const t of tags) {
    const s = String(t).trim()
    if (!s || seen.has(s.toLowerCase())) continue
    seen.add(s.toLowerCase())
    out.push(s)
  }
  return out
}

export function createLibrary(opts: LibraryOptions): Library {
  const now = opts.now ?? Date.now
  const libDir = (): string => join(opts.getSettings().libraryDir, 'Library')
  const thumbsDir = join(opts.appDataDir, 'thumbs')

  /** Reads every settings file. A generator: it stops after each folder and file, so a rebuild can let the app go on in
   *  between, while the scan at start runs through. */
  function* scan(): Generator<undefined, { items: LibraryItem[]; skipped: Skipped[] }> {
    const files: string[] = []
    yield* listJson(libDir(), files)
    files.sort()
    const items: LibraryItem[] = []
    const skipped: Skipped[] = []
    const ids = new Set<string>()
    let indexed: Map<string, LibraryItem> | undefined
    for (const f of files) {
      yield
      const r = readSidecar(f)
      if ('reason' in r) {
        skipped.push({ file: f, reason: r.reason })
        if (r.unreadable) {
          // a locked file must not make its picture vanish: the item the index already has stays
          indexed ??= new Map(index.query({ limit: index.count() }).items.map((it) => [it.sidecar, it]))
          const kept = indexed.get(f)
          if (kept && !ids.has(kept.id)) {
            ids.add(kept.id)
            items.push(kept)
          }
        }
      } else if (ids.has(r.item.id)) skipped.push({ file: f, reason: `Duplicate id ${r.item.id}` })
      else {
        ids.add(r.item.id)
        items.push(r.item)
      }
    }
    return { items, skipped }
  }

  /** Whether the library folder can be listed (a missing folder or an unplugged drive cannot). */
  function folderReadable(): boolean {
    try {
      readdirSync(libDir())
      return true
    } catch {
      return false
    }
  }

  /** After a scan of a readable folder: removes thumbnails of pictures that are gone (deleted outside Studio). Only
   *  files named '<item id>.jpg' directly in the thumbnail folder, whose id is in the library's form and not in the
   *  index, are touched; it runs in the background and errors are only logged. */
  function pruneThumbs(): void {
    void (async () => {
      let names: string[]
      try {
        names = await readdir(thumbsDir)
      } catch (e) {
        if ((e as { code?: string }).code !== 'ENOENT') console.warn(`RulZ Render: could not list the thumbnails: ${msg(e)}`)
        return
      }
      const pause = slices()
      for (const name of names) {
        await pause()
        if (closed) return
        const m = /^(.+)\.jpg$/.exec(name)
        if (!m || !ITEM_ID_FORM.test(m[1])) continue
        const file = insideDir(thumbsDir, name)
        if (!file) continue
        try {
          // checked again here: a thumbnail made meanwhile for an item added since the listing is kept
          if (!index.has(m[1])) await rm(file, { force: true })
        } catch (e) {
          console.warn(`RulZ Render: could not remove the thumbnail ${name}: ${msg(e)}`)
        }
      }
    })()
  }

  const index = LibraryIndex.open(join(opts.appDataDir, 'library.sqlite'))
  if (index.fresh) {
    // The index counts as current only after a scan of a readable folder: a missing or unreadable folder leaves it
    // pending, so the next start tries again instead of keeping an empty index.
    try {
      if (folderReadable()) {
        const steps = scan()
        let step = steps.next()
        while (!step.done) step = steps.next()
        const found = step.value.items
        // the folder may have gone while it was being read (a drive pulled out): an empty result is then not a scan
        if (folderReadable()) {
          index.replaceAll(found)
          index.markScanned()
          pruneThumbs()
        } else console.warn(`RulZ Render: the library folder ${libDir()} went away during the scan; the index will be rebuilt at the next start`)
      } else if (existsSync(libDir())) {
        console.warn(`RulZ Render: the library folder ${libDir()} cannot be read; the index will be rebuilt at the next start`)
      }
    } catch (e) {
      console.warn(`RulZ Render: library scan failed: ${msg(e)}`)
    }
  }
  /** Set by close(): add() refuses from then on, before writing anything. */
  let closed = false

  /** The settings file of item id written by an earlier add() whose index write failed: found by the deterministic
   *  name (base, base_2, ...) in the date folder. */
  function findOnDisk(dir: string, base: string, id: string): LibraryItem | undefined {
    for (let n = 1; n < 1000; n++) {
      const stem = n === 1 ? base : `${base}_${n}`
      const sidecar = join(dir, `${stem}.json`)
      if (!existsSync(sidecar)) {
        if (!PICTURE_EXTS.some((e) => existsSync(join(dir, `${stem}.${e}`)))) return undefined // past the taken names
        continue
      }
      const r = readSidecar(sidecar)
      if ('item' in r && r.item.id === id && existsSync(r.item.file)) return r.item
    }
    return undefined
  }

  /** The grid picture of test id written by an earlier addGrid() whose index write failed (also before a restart):
   *  found by its settings file, '<time>_test_<safe name>[_n].json' in any date folder, newest folder first. */
  function findGridOnDisk(id: string, safe: string): LibraryItem | undefined {
    let folders: string[]
    try {
      folders = readdirSync(libDir(), { withFileTypes: true })
        .filter((e) => e.isDirectory())
        .map((e) => e.name)
        .sort()
        .reverse()
    } catch {
      return undefined
    }
    const tail = `_test_${safe.replace(/[^A-Za-z0-9_-]/g, '')}`
    // 'HHMMSS' + tail + '.json' or 'HHMMSS' + tail + '_<n>.json'
    const name = (f: string): boolean => {
      const rest = f.slice(6)
      return /^\d{6}/.test(f) && (rest === `${tail}.json` || (rest.startsWith(`${tail}_`) && /^_\d+\.json$/.test(rest.slice(tail.length))))
    }
    for (const folder of folders) {
      let files: string[]
      try {
        files = readdirSync(join(libDir(), folder))
      } catch {
        continue
      }
      for (const f of files) {
        if (!name(f)) continue
        const r = readSidecar(join(libDir(), folder, f))
        if ('item' in r && r.item.id === id && r.item.kind === 'grid') return r.item
      }
    }
    return undefined
  }

  function upsertNew(item: LibraryItem): void {
    try {
      index.upsert(item)
    } catch {
      // one retry (a busy database)
      try {
        index.upsert(item)
      } catch (e) {
        // the files stay: the next add() of this id or a rebuild finds them by name
        throw new IndexWriteError(`The picture was saved but the library index would not take it (${msg(e)})`)
      }
    }
  }

  // add() calls run one after another so two pictures never pick the same file name
  let addChain: Promise<unknown> = Promise.resolve()
  const inFlightThumbs = new Map<string, Promise<string | null>>()

  /** Pending settings-file updates per item: rating, tags and trash of one item run one after another. */
  const itemChains = new Map<string, Promise<unknown>>()
  /** The rebuild that runs or waits to run: changes to items wait for it, so it never writes an older state over them. */
  let rebuilding: Promise<unknown> = Promise.resolve()

  function withItem<T>(id: string, fn: () => Promise<T>): Promise<T> {
    const after = rebuilding
    const run = (itemChains.get(id) ?? Promise.resolve()).then(() => after).then(fn)
    const tail = run.catch(() => undefined)
    itemChains.set(id, tail)
    void tail.then(() => {
      if (itemChains.get(id) === tail) itemChains.delete(id)
    })
    return run
  }

  const thumbFor = (id: string): string | null => insideDir(thumbsDir, `${id}.jpg`)

  async function addNow(r: NewResult): Promise<LibraryItem> {
    if (closed) throw new Error('The library is closed')
    const id = `${r.job.id}-${r.outputIndex}`
    const existing = index.get(id)
    if (existing) return existing
    const s = r.job.settings
    const created = r.job.finishedAt ?? now()
    const dir = join(libDir(), dateFolder(created))
    const base =
      `${timePrefix(created)}_${safeName(s.recipeId)}_${s.values.seed ?? 0}` +
      (r.outputIndex > 1 ? `_${r.outputIndex}` : '')
    const isVideo = r.ext === 'mp4' || r.ext === 'webm'
    // a video's size comes from the server's metadata, else from the job's own settings; its bytes are never decoded here
    const { width, height } = isVideo ? videoSize(r) : imageSize(r.bytes)
    const video = isVideo ? videoInfo(r) : undefined
    const { queuedAt, startedAt, finishedAt } = r.job
    await mkdir(dir, { recursive: true })
    // written before, but the index did not take it: index that copy instead of writing a second one
    const before = findOnDisk(dir, base, id)
    if (before) {
      upsertNew(before)
      return before
    }
    if (closed) throw new Error('The library is closed')
    // Another program may create files in the folder at any time: the name is only ours once the exclusive create
    // of both files succeeded; on a clash the next free name is tried.
    for (let attempt = 0; attempt < 1000; attempt++) {
      const stem = uniqueStem(dir, base)
      const file = join(dir, `${stem}.${r.ext}`)
      const sidecar = join(dir, `${stem}.json`)
      const item: LibraryItem = {
        id,
        file,
        sidecar,
        kind: isVideo ? 'video' : 'image',
        ...(video ? { video } : {}),
        ...(video && r.clip ? { clip: { joins: [...r.clip.joins] } } : {}),
        width,
        height,
        createdAt: created,
        jobId: r.job.id,
        batchId: r.job.batchId,
        promptId: r.job.promptId ?? '',
        settings: structuredClone(s),
        sentPrompt: r.job.sentPrompt,
        family: r.family,
        recipeLabel: r.recipeLabel,
        server: { ...r.server },
        timings: {
          queuedAt,
          startedAt,
          finishedAt,
          execS:
            startedAt !== undefined && finishedAt !== undefined ? Math.round((finishedAt - startedAt) / 100) / 10 : undefined
        },
        rating: 0,
        tags: cleanTags(r.job.tags ?? []),
        apiPrompt: r.apiPrompt
      }
      if (r.job.testId) item.testId = r.job.testId
      if (r.job.sourceItemId) item.sourceItemId = r.job.sourceItemId
      if (r.job.promptPattern) item.promptPattern = structuredClone(r.job.promptPattern)
      if (!(await createExclusive(file, r.bytes))) continue
      let sideOk: boolean
      try {
        sideOk = await createExclusive(sidecar, JSON.stringify(item, null, 2))
      } catch (e) {
        await rm(file, { force: true }).catch(() => undefined) // the picture Studio just created
        throw e
      }
      if (!sideOk) {
        await rm(file, { force: true }).catch(() => undefined)
        continue
      }
      upsertNew(item)
      return item
    }
    throw new Error(`No free file name for ${base} in ${dir}`)
  }

  const PNG_SIG = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]

  async function addGridNow(r: {
    run: TestRun
    png: Uint8Array
    width: number
    height: number
    server: LibraryItem['server']
  }): Promise<LibraryItem> {
    if (closed) throw new Error('The library is closed')
    if (r.png.length < 8 || PNG_SIG.some((b, i) => r.png[i] !== b)) throw new Error('The grid picture is not a PNG')
    const id = `${r.run.id}-1`
    if (!isItemId(id, r.run.id)) throw new Error('Not a valid test id')
    if (index.get(id)) throw new Error('This test already has a grid picture')
    const created = now()
    const dir = join(libDir(), dateFolder(created))
    const safe = r.run.spec.name.replace(/[^A-Za-z0-9_-]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40).replace(/-+$/g, '') || 'grid'
    const base = `${timePrefix(created)}_test_${safe}`
    const base0 = r.run.spec.base
    const recipe = opts.recipeInfo?.(base0.recipeId)
    await mkdir(dir, { recursive: true })
    // written before, but the index did not take it: index that copy instead of writing a second one
    const before = findGridOnDisk(id, safe)
    if (before) {
      upsertNew(before)
      return before
    }
    if (closed) throw new Error('The library is closed')
    for (let attempt = 0; attempt < 1000; attempt++) {
      const stem = uniqueStem(dir, base)
      const file = join(dir, `${stem}.png`)
      const sidecar = join(dir, `${stem}.json`)
      const item: LibraryItem & { test: TestRun } = {
        id,
        file,
        sidecar,
        kind: 'grid',
        testId: r.run.id,
        width: r.width,
        height: r.height,
        createdAt: created,
        jobId: r.run.id,
        batchId: r.run.id,
        promptId: '',
        settings: structuredClone(base0),
        sentPrompt: String(base0.values.prompt ?? ''),
        family: recipe?.family ?? '',
        recipeLabel: recipe?.label ?? '',
        server: { ...r.server },
        timings: {},
        rating: 0,
        tags: ['test', 'grid'],
        apiPrompt: {},
        test: structuredClone(r.run)
      }
      if (!(await createExclusive(file, r.png))) continue
      let sideOk: boolean
      try {
        sideOk = await createExclusive(sidecar, JSON.stringify(item, null, 2))
      } catch (e) {
        await rm(file, { force: true }).catch(() => undefined)
        throw e
      }
      if (!sideOk) {
        await rm(file, { force: true }).catch(() => undefined)
        continue
      }
      upsertNew(item)
      return item
    }
    throw new Error(`No free file name for ${base} in ${dir}`)
  }

  /** Ids of this run, so that two clips filed in one second never get the same. */
  const usedIds = new Set<string>()

  async function addUpscaledNow({ source, file: from, how, now: created }: Parameters<Library['addUpscaled']>[0]): Promise<LibraryItem> {
    if (closed) throw new Error('The library is closed')
    const facts = await readMp4FileFacts(from)
    const { width, height, frames } = facts
    if (!width || !height || !frames) throw new Error('The upscaled clip could not be read.')
    const fps = positive(facts.fps) ? facts.fps : (source.video?.fps ?? VIDEO_FPS)
    let jobId = makeId(created, Math.random, usedIds)
    while (index.hasJob(jobId)) jobId = makeId(created, Math.random, usedIds)
    const dir = join(libDir(), dateFolder(created))
    const s = source.settings
    const base = `${timePrefix(created)}_${safeName(s.recipeId)}_${s.values.seed ?? 0}_upscaled`
    await mkdir(dir, { recursive: true })
    for (let attempt = 0; attempt < 1000; attempt++) {
      if (closed) throw new Error('The library is closed')
      const stem = uniqueStem(dir, base)
      const file = join(dir, `${stem}.mp4`)
      const sidecar = join(dir, `${stem}.json`)
      const item: LibraryItem = {
        id: `${jobId}-1`,
        file,
        sidecar,
        kind: 'video',
        video: { fps, frames, durationS: Math.round((facts.durationS ?? frames / fps) * 1000) / 1000 },
        upscaled: { size: how.size, speed: how.speed },
        sourceItemId: source.id,
        width,
        height,
        createdAt: created,
        jobId,
        batchId: source.batchId,
        promptId: '',
        settings: structuredClone(s),
        sentPrompt: source.sentPrompt,
        ...(source.promptPattern ? { promptPattern: structuredClone(source.promptPattern) } : {}),
        family: source.family,
        recipeLabel: `${source.recipeLabel} (upscaled)`,
        server: { ...source.server },
        timings: {},
        rating: 0,
        tags: cleanTags([...source.tags, 'upscaled']),
        apiPrompt: structuredClone(source.apiPrompt)
      }
      if (!(await copyExclusive(file, from))) continue
      let sideOk = false
      try {
        // the other program may have been at the file while it was copied
        if ((await stat(file)).size !== (await stat(from)).size) throw new Error('The upscaled clip changed while it was copied.')
        sideOk = await createExclusive(sidecar, JSON.stringify(item, null, 2))
      } finally {
        if (!sideOk) await rm(file, { force: true }).catch(() => undefined) // the copy made just now
      }
      if (!sideOk) continue
      upsertNew(item)
      return item
    }
    throw new Error(`No free file name for ${base} in ${dir}`)
  }

  async function rebuildNow(): Promise<{ items: number; skipped: Skipped[] }> {
    // a missing or unreadable library folder (unplugged drive, network share down) must not empty the index
    const dir = libDir()
    const readable = folderReadable()
    if (!readable && index.count() > 0) {
      throw new Error(`The library folder ${dir} cannot be read; the index was kept as it was`)
    }
    // Noted before the scan: when the app is closed during a rebuild for a new library folder, the next start must not
    // take the list of the old folder for that of the new one.
    const wasPending = index.isPending()
    if (readable) index.markPending()
    const pause = slices()
    const goOn = async (): Promise<void> => {
      await pause()
      if (closed) throw new Error('The library is closed')
    }
    let r: { items: LibraryItem[]; skipped: Skipped[] }
    let stillReadable: boolean
    try {
      const steps = scan()
      let step = steps.next()
      while (!step.done) {
        await goOn()
        step = steps.next()
      }
      r = step.value
      // the folder may have gone while it was being read: the empty result must neither empty the index nor count as a scan
      stillReadable = folderReadable()
      if (!stillReadable && index.count() > 0) {
        throw new Error(`The library folder ${dir} cannot be read; the index was kept as it was`)
      }
    } catch (e) {
      if (!closed && !wasPending) index.markScanned() // nothing was changed: the index is as good as it was
      throw e
    }
    // Written in steps: what the window reads meanwhile is the old or the new state of an item, never an empty list.
    const keep = new Set(r.items.map((it) => it.id))
    for (let i = 0; i < r.items.length; i += REBUILD_STEP) {
      await goOn()
      index.upsertAll(r.items.slice(i, i + REBUILD_STEP))
    }
    await goOn()
    index.removeOthers(keep)
    if (readable && stillReadable) {
      index.markScanned()
      pruneThumbs()
    }
    return { items: r.items.length, skipped: r.skipped }
  }

  async function readTruth(id: string): Promise<LibraryItem> {
    const cur = index.get(id)
    if (!cur) throw new Error(`No picture with id ${id}`)
    // the settings file is the truth; fall back to the index copy when it cannot be read
    try {
      const raw = JSON.parse(await readFile(cur.sidecar, 'utf8')) as LibraryItem
      return { ...raw, file: cur.file, sidecar: cur.sidecar }
    } catch {
      return cur
    }
  }

  async function save(item: LibraryItem): Promise<LibraryItem> {
    await writeAtomic(item.sidecar, JSON.stringify(item, null, 2))
    index.upsert(item)
    return item
  }

  /** Settings file first: if the picture then fails, the settings file is written back and the item stays listed. */
  async function trashOne(id: string): Promise<string | undefined> {
    const item = index.get(id)
    if (!item) return 'Not found in the library'
    try {
      if (existsSync(item.sidecar)) await opts.trash(item.sidecar)
    } catch (e) {
      return msg(e)
    }
    try {
      if (existsSync(item.file)) await opts.trash(item.file)
    } catch (e) {
      // never leave a picture without its settings: write them back from the item in hand
      const back = await writeAtomic(item.sidecar, JSON.stringify(item, null, 2)).then(
        () => 'its settings file was put back',
        (e2: unknown) => `its settings file could not be put back either (${msg(e2)})`
      )
      return `The picture could not go to the Recycle Bin (${msg(e)}); ${back}. Nothing else was moved.`
    }
    const thumb = thumbFor(id)
    if (thumb) await rm(thumb, { force: true }).catch(() => undefined)
    index.remove(id)
    return undefined
  }

  return {
    add(r) {
      const run = addChain.then(() => addNow(r))
      addChain = run.catch(() => undefined)
      return run
    },
    addGrid(r) {
      const run = addChain.then(() => addGridNow(r))
      addChain = run.catch(() => undefined)
      return run
    },
    addUpscaled(r) {
      const run = addChain.then(() => addUpscaledNow(r))
      addChain = run.catch(() => undefined)
      return run
    },
    has: (jobId: string, outputIndex?: number) =>
      outputIndex === undefined ? index.hasJob(jobId) : index.has(`${jobId}-${outputIndex}`),
    hasItem: (id) => index.has(id),
    query: (q: GalleryQuery, o): LibraryPage => index.query(q, o),
    get: (id) => index.get(id),
    testPictures: (testId, jobIds) => index.testPictures(testId, jobIds),
    setRating(id, rating) {
      if (!Number.isInteger(rating) || rating < 0 || rating > 5) {
        return Promise.reject(new Error('Rating must be a whole number from 0 to 5'))
      }
      return withItem(id, async () => save({ ...(await readTruth(id)), rating }))
    },
    setTags(id, tags) {
      return withItem(id, async () => save({ ...(await readTruth(id)), tags: cleanTags(tags) }))
    },
    async trash(ids) {
      const trashed: string[] = []
      const failed: { id: string; error: string }[] = []
      for (const id of ids) {
        const error = await withItem(id, () => trashOne(id)).catch((e: unknown) => msg(e))
        if (error === undefined) trashed.push(id)
        else failed.push({ id, error })
      }
      return { trashed, failed }
    },
    tags: () => index.tags(),
    filePath: (id) => index.get(id)?.file ?? null,
    thumbnailPath(id) {
      const item = index.get(id)
      const dest = thumbFor(id)
      if (!item || !dest) return Promise.resolve(null)
      // no frame grabber in the main process: the gallery shows a video's first frame from the file itself
      if (item.kind === 'video') return Promise.resolve(null)
      if (existsSync(dest)) return Promise.resolve(dest)
      let p = inFlightThumbs.get(id)
      if (!p) {
        p = (async () => {
          try {
            await mkdir(thumbsDir, { recursive: true })
            await opts.makeThumbnail(item.file, dest, THUMB_PX)
            return existsSync(dest) ? dest : null
          } catch {
            return null
          } finally {
            inFlightThumbs.delete(id)
          }
        })()
        inFlightThumbs.set(id, p)
      }
      return p
    },
    indexFiled(jobs) {
      for (const job of jobs) {
        if (job.finishedAt === undefined) continue // nothing is filed before that time is noted
        const dir = join(libDir(), dateFolder(job.finishedAt))
        const prefix = `${timePrefix(job.finishedAt)}_`
        let names: string[]
        try {
          names = readdirSync(dir)
        } catch {
          continue // no folder of that day: nothing was filed
        }
        for (const name of names) {
          if (!name.startsWith(prefix) || !/\.json$/i.test(name)) continue
          const r = readSidecar(join(dir, name))
          if ('item' in r && r.item.jobId === job.id && !index.has(r.item.id)) index.upsert(r.item)
        }
      }
    },
    rebuild() {
      // Pending adds and settings-file updates land first, so the scan sees them. Those that come later wait for its end.
      const before = Promise.all([rebuilding, ...itemChains.values()])
      const run = addChain.then(() => before).then(rebuildNow)
      addChain = rebuilding = run.catch(() => undefined)
      return run
    },
    close: () => {
      closed = true
      index.close()
    }
  }
}
