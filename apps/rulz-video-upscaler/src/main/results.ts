// The finished renders, in results.json. The files themselves stay in the output folder; the list only points to them.
import { promises as fs } from 'node:fs'
import { basename, join } from 'node:path'
import type { Mode, Result, SizeId, Speed, Spot } from '@shared/types'
import { UserError } from './errors'
import { isFile, isFullPath, isRecord, JsonFile } from './files'
import type { MediaFiles } from './media'

const KEEP = 200

/** A result as it is kept: with paths instead of addresses. */
export interface KeptResult {
  id: string
  name: string
  kind: 'video' | 'image'
  mode: Mode
  speed: Speed
  size: SizeId
  width: number
  height: number
  hdr: boolean
  faithful: boolean
  skin: boolean
  fps: number | null
  created: number
  seconds: number
  files: string[]
  /** The window can play the files. */
  playable: boolean
  /** The name to show for the source, the file to compare with, and the source itself: the first can be a copy in the work folder. */
  before: { name: string; path: string; source: string }
  spots: Spot[]
  /** Name of the picture in the thumbs folder. */
  thumb: string | null
  note: string | null
}

const isNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** The boxes as the compare view shows them. */
export function cleanSpots(given: unknown): Spot[] {
  if (!Array.isArray(given)) return []
  return given.flatMap((s): Spot[] => {
    if (!isRecord(s) || !isNumber(s.width) || !Array.isArray(s.points)) return []
    const points = s.points.filter((p): p is [number, number, number] => Array.isArray(p) && p.length === 3 && p.every(isNumber))
    return points.length ? [{ name: typeof s.name === 'string' ? s.name.slice(0, 80) : '', width: s.width, points }] : []
  })
}

/** The engine names boxes in one sentence of its note (`_tell_kept` in job.py). The sentence after it does not. */
function withoutNames(note: string | null): string | null {
  const at = note?.indexOf('Inside your boxes: ') ?? -1
  if (note === null || at < 0) return note
  const next = note.lastIndexOf('To see all that the model made')
  return `${note.slice(0, at)}${next > at ? note.slice(next) : ''}`.trim() || null
}

function cleanResult(v: unknown): KeptResult[] {
  if (!isRecord(v) || typeof v.id !== 'string' || !/^[\w-]{1,64}$/.test(v.id) || !Array.isArray(v.files) || !isRecord(v.before)) return []
  const files = v.files.filter((f) => isFullPath(f))
  const { name, path, source } = v.before
  if (files.length === 0 || typeof name !== 'string' || !isFullPath(path)) return []
  const number = (n: unknown): number => (isNumber(n) ? n : 0)
  return [
    {
      id: v.id,
      name: typeof v.name === 'string' ? v.name : basename(files[0]),
      kind: v.kind === 'image' ? 'image' : 'video',
      mode: v.mode === 'objects' || v.mode === 'hdr' || v.mode === 'taomate' || v.mode === 'skin' ? v.mode : 'upscale',
      speed: v.speed === 'full' ? 'full' : 'fast',
      size: v.size === '2k' ? '2k' : 'fullhd',
      width: number(v.width),
      height: number(v.height),
      hdr: v.hdr === true,
      faithful: v.faithful !== false,
      skin: v.skin === true,
      fps: isNumber(v.fps) && v.fps > 0 ? v.fps : null,
      created: number(v.created),
      seconds: number(v.seconds),
      files,
      playable: v.playable !== false,
      before: { name, path, source: isFullPath(source) ? source : path },
      spots: cleanSpots(v.spots),
      thumb: typeof v.thumb === 'string' && /^[\w-]{1,64}\.jpg$/.test(v.thumb) ? v.thumb : null,
      note: typeof v.note === 'string' ? v.note : null
    }
  ]
}

export interface ResultsDeps {
  file: string
  thumbs: string
  media: MediaFiles
  trashItem: (path: string) => Promise<void>
}

export class Results {
  private readonly file: JsonFile
  private kept: KeptResult[]
  /** Paths that were there at the last look. */
  private there = new Set<string>()

  constructor(private readonly d: ResultsDeps) {
    this.file = new JsonFile(d.file)
    const read = this.file.read()
    this.kept = Array.isArray(read) ? read.flatMap(cleanResult).slice(0, KEEP) : []
  }

  /** Looks which files are still there. */
  async look(): Promise<void> {
    const paths = new Set(this.kept.flatMap((r) => [...r.files, r.before.path, r.before.source]))
    const found = await Promise.all([...paths].map(async (p) => ((await isFile(p)) ? [p] : [])))
    this.there = new Set(found.flat())
  }

  /** The newest first, as the window shows them. */
  view(): Result[] {
    return this.kept.map(({ playable, files, before, thumb, ...r }) => {
      const url = (path: string, shown = true): string | null => (shown && this.there.has(path) ? this.d.media.add(path, `result:${r.id}`) : null)
      return {
        ...r,
        files: files.map((path) => ({ name: basename(path), path, url: url(path, playable), exists: this.there.has(path) })),
        before: { name: before.name, url: url(before.path), exists: this.there.has(before.path) || this.there.has(before.source) },
        thumb: thumb && this.d.media.add(join(this.d.thumbs, thumb), `result:${r.id}`, true)
      }
    })
  }

  /** `picture`: a JPEG of the result; it is copied. */
  async add(result: Omit<KeptResult, 'thumb'>, picture: string | null): Promise<void> {
    let thumb: string | null = null
    if (picture) {
      try {
        await fs.mkdir(this.d.thumbs, { recursive: true })
        await fs.copyFile(picture, join(this.d.thumbs, `${result.id}.jpg`))
        thumb = `${result.id}.jpg`
      } catch {
        /* a result without a picture is fine */
      }
    }
    const all = [{ ...result, thumb }, ...this.kept.filter((r) => r.id !== result.id)]
    this.kept = all.slice(0, KEEP)
    await this.look()
    await Promise.all(all.slice(KEEP).map((r) => this.forget(r)))
    await this.file.write(this.kept)
  }

  path(id: string, file: number): string {
    const path = this.kept.find((r) => r.id === id)?.files[file]
    if (!path) throw new UserError('This result is not in the list any more.')
    return path
  }

  /** Takes a result off the list. Its files stay unless `toBin`. */
  async remove(id: string, toBin: boolean): Promise<void> {
    const result = this.kept.find((r) => r.id === id)
    if (!result) throw new UserError('This result is not in the list any more.')
    if (toBin) {
      // The window must let go of the files first.
      this.d.media.drop(`result:${id}`)
      for (const path of result.files) {
        if (!(await isFile(path))) continue
        await this.d.trashItem(path).catch(() => {
          throw new UserError(`${basename(path)} could not be moved to the Recycle Bin. Another program may have it open. Close it and try again.`)
        })
      }
    }
    this.kept = this.kept.filter((r) => r.id !== id)
    await this.forget(result)
    await this.file.write(this.kept)
  }

  /** Takes the names that the person gave the boxes off the list. */
  forgetNames(): Promise<void> {
    this.kept = this.kept.map((r) => ({ ...r, note: withoutNames(r.note), spots: r.spots.map((s, i) => ({ ...s, name: `Box ${i + 1}` })) }))
    return this.file.wipe(this.kept)
  }

  idle(): Promise<void> {
    return this.file.idle()
  }

  private async forget(result: KeptResult): Promise<void> {
    this.d.media.drop(`result:${result.id}`)
    if (result.thumb) await fs.rm(join(this.d.thumbs, result.thumb), { force: true }).catch(() => undefined)
  }
}
