// The video or picture that is open, and its project. A newer open ends the interest in an older one: answers of the
// engine that come for a source that is not open any more are dropped.
import { promises as fs } from 'node:fs'
import { basename, extname } from 'node:path'
import { cleanCuts, MIN_SHOT } from '@shared/geometry'
import type { OpenSource, Photo, Project, SourceInfo } from '@shared/types'
import type { EngineControl } from './engine/control'
import { fileProblem, UserError } from './errors'
import { isFile, isFullPath, isRecord } from './files'
import type { MediaFiles } from './media'
import type { Photos } from './photos'
import { cleanProject, type Projects } from './projects'
import type { AppStore } from './store'

export const VIDEO_TYPES = ['mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v', 'wmv', 'mpg', 'mpeg', 'ts', 'm2ts', 'gif']
export const PICTURE_TYPES = ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff']

const GROUP = 'source'
const MAX_THUMBS = 400

export interface SourcesDeps {
  store: AppStore
  engine: Pick<EngineControl, 'ask'>
  media: MediaFiles
  projects: Projects
  photos: Photos
}

const isNumber = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v)

/** The engine's description of a file, checked. */
export function readInfo(v: unknown): SourceInfo {
  const numbers = ['width', 'height', 'frames', 'fps', 'seconds', 'bytes'] as const
  if (!isRecord(v) || !isFullPath(v.path) || typeof v.stamp !== 'string' || !numbers.every((k) => isNumber(v[k]))) throw new UserError('The engine gave no usable answer about this file. Look at the log on the Engine page.')
  const number = (k: (typeof numbers)[number]): number => v[k] as number
  return {
    path: v.path,
    name: typeof v.name === 'string' ? v.name : basename(v.path),
    kind: v.kind === 'image' ? 'image' : 'video',
    width: number('width'),
    height: number('height'),
    frames: Math.max(1, Math.trunc(number('frames'))),
    fps: number('fps'),
    seconds: number('seconds'),
    audio: v.audio === true,
    hdr: v.hdr === true,
    playable: v.playable === true,
    bytes: number('bytes'),
    stamp: v.stamp
  }
}

export class Sources {
  /** Counts the opens; an answer with an older number is not wanted any more. */
  private turn = 0
  /** The small copy of a source the window cannot play. */
  private copy: string | null = null
  /** Goes up over all sources, so that the window always sees that another project is there. */
  private revision = 0
  /** Sources that were open lately: what the window saves just after it opened another one still counts. */
  private readonly known = new Map<string, SourceInfo>()

  constructor(private readonly d: SourcesDeps) {}

  private get now(): OpenSource | null {
    return this.d.store.get().source
  }

  private set(change: Partial<OpenSource>): void {
    if (this.now) this.d.store.update({ source: { ...this.now, ...change } })
  }

  private readonly findPhoto = (id: unknown, name: unknown): Promise<Photo | null> => this.d.photos.find(id, name)

  /** What a render is compared with when the window cannot play the source itself. */
  get playableCopy(): string | null {
    return this.copy
  }

  mustBeOpen(): OpenSource {
    if (!this.now) throw new UserError('No video or picture is open. Open one first.')
    return this.now
  }

  async open(path: string): Promise<void> {
    const name = basename(path)
    const turn = ++this.turn
    const type = extname(path).slice(1).toLowerCase()
    if (![...VIDEO_TYPES, ...PICTURE_TYPES].includes(type)) throw new UserError(`The app cannot open ${name}. Choose a video such as MP4, MOV or MKV, or a picture such as PNG or JPG.`)
    this.d.store.update({ opening: name })
    try {
      const found = await fs.stat(path).catch((e) => {
        throw new UserError(fileProblem(e, `${name} could not be opened`))
      })
      if (!found.isFile()) throw new UserError(`${name} is a folder. Choose a video or a picture.`)
      const info = readInfo(await this.d.engine.ask('open', { path }, 3 * 60_000))
      const project = await this.d.projects.open(info, this.findPhoto)
      if (turn !== this.turn) return
      this.show(turn, info, project)
    } catch (e) {
      // The person already opened something else, so nobody waits for this answer.
      if (turn === this.turn) throw e
    } finally {
      if (turn === this.turn) this.d.store.update({ opening: null })
    }
  }

  private show(turn: number, info: SourceInfo, project: Project): void {
    this.d.media.drop(GROUP)
    this.copy = null
    this.known.delete(info.stamp)
    this.known.set(info.stamp, info)
    if (this.known.size > 20) this.known.delete([...this.known.keys()][0])
    const url = info.playable ? this.d.media.add(info.path, GROUP) : null
    const looking = project.cuts === null
    this.d.store.update({
      source: { info, url, preview: url ? 'none' : 'making', looking, project, revision: ++this.revision }
    })
    if (looking) void this.lookForCuts(turn, info)
    if (!url) void this.makeCopy(turn, info)
  }

  private async lookForCuts(turn: number, info: SourceInfo): Promise<void> {
    let cuts: number[] | null = null
    let { frames } = info
    try {
      // A clip too short for two shots needs no look.
      const answer = info.frames < 2 * MIN_SHOT ? { cuts: [0] } : await this.d.engine.ask('cuts', { path: info.path }, null)
      if (isRecord(answer) && Array.isArray(answer.cuts)) {
        if (isNumber(answer.frames) && answer.frames >= 1) frames = Math.trunc(answer.frames)
        cuts = cleanCuts(answer.cuts.filter(isNumber), frames)
      }
    } catch {
      /* The window offers to look again, and a render of the whole clip as one shot still works. */
    }
    if (turn !== this.turn || !this.now) return
    if (!cuts) return this.set({ looking: false })
    const project: Project = { ...this.now.project, cuts, skipped: this.now.project.skipped.filter((s) => cuts.includes(s)) }
    // A file's own note about its number of frames can be wrong. The look for cuts counted them.
    const counted: SourceInfo = frames === info.frames ? info : { ...info, frames, seconds: info.fps > 0 ? frames / info.fps : info.seconds }
    this.known.set(info.stamp, counted)
    this.set({ info: counted, looking: false, project, revision: ++this.revision })
    await this.d.projects.save(project).catch(() => undefined)
  }

  private async makeCopy(turn: number, info: SourceInfo): Promise<void> {
    let file: string | null = null
    try {
      const answer = await this.d.engine.ask('preview', { path: info.path }, null)
      if (isRecord(answer) && isFullPath(answer.file)) file = answer.file
    } catch {
      /* shown as failed */
    }
    if (turn !== this.turn || !this.now) return
    const url = file && this.d.media.add(file, GROUP)
    this.copy = url ? file : null
    this.set({ url, preview: url ? 'ready' : 'failed' })
  }

  /** Makes the copy again when it was deleted. */
  async checkCopy(): Promise<void> {
    const { now, copy, turn } = this
    if (!now || !copy || (await isFile(copy)) || turn !== this.turn) return
    this.copy = null
    this.set({ url: null, preview: 'making' })
    void this.makeCopy(turn, now.info)
  }

  close(): void {
    this.turn++
    this.copy = null
    this.d.media.drop(GROUP)
    this.d.store.update({ source: null, opening: null })
  }

  /** Takes over what the person changed in the window. */
  async save(given: unknown): Promise<void> {
    const info = isRecord(given) && typeof given.stamp === 'string' ? this.known.get(given.stamp) : undefined
    if (!info) throw new UserError('This project belongs to a file that is not open.')
    const project = await cleanProject(given, info, this.findPhoto)
    if (this.now?.info.stamp === info.stamp) {
      // Cuts that were found while the window was still sending its copy are not lost.
      project.cuts ??= this.now.project.cuts
      this.set({ project })
    }
    await this.d.projects.save(project).catch((e) => {
      throw new UserError(fileProblem(e, 'The project could not be saved'))
    })
  }

  /** Looks for the cuts again, in the background. */
  findCuts(): void {
    const { info, looking, project } = this.mustBeOpen()
    if (info.kind === 'image') throw new UserError('A picture has no shots.')
    if (looking) return
    this.set({ looking: true, project: { ...project, cuts: null, skipped: [] }, revision: ++this.revision })
    void this.lookForCuts(this.turn, info)
  }

  async thumbs(frames: unknown, width: unknown): Promise<(string | null)[]> {
    const { info } = this.mustBeOpen()
    const turn = this.turn
    if (!Array.isArray(frames) || frames.length > MAX_THUMBS || !frames.every((f) => Number.isInteger(f) && f >= 0 && f < info.frames)) throw new UserError('These frames are not in the video.')
    if (!isNumber(width) || width < 16 || width > 2048) throw new UserError('This size is not possible for a small picture.')
    if (frames.length === 0) return []
    const answer = await this.d.engine.ask('thumbs', { path: info.path, frames, width: Math.round(width) }, 3 * 60_000)
    if (turn !== this.turn) return frames.map(() => null)
    const files = isRecord(answer) && Array.isArray(answer.files) ? answer.files : []
    return frames.map((_, i) => (isFullPath(files[i]) ? this.d.media.add(files[i], GROUP, true) : null))
  }
}
