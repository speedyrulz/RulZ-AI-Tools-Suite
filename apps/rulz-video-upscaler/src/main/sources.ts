// The video or picture that is open, and its project. A newer open ends the interest in an older one: answers of the
// engine that come for a source that is not open any more are dropped.
import { promises as fs } from 'node:fs'
import { basename, dirname, extname, join } from 'node:path'
import { withoutPhoto } from '@shared/photos'
import { cleanCuts, clockOf, MAX_KEYS, retime } from '@shared/geometry'
import type { Followed, FollowEnd, Notice, OpenSource, Photo, Project, SavedFile, SkinShot, SourceInfo } from '@shared/types'
import type { Question, System } from './app'
import type { EngineControl } from './engine/control'
import { EngineEnded, fileProblem, UserError } from './errors'
import { isFile, isFullPath, isRecord, writeAtomic } from './files'
import type { MediaFiles } from './media'
import type { Photos } from './photos'
import { composeProject, fits, isPlainName, isProject, lostIn, placed, PROJECT_TYPE, readProject, type ProjectFile } from './projectFile'
import { atClock, cleanClock, cleanProject, cleanSkin, skinFields, withoutLone, type Projects } from './projects'
import type { AppStore } from './store'

export const VIDEO_TYPES = ['mp4', 'mov', 'mkv', 'webm', 'avi', 'm4v', 'wmv', 'mpg', 'mpeg', 'ts', 'm2ts', 'gif']
export const PICTURE_TYPES = ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'tif', 'tiff']

const GROUP = 'source'
const MAX_THUMBS = 400

export interface SourcesDeps {
  store: AppStore
  engine: Pick<EngineControl, 'ask' | 'mention'>
  media: MediaFiles
  projects: Projects
  photos: Photos
  system: Pick<System, 'pickFile' | 'saveFile' | 'confirm'>
  version: string
}

const typeOf = (path: string): string => extname(path).slice(1).toLowerCase()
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
    start: isNumber(v.start) ? Math.max(0, v.start) : 0,
    seconds: number('seconds'),
    counted: v.counted === true,
    audio: v.audio === true,
    hdr: v.hdr === true,
    playable: v.playable === true,
    bytes: number('bytes'),
    stamp: v.stamp
  }
}

const isPair = (p: unknown): p is [number, number] => Array.isArray(p) && p.length === 2 && p.every(isNumber)

/** Whether a wish of the window names a shot and a frame of this video. */
function inShot(v: Record<string, unknown>, info: SourceInfo): v is Record<string, unknown> & { frame: number; shot: [number, number] } {
  const frame = (n: unknown): n is number => Number.isInteger(n) && (n as number) >= 0 && (n as number) <= info.frames
  return frame(v.frame) && isPair(v.shot) && v.shot.every(frame) && v.shot[1] > v.shot[0]
}

/** The engine's places for a box that goes with a face, checked. */
function readFollowed(v: unknown, shot: [number, number], info: SourceInfo): Followed {
  const keys: Followed['keys'] = {}
  if (isRecord(v) && isRecord(v.keys)) {
    for (const [frame, at] of Object.entries(v.keys).slice(0, MAX_KEYS)) {
      if (/^\d{1,9}$/.test(frame) && Number(frame) >= shot[0] && Number(frame) < shot[1] && isPair(at)) keys[frame] = [Math.min(Math.max(at[0], 0), info.width), Math.min(Math.max(at[1], 0), info.height)]
    }
  }
  const frames = Object.keys(keys).map(Number)
  if (!isRecord(v) || frames.length === 0 || !isNumber(v.size) || v.size <= 0 || v.size > 1) throw new UserError('The face could not be followed. The log on the Engine page says more.')
  const end = (e: unknown): FollowEnd => (e === 'gone' || e === 'near' ? e : null)
  const [before, after] = Array.isArray(v.ends) ? v.ends : []
  return { keys, size: v.size, from: Math.min(...frames), to: Math.max(...frames), ends: [end(before), end(after)] }
}

/** What would be a pity to lose, in words, or ''. */
function workIn(project: Project | null): string {
  if (!project) return ''
  const { boxes, taomate, skipped } = project
  const parts = [[boxes.length, 'box', 'boxes'], [taomate.photos.length, 'photo', 'photos'], [skipped.length, 'shot left out', 'shots left out']] as const
  const words = parts.filter(([n]) => n > 0).map(([n, one, more]) => `${n} ${n === 1 ? one : more}`)
  return words.length > 1 ? `${words.slice(0, -1).join(', ')} and ${words.at(-1)}` : (words[0] ?? '')
}

export class Sources {
  /** Counts the opens: only the newest one is shown when its answer comes. */
  private opens = 0
  /** Counts the sources that were shown; an answer about an earlier one is not wanted any more. */
  private turn = 0
  /** Counts the faces that were followed: a cancelled one is not waited for any more. */
  private follows = 0
  /** The small copy of a source the window cannot play. */
  private copy: string | null = null
  /** Goes up over all sources, so that the window always sees that another project is there. */
  private revision = 0
  /** Sources that were open lately: what the window saves just after it opened another one still counts. */
  private readonly known = new Map<string, SourceInfo>()
  /** A question or a file dialog about a project is open. */
  private asking = false
  private notices = 0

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
    this.mustBeKnownType(path)
    await this.whileOpening(path, async (wanted) => {
      const { info, project } = await this.d.projects.open(await this.describe(path), this.findPhoto)
      if (wanted()) this.show(info, project)
    })
  }

  private mustBeKnownType(path: string): void {
    if (![...VIDEO_TYPES, ...PICTURE_TYPES].includes(typeOf(path))) throw new UserError(`The app cannot open ${basename(path)}. Choose a video such as MP4, MOV or MKV, or a picture such as PNG or JPG.`)
  }

  private async describe(path: string): Promise<SourceInfo> {
    this.mustBeKnownType(path)
    const name = basename(path)
    const found = await fs.stat(path).catch((e) => {
      throw new UserError(fileProblem(e, `${name} could not be opened`))
    })
    if (!found.isFile()) throw new UserError(`${name} is a folder. Choose a video or a picture.`)
    return readInfo(await this.d.engine.ask('open', { path }, 3 * 60_000))
  }

  /** `wanted` says whether nothing else was opened meanwhile. */
  private async whileOpening(path: string, run: (wanted: () => boolean) => Promise<void>): Promise<void> {
    const mine = ++this.opens
    this.d.store.update({ opening: basename(path) })
    try {
      await run(() => mine === this.opens)
    } catch (e) {
      // The person already opened something else, so nobody waits for this answer.
      if (mine === this.opens) throw e
    } finally {
      if (mine === this.opens) this.d.store.update({ opening: null })
    }
  }

  // ---------- project files ----------

  /** Says something in the window that nobody asked for. */
  tell(text: string, tone: Notice['tone'] = 'info'): void {
    this.d.store.update({ notice: { id: ++this.notices, tone, text } })
  }

  private async dialog<T>(run: () => Promise<T>): Promise<T> {
    this.asking = true
    try {
      return await run()
    } finally {
      this.asking = false
    }
  }

  private ask(question: Question): Promise<boolean> {
    return this.dialog(() => this.d.system.confirm(question))
  }

  /** Opens a project file: finds its video, asks what has to be asked, then shows it. It starts nothing and changes no setting. */
  async openProject(path: string): Promise<void> {
    if (this.asking) throw new UserError('Answer the open question first, then open the project again.')
    const { projects, photos } = this.d
    await this.whileOpening(path, async (wanted) => {
      const file = await readProject(path)
      const found = await this.findSource(file, path, wanted)
      if (!found || !wanted()) return
      const { told, same } = found
      const kept = await projects.open(told, this.findPhoto)
      const isOpen = (): boolean => this.now?.info.stamp === told.stamp
      const before = (): Project | null => (isOpen() ? this.mustBeOpen().project : projects.has(told.stamp) ? kept.project : null)
      const work = workIn(before())
      if (work && wanted() && !(await this.ask({ message: `This ${told.kind === 'image' ? 'picture' : 'video'} already has a setup with ${work}. Replace it?`, yes: 'Replace', no: 'Keep mine', careful: true }))) {
        if (wanted() && !isOpen()) this.show(kept.info, kept.project)
        return
      }
      // The clock somebody counted is better than what the file says now: the one kept here, then, for the same file, the project's.
      const info = kept.info === told && same ? atClock(told, cleanClock(file.project.clock, told)) : kept.info
      const project = await cleanProject(await placed(file, info, (photo) => photos.addData(photo.data, photo.type, photo.name)), info, this.findPhoto)
      if (!wanted()) return
      this.show(info, project, { before: before() })
      const words = [work ? 'The project was opened. Undo brings back the boxes and shots that were here before.' : '', lostIn(file, project)].filter(Boolean)
      if (words.length > 0) this.tell(words.join(' '))
      await projects.save(project, info.path).catch((e) => {
        throw new UserError(fileProblem(e, 'The project could not be saved'))
      })
    })
  }

  /** The video or picture of a project: beside it, where this app saw it last, or where the person says. null: cancelled. */
  private async findSource({ source }: ProjectFile, projectPath: string, wanted: () => boolean): Promise<{ told: SourceInfo; same: boolean } | null> {
    const types = source.kind === 'image' ? PICTURE_TYPES : VIDEO_TYPES
    const what = source.kind === 'image' ? 'picture' : 'video'
    // The name is checked before the disk is asked: looking for \\server\a.mp4 would already send Windows' sign-in there.
    const named = isPlainName(source.name) && types.includes(typeOf(source.name))
    const beside = named ? join(dirname(projectPath), source.name) : null
    const seen = this.d.projects.pathOf(source.stamp)
    const sizeOf = async (path: string | null, look: typeof fs.stat): Promise<{ path: string; size: number }[]> => {
      const s = path && (await look(path).catch(() => null))
      return path && s && s.isFile() ? [{ path, size: s.size }] : []
    }
    // A link beside the project could lead anywhere.
    const there = [...(await sizeOf(beside, fs.lstat as typeof fs.stat)), ...(await sizeOf(seen, fs.stat))]
    let at: string | null = (there.find((f) => f.size === source.bytes) ?? there[0])?.path ?? null
    let message = named ? `The ${what} ${source.name} is not beside the project.` : `The ${what} of this project was not found.`
    for (;;) {
      if (!at) {
        if (!wanted() || !(await this.ask({ message, detail: `Choose the ${what} to open the project with.`, yes: `Choose the ${what}`, no: 'Cancel' })) || !wanted()) return null
        at = await this.dialog(() => this.d.system.pickFile(`Choose the ${what} of the project`, [{ name: what === 'video' ? 'Videos' : 'Pictures', extensions: types }]))
        if (!at || !wanted()) return null
      }
      const told = await this.describe(at)
      const fit = fits(source, told)
      if (fit === 'same') return { told, same: true }
      if (fit === 'alike') {
        const also = what === 'video' ? 'the same shape and length' : 'the same shape'
        return wanted() && (await this.ask({ message: `${told.name} is not the same file as in the project, but it has ${also}. Use it?`, yes: 'Use it', no: 'Cancel' })) ? { told, same: false } : null
      }
      message = fit.no
      at = null
    }
  }

  /** Saves the open project as a file to keep or pass on. Later changes do not go into it. */
  async saveFile(): Promise<SavedFile | null> {
    const { info, project, looking } = this.mustBeOpen()
    if (looking) throw new UserError('The cuts are still being looked for. Save the file when that is done.')
    if (this.asking) return null
    const start = join(dirname(info.path), `${basename(info.path, extname(info.path))}.${PROJECT_TYPE}`)
    let path = await this.dialog(() => this.d.system.saveFile('Save a copy of the project', start, [{ name: 'RulZ Video Upscaler project', extensions: [PROJECT_TYPE] }]))
    if (!path) return null
    if (!isProject(path)) {
      // The dialog asked about a file of another name, which may be the video itself.
      path = `${path}.${PROJECT_TYPE}`
      if (await isFile(path)) throw new UserError(`${basename(path)} is there already. Choose another name.`)
    }
    const { text, photos, noted } = await composeProject(this.d.version, info, project, (id) => this.d.photos.read(id))
    await writeAtomic(path, text).catch((e) => {
      throw new UserError(fileProblem(e, 'The file could not be saved'))
    })
    return { name: basename(path), photos, noted }
  }

  /** The source of now makes room: nothing more is wanted from the engine for it. */
  private leave(): number {
    if (this.now) this.d.engine.mention('forget', { path: this.now.info.path })
    this.d.media.drop(GROUP)
    this.copy = null
    this.follows++
    return ++this.turn
  }

  private show(info: SourceInfo, project: Project, from: { before: Project | null } | null = null): void {
    const turn = this.leave()
    this.known.delete(info.stamp)
    this.known.set(info.stamp, info)
    if (this.known.size > 20) this.known.delete([...this.known.keys()][0])
    const url = info.playable ? this.d.media.add(info.path, GROUP) : null
    const looking = project.cuts === null || !info.counted
    const revision = ++this.revision
    this.d.store.update({
      source: { info, url, preview: url ? 'none' : 'making', looking, following: null, project, revision, opened: from && { ...from, revision } }
    })
    if (looking) void this.lookForCuts(turn, info)
    if (!url) void this.makeCopy(turn, info)
  }

  /** Asks for something that takes long. The engine can end meanwhile, for example with a render that was stopped: a new one
   *  starts by itself and is asked once more. */
  private async askLong(turn: number, cmd: 'cuts' | 'preview', path: string): Promise<unknown> {
    try {
      return await this.d.engine.ask(cmd, { path }, null)
    } catch (e) {
      if (turn !== this.turn || !(e instanceof EngineEnded)) throw e
      return this.d.engine.ask(cmd, { path }, null)
    }
  }

  private async lookForCuts(turn: number, info: SourceInfo): Promise<void> {
    let cuts: number[] | null = null
    // What a file says about its frames can be wrong. This look counts them, so the shortest clip needs it too.
    let counted = info
    try {
      const answer = info.kind === 'image' ? { cuts: [0] } : await this.askLong(turn, 'cuts', info.path)
      if (isRecord(answer) && Array.isArray(answer.cuts)) {
        if (isNumber(answer.frames) && answer.frames >= 1) {
          const frames = Math.trunc(answer.frames)
          const fps = isNumber(answer.fps) && answer.fps > 0 ? answer.fps : info.fps
          counted = { ...info, frames, fps, seconds: fps > 0 ? frames / fps : info.seconds, start: isNumber(answer.start) ? Math.max(0, answer.start) : info.start, counted: true }
        }
        cuts = cleanCuts(answer.cuts.filter(isNumber), counted.frames)
      }
    } catch {
      /* The window offers to look again, and a render of the whole clip as one shot still works. */
    }
    if (turn !== this.turn || !this.now) return
    if (!cuts) return this.set({ looking: false })
    const now = retime(this.now.project, this.now.project.clock, counted)
    // Cuts that are there already may have been changed by the person.
    const project = withoutLone({ ...now, clock: clockOf(counted), cuts: now.cuts ?? cuts, skipped: now.cuts ? now.skipped : [] })
    this.known.set(info.stamp, counted)
    this.set({ info: counted, looking: false, project, revision: ++this.revision })
    await this.d.projects.save(project, info.path).catch(() => undefined)
  }

  private async makeCopy(turn: number, info: SourceInfo): Promise<void> {
    let file: string | null = null
    try {
      const answer = await this.askLong(turn, 'preview', info.path)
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
    this.opens++
    this.leave()
    this.d.store.update({ source: null, opening: null })
  }

  /** A photo is being deleted, so the open project goes on without it. */
  dropPhoto(id: string): void {
    const project = this.now && withoutPhoto(this.now.project, id)
    if (project && project !== this.now?.project) this.set({ project, revision: ++this.revision })
  }

  /** Closes the source, and what the window still sends about any is not taken any more. */
  forgetAll(): void {
    this.close()
    this.known.clear()
  }

  /** Takes over what the person changed in the window. */
  async save(given: unknown): Promise<void> {
    const info = isRecord(given) && typeof given.stamp === 'string' ? this.known.get(given.stamp) : undefined
    if (!info) throw new UserError('This project belongs to a file that is not open.')
    const project = await cleanProject(given, info, this.findPhoto)
    if (this.now?.info.stamp === info.stamp) {
      // Cuts that were found while the window was still sending its copy are not lost.
      if (!project.cuts) Object.assign(project, { cuts: this.now.project.cuts, skipped: this.now.project.skipped })
      this.set({ project })
    }
    await this.d.projects.save(project, info.path).catch((e) => {
      throw new UserError(fileProblem(e, 'The project could not be saved'))
    })
  }

  /** Looks for the cuts again, in the background. */
  findCuts(): void {
    const { info, looking, project } = this.mustBeOpen()
    if (info.kind === 'image') throw new UserError('A picture has no shots.')
    if (looking) return
    this.stopFollowing()
    this.set({ looking: true, project: { ...project, cuts: null, skipped: [] }, revision: ++this.revision })
    void this.lookForCuts(this.turn, info)
  }

  /** Lays a box on the face in it through its shot. null: it was cancelled, or another file was opened. */
  async followFace(given: unknown): Promise<Followed | null> {
    const { info, looking } = this.mustBeOpen()
    const v: Record<string, unknown> = isRecord(given) ? given : {}
    if (info.kind === 'image') throw new UserError('A picture does not move.')
    if (looking) throw new UserError('Wait until the cuts are found.')
    if (!inShot(v, info) || !isPair(v.centre) || !isNumber(v.size) || typeof v.box !== 'string') throw new UserError('This frame is not in the video.')
    this.stopFollowing()
    const mine = this.follows
    const wish = { path: info.path, shot: v.shot, frame: v.frame, centre: v.centre, size: v.size }
    const ask = (): Promise<unknown> => this.d.engine.ask('follow', wish, null)
    this.set({ following: { box: v.box, share: 0 } })
    try {
      // Stopping a render can end the engine under this. Asking once more starts it again.
      const answer = await ask().catch((e: unknown) => {
        if (mine !== this.follows || !(e instanceof EngineEnded)) throw e
        return ask()
      })
      return mine === this.follows ? readFollowed(answer, v.shot, info) : null
    } catch (e) {
      if (mine !== this.follows) return null
      throw e
    } finally {
      if (mine === this.follows) this.set({ following: null })
    }
  }

  /** The engine tells how far it is. */
  followed(share: number): void {
    const following = this.now?.following
    if (following) this.set({ following: { ...following, share: Math.min(Math.max(share, following.share), 1) } })
  }

  stopFollowing(): void {
    if (!this.now?.following) return
    this.follows++
    this.d.engine.mention('forget', { path: this.now.info.path, only: 'follow' })
    this.set({ following: null })
  }

  /** One picture close to a face, before and after Real skin. */
  async skinShot(given: unknown): Promise<SkinShot> {
    const { info } = this.mustBeOpen()
    const turn = this.turn
    const v: Record<string, unknown> = isRecord(given) ? given : {}
    if (!inShot(v, info)) throw new UserError('This frame is not in the video.')
    if (!isNumber(v.width) || v.width < 16 || v.width > 16_384) throw new UserError('This size is not possible.')
    const wish = { path: info.path, frame: v.frame, shot: v.shot, skin: skinFields(cleanSkin(v.skin)), width: Math.round(v.width), face: isPair(v.face) ? v.face : null }
    const ask = (): Promise<unknown> => this.d.engine.ask('skin', wish, 5 * 60_000)
    // Stopping a render can end the engine under this. Asking once more starts it again.
    const answer = await ask().catch((e: unknown) => {
      if (turn !== this.turn || !(e instanceof EngineEnded)) throw e
      return ask()
    })
    if (turn !== this.turn) throw new UserError('Another file was opened.')
    const url = (file: unknown): string | null => (isFullPath(file) ? this.d.media.add(file, GROUP, true) : null)
    const made = isRecord(answer) ? answer : {}
    const [before, after] = [url(made.before), url(made.after)]
    if (!before || !after || !isNumber(made.width) || !isNumber(made.height)) throw new UserError('The picture could not be made. The log on the Engine page says more.')
    const faces = (Array.isArray(made.faces) ? made.faces : []).flatMap((f): [number, number][] => (isRecord(f) && isNumber(f.x) && isNumber(f.y) ? [[f.x, f.y]] : []))
    return { before, after, width: made.width, height: made.height, faces, face: isNumber(made.face) ? made.face : 0 }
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
