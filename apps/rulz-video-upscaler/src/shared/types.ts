// What the window and the main process say to each other. The engine's own lines are described in docs/engine-protocol.md.

import type { Command, Why } from './commands'
import type { HelperPatch, HelperState } from './helper'

export type Mode = 'upscale' | 'objects' | 'hdr' | 'taomate' | 'skin'
export type Speed = 'fast' | 'full'
export type SizeId = 'fullhd' | '2k'
/** one: a single file. apart: every shot as its own file. */
export type How = 'one' | 'apart'

export interface SourceInfo {
  path: string
  name: string
  kind: 'video' | 'image'
  width: number
  height: number
  frames: number
  fps: number
  /** When the first frame is shown, in seconds: the sound can start earlier. */
  start: number
  seconds: number
  /** The engine looked at every frame. Before that, frames, fps and start are what the file says and its first seconds show. */
  counted: boolean
  audio: boolean
  hdr: boolean
  /** The window can play the file itself. */
  playable: boolean
  bytes: number
  /** Name, size and date: tells a changed file from the one we knew. */
  stamp: string
}

export interface Photo {
  /** Name of the kept copy in the app's data folder, never a path. */
  id: string
  name: string
  /** For <img>. */
  url: string
}

/** Someone or something the person wants to use in other videos too. Using it makes a copy, so a project never points here. */
export interface Known {
  id: string
  kind: 'person' | 'thing'
  name: string
  text: string
  photo: Photo | null
  added: number
}

export const MAX_KNOWN = 200

/** A 16:9 box around one thing. Positions are pixels of the source, frames are frames of the source. */
export interface Box {
  id: string
  name: string
  text: string
  photo: Photo | null
  /** Width of the box as a share of the picture's width, 0.05 to 1. */
  size: number
  /** 0.4 to 1: how closely it keeps to the video. */
  trust: number
  moves: boolean
  /** Frame -> centre of the box. At least one. */
  keys: Record<string, [number, number]>
}

/** A photo of someone or something in the video, which TaoMate takes real detail from. */
export interface TaomatePhoto {
  id: string
  photo: Photo
  /** Who or what is on it, in a few words. */
  text: string
  /** First frame of the only shot it is for. null, or a shot that is not there any more: every shot. */
  shot: number | null
}

export interface Taomate {
  photos: TaomatePhoto[]
  /** About the video itself. */
  text: string
  /** How much is drawn anew, REPAINT.min to REPAINT.max. */
  repaint: number
}

export const MAX_TAOMATE_PHOTOS = 6
/** Letters for one photo. */
export const MAX_TAOMATE_TEXT = 300
export const REPAINT = { min: 0.2, max: 0.9, start: 0.65 } as const
export const NO_TAOMATE: Taomate = { photos: [], text: '', repaint: REPAINT.start }

/** Real skin: the scanned skin of a real person on the faces. The numbers go from 0 to 2, 1 is 100 %. */
export interface Skin {
  /** Laid on after the render, with every choice but HDR. With mode 'skin' it always is. */
  on: boolean
  who: SkinId
  /** The video's own skin crisper. */
  sharp: number
  /** How clearly the pores are seen. */
  strength: number
  /** How large they are; 1 is as scanned. */
  pores: number
  lines: number
  freckles: number
  /** 1 is as in the video, more is oily. */
  shine: number
  /** Another number lays the freckles and pores elsewhere. */
  seed: number
}

/** The scans in engine/upscaler/skin/face/skins. */
export const SKINS = ['woman-21', 'woman-22', 'woman-23', 'man-24', 'person-25', 'woman-41', 'man-50', 'woman-60', 'man-62', 'man-64'] as const
export type SkinId = (typeof SKINS)[number]
export const SKIN_MOST_SEED = 9999
export const NO_SKIN: Skin = { on: false, who: 'woman-41', sharp: 0.3, strength: 0.3, pores: 1, lines: 0, freckles: 0, shine: 1, seed: 0 }

export interface SkinRequest {
  frame: number
  /** First frame of its shot and the one after its last. */
  shot: [number, number]
  skin: Skin
  /** How wide the finished picture will be. */
  width: number
  /** A place on the face to show, shares of the picture. null: the biggest one. */
  face: [number, number] | null
}

/** One face close up, before and after Real skin. */
/** A box that is to go with the face in it. */
export interface FollowRequest {
  box: string
  /** The frame that is shown: the face is looked for in the box there. */
  frame: number
  /** First frame of its shot and the one after its last. */
  shot: [number, number]
  centre: [number, number]
  size: number
}

/** Why following ended before the shot did: the face is out of sight, or somebody else may have taken its place. */
export type FollowEnd = 'gone' | 'near' | null

export interface Followed {
  keys: Box['keys']
  size: number
  /** The first and the last frame the face was seen on. */
  from: number
  to: number
  /** No box is large enough for this face. */
  tooLarge: boolean
  ends: [before: FollowEnd, after: FollowEnd]
}

export interface SkinShot {
  before: string
  after: string
  width: number
  height: number
  /** The middle of every face that gets skin, shares of the picture, and which one is shown. */
  faces: [number, number][]
  face: number
}

/** What a frame number means: how many there are, how many a second, and when the first one is shown. */
export type Clock = Pick<SourceInfo, 'frames' | 'fps' | 'start' | 'counted'>

/** What the person set up for one source. Kept, so opening the file again brings it back. */
export interface Project {
  stamp: string
  /** The clock that its frame numbers go by. The one a file tells can be wrong, and then they are worked out anew (retime). */
  clock: Clock
  mode: Mode
  speed: Speed
  size: SizeId
  how: How
  /** Where the model's picture does not match the clip, the clip is kept. Does not count for HDR and TaoMate. */
  faithful: boolean
  /** First frame of every shot, starting with 0. null: not looked for yet. */
  cuts: number[] | null
  /** First frames of the shots that are left as they are. */
  skipped: number[]
  boxes: Box[]
  /** Counts only with TaoMate. */
  taomate: Taomate
  skin: Skin
}

export interface OpenSource {
  info: SourceInfo
  /** Address of the file, or of its preview copy, for <video> and <img>. null while the preview is being made. */
  url: string | null
  preview: 'none' | 'making' | 'ready' | 'failed'
  /** Finding the cuts is running. */
  looking: boolean
  /** The box that is being laid on a face through its shot, and how much of that is done. */
  following: { box: string; share: number } | null
  project: Project
  /** Another number for every opening, also of the same file. */
  turn: number
  /** Goes up when main changed the project itself (opened, cuts found). The window then takes `project` over. */
  revision: number
  /** A project file was opened: with which revision, and what this source had before, for one step of Undo. */
  opened: { revision: number; before: Project | null } | null
}

/** Something main has to say that no call of the window asked for. */
export interface Notice {
  id: number
  tone: 'info' | 'error'
  text: string
}

export type JobState = 'starting' | 'running' | 'stopping' | 'done' | 'stopped' | 'error'

export interface Download {
  name: string
  done: number
  total: number | null
  speed: number
}

export interface Job {
  id: string
  state: JobState
  stage: string
  detail: string
  /** 0 to 1 for the whole job. */
  progress: number
  elapsed: number
  /** Seconds left, null until there is enough to go by. */
  left: number | null
  part: { n: number; of: number } | null
  shot: { n: number; of: number } | null
  download: Download | null
  kept: number
  error: string | null
  /** The source it works on. */
  sourceName: string
  sourceStamp: string
  mode: Mode
  /** Set when it is done: the entry in `results`. */
  resultId: string | null
  note: string | null
}

export interface Spot {
  name: string
  /** Width of the box as a share of the picture's width. */
  width: number
  /** [share of the time, x, y], shares of the picture. */
  points: [number, number, number][]
}

export interface ResultFile {
  name: string
  path: string
  url: string | null
  /** The file is still there. */
  exists: boolean
}

export interface Result {
  id: string
  name: string
  kind: 'video' | 'image'
  mode: Mode
  speed: Speed
  size: SizeId
  width: number
  height: number
  hdr: boolean
  /** false: as the model drew it, without keeping the source where the two do not match. */
  faithful: boolean
  /** Real skin was laid on the faces. */
  skin: boolean
  /** Frames a second. null: not known, or a picture. */
  fps: number | null
  created: number
  seconds: number
  files: ResultFile[]
  before: { name: string; url: string | null; exists: boolean }
  spots: Spot[]
  thumb: string | null
  note: string | null
}

export type CheckStatus = 'ok' | 'warn' | 'fail'

export interface Check {
  id: string
  status: CheckStatus
  text: string
}

export interface Gpu {
  /** nvidia-smi's uuid. */
  uuid: string
  name: string
  memoryMb: number
  driver: string
}

export interface InstallProgress {
  /** What is being done, a short sentence. */
  text: string
  step: number
  steps: number
  done: number | null
  total: number | null
}

/** Of the LTX models, which every render but TaoMate needs. */
export type ModelsState = 'unknown' | 'checking' | 'missing' | 'partial' | 'ready'

export interface MissingModel {
  name: string
  bytes: number | null
}

export interface EngineState {
  /** missing: nothing set up yet. broken: set up, but it cannot be used (`problem` says why). */
  status: 'missing' | 'installing' | 'ready' | 'broken'
  /** app: our own copy of WanGP. own: a WanGP the person has. */
  source: 'app' | 'own'
  /** WanGP's folder. */
  folder: string | null
  version: string | null
  /** The engine was written for this version and checked with it. */
  tested: boolean
  problem: string | null
  checks: Check[]
  gpus: Gpu[]
  install: InstallProgress | null
  /** How the last install or change ended. */
  outcome: { ok: boolean; message: string } | null
  models: ModelsState
  modelsMissing: MissingModel[]
  /** What only an HDR render needs and is not here yet. null: not looked for. */
  hdrMissing: MissingModel[] | null
  /** The same for TaoMate, which runs on models of its own. */
  taomateMissing: MissingModel[] | null
  /** Whether this WanGP has a TaoMate the app can use; null until someone looked. */
  taomateFits: boolean | null
  /** The engine process runs. */
  running: boolean
  /** WanGP is being loaded, or a check runs. */
  busy: string | null
  /** WanGP holds graphics memory. */
  held: boolean
  /** Bytes of kept parts, null until asked. */
  partsBytes: number | null
  /** A newer WanGP version was picked for this version of the app than the one installed. */
  updateReady: boolean
}

export interface Settings {
  theme: 'dark' | 'light' | 'system'
  outputDir: string
  /** Where the app keeps its own WanGP, Python, models and kept parts. */
  engineDir: string
  engineSource: 'app' | 'own'
  /** The WanGP folder of the person, for engineSource 'own'. */
  ownWangp: string | null
  /** One more folder to look for models in, only read. */
  extraModels: string | null
  /** uuid of the card to use, null: the one with the most memory. */
  gpu: string | null
  /** Minutes the models stay in graphics memory after a render. 0: given back at once. */
  keepLoaded: 0 | 5 | 15 | 60
  /** Versions of the licences the person agreed to, null: not yet. */
  licences: { ltx: string | null; wangp: string | null }
  /** The licence of MiniMax H3 the person agreed to, and why it covers them. null: not yet. */
  h3Licence: { version: string; basis: H3Basis } | null
}

/** Outside the US, the EU, the UK and South Korea; in the US for personal, non-commercial use; or with a written permission of one's own. */
export const H3_BASES = ['outside', 'us-personal', 'permission'] as const
export type H3Basis = (typeof H3_BASES)[number]

/** What the window may change by itself. Folders go through `pickFolder`. */
export type SettingsPatch = Partial<Pick<Settings, 'theme' | 'gpu' | 'keepLoaded'>>

export type FolderKind = 'output' | 'engine' | 'wangp' | 'models'

export interface AppState {
  /** Goes up with every change, so an old state never replaces a newer one. */
  seq: number
  version: string
  settings: Settings
  engine: EngineState
  source: OpenSource | null
  /** Something is being opened. */
  opening: string | null
  job: Job | null
  results: Result[]
  /** Remembered people and things, by name. */
  known: Known[]
  helper: HelperState
  /** The newest one. */
  notice: Notice | null
}

/** What the saved project file is called, whether photos are in it, and of which ones the notes could not be taken out. */
export interface SavedFile {
  name: string
  photos: number
  noted: string[]
}

/** Every call answers with this: a sentence when it did not work. `why` is for the commands from outside. */
export type Answer<T = null> = { ok: true; value: T } | { ok: false; message: string; why?: Why }

export type LinkId = 'ltx-licence' | 'wangp-licence' | 'wangp' | 'morpho' | 'driver' | 'vcredist' | 'wiki' | 'ltx' | 'h3-licence' | 'h3-permission' | 'h3-report' | 'taomate' | 'skins'

/** What preload puts on `window.upscaler`. */
export interface Api {
  state(): Promise<AppState>
  onState(listener: (state: AppState) => void): () => void

  setSettings(patch: SettingsPatch): Promise<Answer>
  /** Asks with Windows' folder dialog, then stores it. value: the folder, null when cancelled. */
  pickFolder(kind: FolderKind): Promise<Answer<string | null>>
  /** Forget the chosen folder: 'wangp' goes back to the app's own copy, 'models' to none. */
  clearFolder(kind: 'wangp' | 'models'): Promise<Answer>
  agree(licence: 'ltx' | 'wangp'): Promise<Answer>
  agreeH3(basis: H3Basis): Promise<Answer>

  openDialog(): Promise<Answer>
  /** A file dropped on the window. */
  openDropped(file: File): Promise<Answer>
  /** Open the file of a result as a new source. */
  openResultAsSource(id: string): Promise<Answer>
  closeSource(): Promise<Answer>
  saveProject(project: Project): Promise<Answer>
  /** Asks where, then saves the open project as a file to keep or pass on. value: null when cancelled. */
  saveProjectFile(): Promise<Answer<SavedFile | null>>
  /** Look for the cuts again, forgetting the corrections. */
  findCuts(): Promise<Answer>
  /** Addresses of small pictures of these frames of the open source, null where there is none. */
  thumbs(frames: number[], width: number): Promise<Answer<(string | null)[]>>
  /** A picture of the open source with Real skin, close to a face. */
  skinShot(request: SkinRequest): Promise<Answer<SkinShot>>
  /** null: it was cancelled. */
  followFace(request: FollowRequest): Promise<Answer<Followed | null>>
  stopFollowing(): Promise<Answer>
  pickPhoto(): Promise<Answer<Photo | null>>
  dropPhoto(file: File): Promise<Answer<Photo>>

  /** agreed: the person on the photo said yes. replace: the entry that it takes the place of. */
  remember(given: Pick<Known, 'kind' | 'name' | 'text' | 'photo'>, agreed: boolean, replace: string | null): Promise<Answer>
  /** everywhere: also take its photo out of every project and delete it at once. value: the ids of all kept copies of it. */
  forget(id: string, everywhere: boolean): Promise<Answer<string[]>>
  /** Remembered entries, kept photos, every project and the names in the list of results. */
  forgetEverything(): Promise<Answer>

  start(): Promise<Answer>
  /** force: end the engine instead of waiting for it. */
  stop(force: boolean): Promise<Answer>

  showResult(id: string, file: number): Promise<Answer>
  playResult(id: string, file: number): Promise<Answer>
  /** Take it off the list. toBin: also move its files to the Recycle Bin. */
  removeResult(id: string, toBin: boolean): Promise<Answer>

  checkEngine(): Promise<Answer>
  install(): Promise<Answer>
  cancelInstall(): Promise<Answer>
  checkModels(): Promise<Answer>
  releaseMemory(): Promise<Answer>
  measureParts(): Promise<Answer>
  clearParts(): Promise<Answer>
  engineLog(): Promise<Answer<string[]>>

  /** A command from outside (docs/commands.md) that the window carries out. The window answers each with commandDone. */
  onCommand(listener: (ask: { id: number; command: Command }) => void): () => void
  /** The window listens from now on. */
  commandsReady(): Promise<Answer>
  commandDone(id: number, answer: Answer<unknown>): Promise<Answer>

  /** Another server takes what was chosen for it before, or its usual address without a model; a key and an agreement count only for their own server. */
  helperSetup(patch: HelperPatch): Promise<Answer>
  /** null forgets it. */
  helperKey(key: string | null): Promise<Answer>
  /** origin: the server the window named in its question. Refused when it is not the one that is set. */
  helperAgree(origin: string): Promise<Answer>
  helperModels(): Promise<Answer>
  /** Answers at once; what comes of it shows in the state. */
  helperSend(text: string): Promise<Answer>
  helperStop(): Promise<Answer>
  /** A click on a card. */
  helperAnswer(card: number, yes: boolean): Promise<Answer>
  helperNew(): Promise<Answer>

  openLink(link: LinkId): Promise<Answer>
  openFolder(kind: FolderKind): Promise<Answer>
}

/** Versions of the licence texts the app shows. A new version asks again. */
export const LICENCES = { ltx: '2026-11-11', wangp: '2.0' } as const
export const H3_LICENCE = '2026-08-02'
