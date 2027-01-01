// What a render will do and what it is doing, in words.
import { HDR_LONGEST, madeSize, MIN_SHOT, shotOfBox, taomateSize } from '@shared/geometry'
import { H3_LICENCE, LICENCES, type AppState, type EngineState, type Job, type MissingModel, type Mode, type Project, type Skin, type SourceInfo } from '@shared/types'
import { bytesText, countText, leftText, lengthText, sizeText, stem } from './format'
import { includedShots, shotList } from './shots'

export const MODE_NAMES: Record<Mode, string> = { upscale: 'Upscale', objects: 'Refine objects', hdr: 'HDR', taomate: 'TaoMate', skin: 'Real skin' }

/** Which choices count for a way of working. The others are hidden, as they would change nothing. */
export const usesSize = (mode: Mode): boolean => mode !== 'objects' && mode !== 'skin'
export const usesSpeed = (mode: Mode): boolean => mode === 'upscale'
export const usesFaithful = (mode: Mode): boolean => mode === 'upscale' || mode === 'objects'
export const usesBoxes = (mode: Mode): boolean => mode === 'upscale' || mode === 'objects'
/** Real skin can be switched on beside it. */
export const takesSkin = (mode: Mode): boolean => mode !== 'hdr' && mode !== 'skin'
/** Faces get Real skin with this render. */
export const withSkin = (p: Pick<Project, 'mode' | 'skin'>): boolean => p.mode === 'skin' || (takesSkin(p.mode) && p.skin.on && !noSkin(p.skin))
/** The sliders of Real skin leave nothing to do. */
export const noSkin = (s: Skin): boolean => s.sharp <= 0 && s.strength <= 0 && s.lines <= 0 && s.freckles <= 0 && s.shine <= 1
/** HDR takes the whole video and makes one file of it. */
export const usesShots = (mode: Mode): boolean => mode !== 'hdr'

/** Why HDR cannot be chosen for this file, or null. */
export function hdrProblem(info: Pick<SourceInfo, 'kind' | 'hdr'>): string | null {
  if (info.kind === 'image') return 'HDR is for videos only.'
  if (info.hdr) return 'This video is already HDR.'
  return null
}

/** Why TaoMate cannot be chosen for this file, or null. */
export function taomateProblem(info: Pick<SourceInfo, 'kind' | 'hdr'>): string | null {
  if (info.kind === 'image') return 'TaoMate is for videos only.'
  if (info.hdr) return 'TaoMate does not take HDR videos.'
  return null
}

/** Why Real skin by itself cannot be chosen for this file, or null. */
export const skinProblem = (info: Pick<SourceInfo, 'hdr'>): string | null => (info.hdr ? 'Real skin by itself does not take HDR videos.' : null)

/** The size a way of working makes of this file. */
export const sizeMade = (info: Pick<SourceInfo, 'width' | 'height'>, mode: Mode, size: Project['size']): { width: number; height: number } =>
  mode === 'taomate' ? taomateSize(info.width, info.height, size) : madeSize(info.width, info.height, size)

export const resultSize = (info: SourceInfo, project: Pick<Project, 'mode' | 'size'>): { width: number; height: number } =>
  usesSize(project.mode) ? sizeMade(info, project.mode, project.size) : { width: info.width, height: info.height }

/** What to know when the result has clearly fewer pixels than the file, or null. */
export function smallerNote(info: SourceInfo, project: Pick<Project, 'mode' | 'size'>): string | null {
  const made = resultSize(info, project)
  if (made.width * made.height > info.width * info.height * 0.95) return null
  return `This is smaller than your file (${sizeText(info)}).${project.mode === 'upscale' ? ' Refine objects keeps the size it has.' : ''}`
}

/** The boxes that will be rendered: those in shots that are not left out. */
export function boxesToDo(info: SourceInfo, project: Project): number {
  if (!usesBoxes(project.mode)) return 0
  const shots = shotList(project, info)
  return project.boxes.filter((b) => !project.skipped.includes(shots[shotOfBox(b, shots)]?.start ?? -1)).length
}

/** The photos TaoMate will get. As in the engine, one whose shot is gone counts for every shot. */
function photosToUse(info: SourceInfo, project: Project): number {
  const starts = shotList(project, info).map((s) => s.start)
  return project.taomate.photos.filter((p) => p.shot === null || !starts.includes(p.shot) || !project.skipped.includes(p.shot)).length
}

/** "2 shots, 1 box, 1920 x 1088" */
export function summary(info: SourceInfo, project: Project): string {
  if (!usesShots(project.mode)) return `The whole video, ${sizeText(resultSize(info, project))}`
  const boxes = boxesToDo(info, project)
  const parts = [info.kind === 'image' ? '1 picture' : countText(includedShots(project, info).length, 'shot')]
  if (usesBoxes(project.mode)) parts.push(boxes === 0 ? 'no boxes' : countText(boxes, 'box', 'boxes'))
  if (project.mode === 'taomate') {
    const photos = photosToUse(info, project)
    parts.push(photos === 0 ? 'no photos' : countText(photos, 'photo'))
  }
  if (project.mode !== 'skin' && withSkin(project)) parts.push('Real skin')
  parts.push(sizeText(resultSize(info, project)))
  return parts.join(', ')
}

export const isActive = (job: Pick<Job, 'state'> | null): boolean => job !== null && (job.state === 'starting' || job.state === 'running' || job.state === 'stopping')

export type StartCheck = { ok: true } | { ok: false; reason: string; fix: 'engine' | 'box' | null }

/** Whether Start can be pressed, and if not, what to do about it. */
export function startCheck(app: Pick<AppState, 'engine' | 'source' | 'job'>, project: Project | null): StartCheck {
  const no = (reason: string, fix: 'engine' | 'box' | null = null): StartCheck => ({ ok: false, reason, fix })
  if (!app.source || !project) return no('Open a video or a picture first.')
  if (app.engine.status === 'installing') return no('The engine is being installed. You can start when it is finished.', 'engine')
  if (app.engine.status === 'missing') return no('The engine is not set up yet.', 'engine')
  if (app.engine.status === 'broken') return no('The engine cannot be used right now.', 'engine')
  if (project.mode === 'taomate' && app.engine.taomateFits === false) return no('This WanGP has no TaoMate that fits this app. Let the app install its own on the Engine page, or choose Upscale.', 'engine')
  if (isActive(app.job)) return no('Another render is running. Wait for it to finish, or stop it.')
  if (app.source.looking) return no('The app is still looking for the cuts. This takes a moment.')
  if (usesShots(project.mode) && includedShots(project, app.source.info).length === 0) return no('Every shot is left out. Tick at least one of the shots under the picture.')
  if (project.mode === 'hdr') {
    const problem = hdrProblem(app.source.info)
    if (problem) return no(`${problem} Choose Upscale or Refine objects.`)
    const { frames, fps } = app.source.info
    if (frames < MIN_SHOT) return no(`HDR needs a video of at least ${MIN_SHOT} frames.`)
    if (frames > HDR_LONGEST) return no(`HDR takes videos of up to ${HDR_LONGEST} frames, ${lengthText(HDR_LONGEST / fps)} for this one. Shorten it in another program first.`)
  }
  if (project.mode === 'taomate') {
    const problem = taomateProblem(app.source.info)
    if (problem) return no(`${problem} Choose Upscale.`)
  }
  if (project.mode === 'skin') {
    const problem = skinProblem(app.source.info)
    if (problem) return no(`${problem} Choose Upscale and switch Real skin on there.`)
    if (noSkin(project.skin)) return no('Every slider of Real skin is at zero. Move one up first.')
  }
  if (project.mode === 'objects' && boxesToDo(app.source.info, project) === 0) {
    return project.boxes.length === 0 ? no('Add a box first. Only what is inside a box is changed.', 'box') : no('All boxes are in shots that are left out. Tick one of those shots, or add a box.', 'box')
  }
  return { ok: true }
}

/** The license the person still has to agree to before a render with this mode. Start asks for it in a dialog. */
export function licenceToAgree({ settings }: Pick<AppState, 'settings'>, mode: Mode): 'ltx' | 'h3' | null {
  if (mode === 'taomate') return settings.h3Licence?.version === H3_LICENCE ? null : 'h3'
  return mode === 'skin' || settings.licences.ltx === LICENCES.ltx ? null : 'ltx'
}

/** Bytes of the models that still have to be downloaded, or null when a size is not known. */
export function missingBytes(models: readonly MissingModel[]): number | null {
  if (models.length === 0 || models.some((m) => m.bytes === null)) return null
  return models.reduce((sum, m) => sum + (m.bytes ?? 0), 0)
}

/** What pressing Start downloads first, or null. */
export function downloadNote(engine: Pick<EngineState, 'models' | 'modelsMissing' | 'hdrMissing' | 'taomateMissing'>, mode: Mode): string | null {
  if (mode === 'skin') return null
  if (mode === 'taomate') {
    if (engine.taomateMissing === null) return 'The first render with TaoMate downloads its models, about 42 GB, unless they are on this PC already.'
    const bytes = missingBytes(engine.taomateMissing)
    return engine.taomateMissing.length === 0 ? null : `The models for TaoMate are downloaded first${bytes === null ? '' : `: ${bytesText(bytes)}`}, only this one time.`
  }
  const forHdr = mode === 'hdr' ? (engine.hdrMissing ?? []) : []
  if (engine.models === 'ready' && forHdr.length > 0) {
    const bytes = missingBytes(forHdr)
    return `The model for HDR is downloaded first${bytes === null ? '' : `: ${bytesText(bytes)}`}, only this one time.`
  }
  if (engine.models !== 'missing' && engine.models !== 'partial') return null
  const bytes = missingBytes([...engine.modelsMissing, ...forHdr])
  const size = bytes === null ? (engine.models === 'missing' ? 'about 43 GB' : null) : bytesText(bytes)
  return size ? `The models are downloaded first: ${size}, only this one time.` : 'The missing models are downloaded first, only this one time.'
}

export function jobTitle(job: Job): string {
  switch (job.state) {
    case 'starting':
      return job.stage || 'Starting the engine'
    case 'stopping':
      return 'Stopping'
    case 'done':
      return `Finished: ${stem(job.sourceName)}`
    case 'stopped':
      return 'Stopped'
    case 'error':
      return 'The render did not finish'
    default:
      return job.stage || 'Working'
  }
}

/** "Shot 1 of 2, part 1 of 3" */
export function jobPlace(job: Pick<Job, 'shot' | 'part'>): string {
  const parts: string[] = []
  if (job.shot && job.shot.of > 1) parts.push(`shot ${job.shot.n} of ${job.shot.of}`)
  if (job.part && job.part.of > 1) parts.push(`part ${job.part.n} of ${job.part.of}`)
  return sentence(parts.join(', '))
}

export const sentence = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1)

export const percent = (share: number): number => Math.min(100, Math.max(0, Math.floor(share * 100 + 1e-6)))

/** Nothing during a download, which has its own sizes. */
export function jobLeft(job: Pick<Job, 'state' | 'left' | 'download'>): string {
  if (job.state !== 'running' || (job.left === null && job.download)) return ''
  return job.left === null ? 'working out the time' : leftText(job.left)
}

/** The sentence under a render that ended without a result. */
export function endText(job: Pick<Job, 'state' | 'error'>): string {
  if (job.state === 'error') return job.error ?? 'Something went wrong. The log on the Engine page says more.'
  return 'Finished parts are kept. Starting again only renders the rest.'
}

/** Seconds of "stopping" after which the app offers to end the engine. */
export const END_AFTER = 6
