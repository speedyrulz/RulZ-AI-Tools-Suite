// What a render will do and what it is doing, in words.
import { madeSize, shotOfBox } from '@shared/geometry'
import type { AppState, EngineState, Job, Mode, Project, SourceInfo } from '@shared/types'
import { bytesText, countText, leftText, sizeText, stem } from './format'
import { includedShots, shotList } from './shots'

export const MODE_NAMES: Record<Mode, string> = { upscale: 'Upscale', objects: 'Refine objects', hdr: 'HDR' }

/** Which choices count for a way of working. The others are hidden, as they would change nothing. */
export const usesSize = (mode: Mode): boolean => mode !== 'objects'
export const usesSpeed = (mode: Mode): boolean => mode === 'upscale'
export const usesBoxes = (mode: Mode): boolean => mode !== 'hdr'

/** Why HDR cannot be chosen for this file, or null. */
export function hdrProblem(info: Pick<SourceInfo, 'kind' | 'hdr'>): string | null {
  if (info.kind === 'image') return 'HDR is for videos only.'
  if (info.hdr) return 'This video is already HDR.'
  return null
}

export const resultSize = (info: SourceInfo, project: Pick<Project, 'mode' | 'size'>): { width: number; height: number } =>
  usesSize(project.mode) ? madeSize(info.width, info.height, project.size) : { width: info.width, height: info.height }

/** The boxes that will be rendered: those in shots that are not left out. */
export function boxesToDo(info: SourceInfo, project: Project): number {
  if (!usesBoxes(project.mode)) return 0
  const shots = shotList(project, info)
  return project.boxes.filter((b) => !project.skipped.includes(shots[shotOfBox(b, shots)]?.start ?? -1)).length
}

/** "2 shots, 1 box, 1920 x 1088" */
export function summary(info: SourceInfo, project: Project): string {
  const boxes = boxesToDo(info, project)
  const parts = [info.kind === 'image' ? '1 picture' : countText(includedShots(project, info).length, 'shot')]
  if (usesBoxes(project.mode)) parts.push(boxes === 0 ? 'no boxes' : countText(boxes, 'box', 'boxes'))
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
  if (isActive(app.job)) return no('Another render is running. Wait for it to finish, or stop it.')
  if (app.source.looking) return no('The app is still looking for the cuts. This takes a moment.')
  if (includedShots(project, app.source.info).length === 0) return no('Every shot is left out. Tick at least one of the shots under the picture.')
  if (project.mode === 'hdr') {
    const problem = hdrProblem(app.source.info)
    if (problem) return no(`${problem} Choose Upscale or Refine objects.`)
  }
  if (project.mode === 'objects' && boxesToDo(app.source.info, project) === 0) {
    return project.boxes.length === 0 ? no('Add a box first. Only what is inside a box is changed.', 'box') : no('All boxes are in shots that are left out. Tick one of those shots, or add a box.', 'box')
  }
  return { ok: true }
}

/** Bytes of the models that still have to be downloaded, or null when a size is not known. */
export function missingBytes(engine: Pick<EngineState, 'modelsMissing'>): number | null {
  if (engine.modelsMissing.length === 0 || engine.modelsMissing.some((m) => m.bytes === null)) return null
  return engine.modelsMissing.reduce((sum, m) => sum + (m.bytes ?? 0), 0)
}

/** What pressing Start downloads first, or null. */
export function downloadNote(engine: Pick<EngineState, 'models' | 'modelsMissing'>): string | null {
  if (engine.models !== 'missing' && engine.models !== 'partial') return null
  const bytes = missingBytes(engine)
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
