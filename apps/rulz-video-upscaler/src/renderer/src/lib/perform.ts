// Commands from outside the window (docs/commands.md): what each one makes of the project, and the sentence about what really happened.
// Nothing in here changes the window. Store.perform takes the new project over as one step of Undo.
import { centreAt, keyFrames, MAX_BOXES, shotOfBox, type Shot } from '@shared/geometry'
import { askedFrame, COMMANDS, type BoxView, type CommandArgs, type CommandName, type ProjectView } from '@shared/commands'
import type { AppState, Box, Mode, Project, Skin, SourceInfo } from '@shared/types'
import { addBox, boxOf, FULL, keysIn, NEW_SIZE, patchBox, placeBox, removeBox } from './boxes'
import { countText } from './format'
import { hdrProblem, licenceToAgree, noSkin, resultSize, skinProblem, startCheck, takesSkin, taomateProblem, usesBoxes, usesFaithful, usesShots, usesSize, usesSpeed } from './jobtext'
import { cutAt, isIncluded, joinWithBefore, shotAt, shotList, toggleShot, type Edit } from './shots'
import { clampBox, shownMiddle } from './stage'

/** Why a command is not carried out, as a sentence for whoever sent it. */
export class Refused extends Error {}

/** What a command starts from. */
export interface Scene {
  app: AppState
  project: Project
  info: SourceInfo
  /** The frame that is shown. */
  frame: number
}

export interface Step {
  /** The same object as before when nothing changed. */
  project: Project
  said: string
  /** The box to choose, as a person would have. */
  box?: string
  /** The frame to go to. */
  frame?: number
}

const tenth = (n: number): number => Math.round(n * 10) / 10
const hundredth = (n: number): number => Math.round(n * 100) / 100
const both = (parts: string[]): string => (parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts.at(-1)}` : (parts[0] ?? ''))
const text = (...parts: (string | false | undefined)[]): string => parts.filter(Boolean).join(' ')
const onOff = (on: boolean): string => (on ? 'on' : 'off')
const LICENCE_FIRST = {
  ltx: 'The license of the LTX models is not agreed to yet. Only the person can do that, in the window: press Start there.',
  h3: 'The license of MiniMax H3 is not agreed to yet. Only the person can do that, in the window: press Start there with TaoMate chosen.'
}
const LOOKING = 'The app is still looking for the cuts. This takes a moment.'

const called = (box: Box): string => (box.name.trim() ? `${box.name.trim()} (${box.id})` : box.id)

/** A box by its id, or else by its name. */
export function findBox(project: Project, info: SourceInfo, wanted: string): Box {
  const { boxes } = project
  const key = wanted.trim().toLowerCase()
  const found = boxes.find((b) => b.id.toLowerCase() === key)
  if (found) return found
  const named = boxes.filter((b) => key !== '' && b.name.trim().toLowerCase() === key)
  if (named.length === 1) return named[0] as Box
  const some = (list: Box[], say: (b: Box) => string): string => (list.length > 10 ? `${list.slice(0, 10).map(say).join(', ')} and ${list.length - 10} more` : both(list.map(say)))
  if (named.length > 1) {
    const shots = shotList(project, info)
    throw new Refused(`${named.length} boxes are called "${wanted.trim()}": ${some(named, (b) => `${b.id} in shot ${shotOfBox(b, shots) + 1}`)}. Name the one you mean by its id.`)
  }
  throw new Refused(boxes.length === 0 ? `There is no box "${wanted}". This file has no boxes yet.` : `There is no box "${wanted}". ${boxes.length === 1 ? 'The only one is' : 'The boxes are'} ${some(boxes, called)}.`)
}

/** The frame a command names, counted from 0. null: it names none. */
function named(args: CommandArgs, info: SourceInfo): number | null {
  const asked = askedFrame(args, info)
  if (!asked.ok) throw new Refused(asked.message)
  return asked.frame
}

const needsBoxes = ({ project }: Scene): void => {
  if (!usesBoxes(project.mode)) throw new Refused('Boxes count only with the modes upscale and objects. Set one of them first.')
}

/** Nothing to do is a mistake of whoever wrote the command, and the sentence says what there is. */
function mustName(cmd: CommandName, args: CommandArgs, but: string[] = []): void {
  const all = Object.keys(COMMANDS[cmd].args).filter((name) => !but.includes(name))
  if (!all.some((name) => args[name] !== undefined)) throw new Refused(`Say what ${cmd} has to change: ${all.slice(0, -1).join(', ')} or ${all.at(-1)}.`)
}

const pixels = (info: SourceInfo, args: CommandArgs): [number, number] => [((args.x as number) / 100) * info.width, ((args.y as number) / 100) * info.height]

const percentOf = (info: SourceInfo, [x, y]: [number, number], round = hundredth): [number, number] => [round((x / info.width) * 100), round((y / info.height) * 100)]

/** Where the whole box did not fit at the place that was asked for. */
function movedText(info: SourceInfo, asked: [number, number], size: number): string {
  const [x, y] = shownMiddle(info, asked, size)
  if (Math.abs(x - asked[0]) <= 1.5 && Math.abs(y - asked[1]) <= 1.5) return ''
  const [px, py] = percentOf(info, [x, y], tenth)
  return `Its middle is at x ${px}, y ${py}, so that all of it is in the picture.`
}

const widthText = (asked: number, size: number): string => (size * 100 < asked - 0.1 ? `It is ${tenth(size * 100)} percent wide, the most that fits in this picture.` : '')

/** The shot of a box and the frame in it that a command means. Without one it is the frame that is shown, when that is in the shot. */
function placeIn(scene: Scene, box: Box, args: CommandArgs): { shot: Shot; frame: number } {
  const { project, info } = scene
  const shots = shotList(project, info)
  const index = shotOfBox(box, shots)
  const shot = shots[index] as Shot
  const inside = (f: number): boolean => f >= shot.start && f < shot.end
  const asked = named(args, info)
  if (asked !== null && !inside(asked)) throw new Refused(`Frame ${asked + 1} is not in shot ${index + 1}, where ${called(box)} is. This shot goes from frame ${shot.start + 1} to ${shot.end}.`)
  return { shot, frame: asked ?? (inside(scene.frame) ? scene.frame : (keyFrames(box)[0] ?? shot.start)) }
}

/** What `follow` starts from. Main would say the same about a picture, but only after the box was chosen and the video stopped. */
export function followFrom(scene: Scene, args: CommandArgs): { box: Box; frame: number } {
  needsBoxes(scene)
  const box = findBox(scene.project, scene.info, args.box as string)
  const why = followProblem(scene)
  if (why) throw new Refused(why)
  return { box, frame: placeIn(scene, box, args).frame }
}

export const followProblem = ({ app, info }: Pick<Scene, 'app' | 'info'>): string | null => (info.kind === 'image' ? 'A picture does not move.' : app.source?.looking ? LOOKING : null)

// ---------- one function for each command ----------

type Choice = 'mode' | 'speed' | 'size' | 'how' | 'faithful'

function set({ project, info }: Scene, args: CommandArgs): Step {
  mustName('set', args)
  const mode = (args.mode ?? project.mode) as Mode
  const problem = args.mode === undefined ? null : mode === 'hdr' ? hdrProblem(info) : mode === 'taomate' ? taomateProblem(info) : mode === 'skin' ? skinProblem(info) : null
  if (problem) throw new Refused(problem)
  if (args.save === 'apart' && info.kind === 'image') throw new Refused('A picture has no shots, so it is always saved as one file.')
  const given: Partial<Record<Choice, unknown>> = { mode: args.mode, speed: args.speed, size: args.size, how: args.save, faithful: args.faithful }
  const changed = (Object.keys(given) as Choice[]).filter((key) => given[key] !== undefined && given[key] !== project[key])
  const words = { mode: 'mode', speed: 'speed', size: 'size', how: 'save', faithful: 'faithful' }
  const said = changed.length === 0 ? 'Nothing changed: it was set like that already.' : `Changed: ${both(changed.map((key) => `${words[key]} is ${key === 'faithful' ? onOff(args.faithful as boolean) : String(given[key])}`))}.`
  return {
    project: changed.length === 0 ? project : { ...project, ...Object.fromEntries(changed.map((key) => [key, given[key]])) },
    said: text(
      said,
      args.speed !== undefined && !usesSpeed(mode) && 'The speed counts only with the mode upscale.',
      args.size !== undefined && !usesSize(mode) && `The size does not count with the mode ${mode}: the file keeps the size it has.`,
      args.faithful !== undefined && !usesFaithful(mode) && 'Faithful counts only with the modes upscale and objects.',
      args.save === 'apart' && !usesShots(mode) && 'HDR always makes one file of the whole video.'
    )
  }
}

function add(scene: Scene, args: CommandArgs): Step {
  const { project, info } = scene
  needsBoxes(scene)
  if (project.boxes.length >= MAX_BOXES) throw new Refused(FULL)
  const frame = named(args, info) ?? scene.frame
  const width = (args.width as number | undefined) ?? NEW_SIZE * 100
  const size = clampBox(width / 100, info)
  const centre = pixels(info, args)
  const made = addBox(project, info, frame, centre, size)
  const name = ((args.name as string | undefined) ?? '').trim()
  const words = args.text as string | undefined
  const next = patchBox(made.project, made.id, { ...(name && { name }), ...(words !== undefined && { text: words }) })
  const shots = shotList(project, info)
  const index = shotAt(shots, frame)
  return {
    project: next, box: made.id, frame,
    said: text(
      `${called(boxOf(next, made.id) as Box)} was added${info.kind === 'image' ? '' : ` in shot ${index + 1} on frame ${frame + 1}`}.`,
      args.width !== undefined && widthText(width, size), movedText(info, centre, size),
      !isIncluded(project, shots[index] as Shot) && 'This shot is left out, so the box is not rendered.'
    )
  }
}

function box(scene: Scene, args: CommandArgs): Step {
  const { project, info } = scene
  needsBoxes(scene)
  const old = findBox(project, info, args.box as string)
  mustName('box', args, ['box', 'frame', 'second'])
  if ((args.x === undefined) !== (args.y === undefined)) throw new Refused('A new place needs both x and y.')
  const moves = args.x !== undefined
  if (!moves && (args.frame !== undefined || args.second !== undefined)) throw new Refused('A frame or a second counts only together with x and y.')
  const { shot, frame } = placeIn(scene, old, args)
  const size = args.width === undefined ? old.size : clampBox((args.width as number) / 100, info)
  const wanted = {
    ...(args.name !== undefined && { name: args.name as string }), ...(args.text !== undefined && { text: args.text as string }),
    ...(args.trust !== undefined && { trust: hundredth((args.trust as number) / 100) }), size
  }
  let next = patchBox(project, old.id, wanted)
  const centre = moves ? pixels(info, args) : null
  if (centre) next = placeBox(next, info, old.id, frame, centre, shot)
  const now = boxOf(next, old.id) as Box
  const [x, y] = percentOf(info, shownMiddle(info, centreAt(now, frame, shot), size), tenth)
  const changed = [
    now.name !== old.name && (now.name.trim() ? `it is called ${now.name.trim()}` : 'it has no name'),
    now.text !== old.text && (now.text.trim() ? 'it has new words' : 'it has no words'),
    now.size !== old.size && `it is ${tenth(size * 100)} percent wide`,
    now.trust !== old.trust && `it keeps ${Math.round(now.trust * 100)} percent to the video`,
    JSON.stringify(now.keys) !== JSON.stringify(old.keys) && `its middle is at x ${x}, y ${y}${now.moves ? ` on frame ${frame + 1}` : ''}`
  ].filter((part) => part !== false)
  return {
    project: changed.length === 0 ? project : next, box: old.id, ...(moves && { frame }),
    said: text(
      changed.length === 0 ? `Nothing changed: ${called(old)} was like that already.` : `Changed ${called(old)}: ${both(changed)}.`,
      args.width !== undefined && widthText(args.width as number, size), centre !== null && movedText(info, centre, size) && 'It cannot get closer to that place: all of it stays in the picture.'
    )
  }
}

/** From main, after it kept the photo. */
function photo(scene: Scene, args: CommandArgs): Step {
  needsBoxes(scene)
  const { project, info } = scene
  const { id, name, url } = args
  const old = findBox(project, info, args.box as string)
  if (typeof id !== 'string' || typeof name !== 'string' || typeof url !== 'string') throw new Refused('This photo is not in the app.')
  const same = old.photo?.id === id
  return { project: same ? project : patchBox(project, old.id, { photo: { id, name, url } }), box: old.id, said: same ? `Nothing changed: ${called(old)} has this photo already.` : `${called(old)} has the photo ${name} now.` }
}

function remove(scene: Scene, args: CommandArgs): Step {
  needsBoxes(scene)
  const old = findBox(scene.project, scene.info, args.box as string)
  const project = removeBox(scene.project, old.id)
  return { project, said: `${called(old)} was removed. ${project.boxes.length === 0 ? 'There are no boxes left.' : `There ${project.boxes.length === 1 ? 'is' : 'are'} ${countText(project.boxes.length, 'box', 'boxes')} left.`}` }
}

/** The index of a shot that is counted from 1. */
function shotNumber({ project, info }: Scene, number: number): number {
  const { length } = shotList(project, info)
  if (number > length) throw new Refused(`There is no shot ${number}. ${info.kind === 'image' ? 'A picture has only one.' : length === 1 ? 'The video has only one.' : `The video has ${length}.`}`)
  return number - 1
}

function shot(scene: Scene, args: CommandArgs): Step {
  const { project, info, app } = scene
  const number = args.number as number
  const shots = shotList(project, info)
  const one = shots[shotNumber(scene, number)] as Shot
  const was = isIncluded(project, one)
  const said = (on: boolean): string => (on ? 'is rendered' : 'is left out')
  if (!usesShots(project.mode)) throw new Refused('HDR always takes the whole video, so its shots cannot be switched on or off.')
  // The window shows no tick either when there is only one.
  if (shots.length === 1 && !args.on) throw new Refused(app.source?.looking ? LOOKING : 'This is the only shot, so it cannot be left out.')
  if (was === args.on) return { project, said: `Nothing changed: shot ${number} ${said(was)} already.` }
  const next = toggleShot(project, one.start)
  return { project: next, said: text(`Shot ${number} ${said(!was)} now.`, next.skipped.length === shots.length && 'Every shot is left out now.') }
}

/** Cutting and joining, as the two buttons under the picture do it. */
function shotsEdit(scene: Scene, change: () => Edit): Project {
  if (scene.info.kind === 'image') throw new Refused('A picture has no shots to cut or to join.')
  if (scene.app.source?.looking) throw new Refused(LOOKING)
  const edit = change()
  if (!edit.ok) throw new Refused(edit.message)
  return edit.project
}

const thereAre = (scene: Scene, project: Project): string => {
  const { length } = shotList(project, scene.info)
  return `There ${length === 1 ? 'is' : 'are'} ${countText(length, 'shot')} now.`
}

function cut(scene: Scene, args: CommandArgs): Step {
  const { info, project } = scene
  const frame = named(args, info) ?? scene.frame
  const next = shotsEdit(scene, () => cutAt(project, info.frames, frame))
  return { project: next, frame, said: `Frame ${frame + 1} is the first one of shot ${shotAt(shotList(next, info), frame) + 1}. ${thereAre(scene, next)}` }
}

function join(scene: Scene, args: CommandArgs): Step {
  const number = args.number as number
  const next = shotsEdit(scene, () => joinWithBefore(scene.project, shotNumber(scene, number)))
  return { project: next, frame: shotList(scene.project, scene.info)[number - 1]?.start, said: `Shot ${number} is part of shot ${number - 1} now. ${thereAre(scene, next)}` }
}

function skin({ project }: Scene, args: CommandArgs): Step {
  mustName('skin', args)
  const old = project.skin
  const given = Object.entries(args).map(([key, value]) => [key, typeof value === 'number' ? hundredth(value) : value] as const)
  const changed = given.filter(([key, value]) => old[key as keyof Skin] !== value)
  const next: Skin = { ...old, ...Object.fromEntries(given) }
  const { mode } = project
  const open = next.on || mode === 'skin'
  return {
    project: changed.length === 0 ? project : { ...project, skin: next },
    said: text(
      changed.length === 0 ? 'Nothing changed: Real skin was set like that already.' : `Real skin was changed: ${both(changed.map(([key, value]) => (key === 'on' ? `it is ${onOff(next.on)}` : `${key} is ${value}`)))}.`,
      mode === 'hdr' && 'It does not count with the mode hdr.',
      mode === 'skin' && args.on === false && 'With the mode skin it is laid on all the same.',
      takesSkin(mode) && !next.on && args.on === undefined && 'It is off.',
      mode !== 'hdr' && open && noSkin(next) && 'Every slider is at zero, so the faces stay as they are.'
    )
  }
}

function taomate({ project }: Scene, args: CommandArgs): Step {
  mustName('taomate', args)
  const old = project.taomate
  const next = { ...old, ...(args.text !== undefined && { text: args.text as string }), ...(args.repaint !== undefined && { repaint: hundredth((args.repaint as number) / 100) }) }
  const changed = [next.text !== old.text && (next.text.trim() ? 'it has new words' : 'it has no words'), next.repaint !== old.repaint && `it draws ${Math.round(next.repaint * 100)} percent anew`].filter((part) => part !== false)
  return {
    project: changed.length === 0 ? project : { ...project, taomate: next },
    said: text(changed.length === 0 ? 'Nothing changed: TaoMate was set like that already.' : `TaoMate was changed: ${both(changed)}.`, project.mode !== 'taomate' && 'This counts only with the mode taomate.')
  }
}

/** The commands that are one change of the project. `show`, `undo`, `redo` and `follow` are left to the store. */
export const STEPS: Partial<Record<CommandName, (scene: Scene, args: CommandArgs) => Step>> = { set, 'add-box': add, box, 'box-photo': photo, 'remove-box': remove, shot, cut, join, skin, taomate }

// ---------- what they answer ----------

function boxView(info: SourceInfo, box: Box, shots: readonly Shot[]): BoxView {
  const index = shotOfBox(box, shots)
  const shot = shots[index] as Shot
  const [x, y] = percentOf(info, shownMiddle(info, centreAt(box, shot.start, shot), box.size))
  const places = box.moves ? Math.max(keysIn(box, shot).length, 1) : 1
  return { id: box.id, name: box.name, text: box.text, photo: box.photo !== null, shot: index + 1, x, y, width: tenth(box.size * 100), trust: Math.round(box.trust * 100), moves: places > 1 ? 'glides' : 'still', places }
}

export function viewOf({ app, project, info, frame }: Scene, undo: boolean, redo: boolean, step?: number | null): ProjectView {
  const shots = shotList(project, info)
  const check = startCheck(app, project)
  // The window asks for it when Start is pressed. Whoever sends commands has to hear of it before.
  const licence = licenceToAgree(app, project.mode)
  const { width, height } = resultSize(info, project)
  const seconds = (frames: number): number => (info.kind === 'video' && info.fps > 0 ? hundredth(frames / info.fps) : 0)
  return {
    file: { name: info.name, kind: info.kind, width: info.width, height: info.height, frames: info.frames, fps: info.fps, seconds: hundredth(info.seconds), hdr: info.hdr },
    frame: frame + 1, mode: project.mode, speed: project.speed, size: project.size, result: { width, height }, save: project.how, faithful: project.faithful,
    shots: shots.map((s, i) => ({ number: i + 1, from: s.start + 1, to: s.end, seconds: seconds(s.end - s.start), on: !usesShots(project.mode) || shots.length === 1 || isIncluded(project, s) })),
    boxes: project.boxes.map((b) => boxView(info, b, shots)),
    skin: { ...project.skin },
    taomate: { text: project.taomate.text, repaint: Math.round(project.taomate.repaint * 100), photos: project.taomate.photos.length },
    problem: !check.ok ? check.reason : licence ? LICENCE_FIRST[licence] : null, undo, redo, step
  }
}
