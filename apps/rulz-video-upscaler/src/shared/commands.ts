// Every command another program can give the app: the command line (src/cli) and the helper use the same ones. This list is the only
// place that says what there is: help, checks and the helper's tools are made from it. docs/commands.md describes the way they travel.
import { REPAINT, SKIN_MOST_SEED, SKINS } from './types'

export type Arg =
  | { type: 'text'; most: number; required?: boolean; help: string }
  | { type: 'number'; min: number; max: number; whole?: boolean; required?: boolean; help: string }
  | { type: 'switch'; required?: boolean; help: string }
  | { type: 'choice'; of: readonly string[]; required?: boolean; help: string }
  /** A file or folder on this PC. Only the command line may name one; it makes it a full path first. */
  | { type: 'path'; required?: boolean; help: string }

export interface CommandSpec {
  /** window: changes or reads the project, which the window owns, and each change is one step of Undo. main: everything else. */
  side: 'window' | 'main'
  help: string
  args: Record<string, Arg>
  /** The argument that may stand without its name, as in `open clip.mp4`. */
  first?: string
  /** What the helper may do with it. ask: only after the person pressed Yes. no: it does not know of it. */
  helper: 'yes' | 'ask' | 'no'
}

const FRAME: Arg = { type: 'number', min: 1, max: 1e9, whole: true, help: 'Frame, counted from 1 as in the window. Without it: the frame that is shown.' }
const SECOND: Arg = { type: 'number', min: 0, max: 1e7, help: 'The same in seconds from the start. Give a frame or a second, not both.' }
const BOX: Arg = { type: 'text', most: 60, required: true, help: 'The box: its id from show, such as b1, or its name.' }
const level = (help: string, max = 2): Arg => ({ type: 'number', min: 0, max, help })

const list = <T extends Record<string, CommandSpec>>(all: T): T => all

export const COMMANDS = list({
  status: { side: 'main', helper: 'yes', help: 'What the app is doing: the open file, the engine, the models and the render.', args: {} },
  open: {
    side: 'main', helper: 'no', first: 'path', help: 'Opens a video, a picture or a project file, and waits until its shots are found.',
    args: {
      path: { type: 'path', required: true, help: 'The file.' },
      replace: { type: 'switch', help: 'For a project file: also when the app has another setup for the same video. Undo brings that one back.' }
    }
  },
  close: { side: 'main', helper: 'no', help: 'Closes the open file. Its setup is kept.', args: {} },
  show: { side: 'window', helper: 'yes', help: 'The setup of the open file: settings, shots, boxes, Real skin and TaoMate.', args: {} },
  set: {
    side: 'window', helper: 'yes', help: 'Changes what is made of the file.',
    args: {
      mode: { type: 'choice', of: ['upscale', 'objects', 'hdr', 'taomate', 'skin'], help: 'upscale: bigger and sharper, boxes get a pass of their own. objects: only the boxes. hdr: an HDR video. taomate: draws the shots anew with MiniMax H3. skin: only Real skin, and the size stays as it is.' },
      speed: { type: 'choice', of: ['fast', 'full'], help: 'fast: fewer steps. full: more steps and slower.' },
      size: { type: 'choice', of: ['fullhd', '2k'], help: 'Size of the result.' },
      save: { type: 'choice', of: ['one', 'apart'], help: 'one: a single file. apart: every shot as its own file.' },
      faithful: { type: 'switch', help: 'Stay true to the clip: keeps the clip where the model drew something else.' }
    }
  },
  faces: {
    side: 'main', helper: 'yes', help: 'Looks for faces on one frame. Answers with their places, from left to right, in the percent that add-box takes.',
    args: { frame: FRAME, second: SECOND }
  },
  'add-box': {
    side: 'window', helper: 'yes', help: 'Puts a box around one thing in one shot. It is always 16:9. Places are percent of the picture: x 0 is left, y 0 is the top.',
    args: {
      x: { type: 'number', min: 0, max: 100, required: true, help: 'Middle of the box from the left, in percent of the width.' },
      y: { type: 'number', min: 0, max: 100, required: true, help: 'Middle of the box from the top, in percent of the height.' },
      width: { type: 'number', min: 5, max: 100, help: 'Width of the box in percent of the picture. 20 without it. For a face about 3 times its own width.' },
      frame: FRAME, second: SECOND,
      name: { type: 'text', most: 60, help: 'A name for the list.' },
      text: { type: 'text', most: 2000, help: 'What is in the box, in a few words.' },
      follow: { type: 'switch', help: 'The box goes with the face in it through the shot.' }
    }
  },
  box: {
    side: 'window', helper: 'yes', first: 'box', help: 'Changes a box. Only what is named changes.',
    args: {
      box: BOX,
      name: { type: 'text', most: 60, help: 'A new name.' },
      text: { type: 'text', most: 2000, help: 'What is in the box, in a few words.' },
      width: { type: 'number', min: 5, max: 100, help: 'Width in percent of the picture.' },
      trust: { type: 'number', min: 40, max: 100, help: 'How closely it keeps to the video, in percent.' },
      x: { type: 'number', min: 0, max: 100, help: 'New middle from the left, in percent. Needs y too.' },
      y: { type: 'number', min: 0, max: 100, help: 'New middle from the top, in percent. Needs x too.' },
      frame: FRAME, second: SECOND
    }
  },
  'box-photo': {
    side: 'main', helper: 'no', first: 'box', help: 'Gives a box a photo of what is in it.',
    args: { box: BOX, path: { type: 'path', required: true, help: 'A PNG, JPG, WEBP or BMP file.' } }
  },
  follow: {
    side: 'window', helper: 'yes', first: 'box', help: 'Lets a box go with the face in it through its shot.',
    args: { box: BOX, frame: FRAME, second: SECOND }
  },
  'remove-box': { side: 'window', helper: 'yes', first: 'box', help: 'Takes a box away.', args: { box: BOX } },
  shot: {
    side: 'window', helper: 'yes', first: 'number', help: 'Switches one shot on or off. One that is off is left as it is.',
    args: {
      number: { type: 'number', min: 1, max: 1e6, whole: true, required: true, help: 'The shot, counted from 1.' },
      on: { type: 'switch', required: true, help: 'Whether it is rendered.' }
    }
  },
  cut: { side: 'window', helper: 'yes', help: 'Cuts a shot in two. Both parts need at least 17 frames.', args: { frame: { ...FRAME, help: 'The first frame of the second part, counted from 1.' }, second: SECOND } },
  join: {
    side: 'window', helper: 'yes', first: 'number', help: 'Joins a shot with the one before it.',
    args: { number: { type: 'number', min: 2, max: 1e6, whole: true, required: true, help: 'The later of the two shots, counted from 1.' } }
  },
  skin: {
    side: 'window', helper: 'yes', help: 'Real skin: lays the scanned skin of a real person on the faces, after the render of the mode that is set. For Real skin and nothing else, set the mode to skin as well.',
    args: {
      on: { type: 'switch', help: 'Lay it on after the render.' },
      who: { type: 'choice', of: SKINS, help: 'Whose skin.' },
      sharp: level("The video's own skin crisper."), strength: level('How clearly the pores are seen.'), pores: level('How large they are; 1 is as scanned.'),
      lines: level('Lines.'), freckles: level('Freckles.'), shine: level('1 is as in the video, more is oily.'),
      seed: { type: 'number', min: 0, max: SKIN_MOST_SEED, whole: true, help: 'Another number lays freckles and pores elsewhere.' }
    }
  },
  taomate: {
    side: 'window', helper: 'yes', help: 'The words and the strength for TaoMate. They count only with the mode taomate.',
    args: {
      text: { type: 'text', most: 2000, help: 'What the video shows.' },
      repaint: { type: 'number', min: REPAINT.min * 100, max: REPAINT.max * 100, help: 'How much is drawn anew, in percent.' }
    }
  },
  undo: { side: 'window', helper: 'yes', help: 'Takes the last change back.', args: {} },
  redo: { side: 'window', helper: 'yes', help: 'Brings back what was undone.', args: {} },
  start: {
    side: 'main', helper: 'ask', help: 'Starts the render of the open file. It uses the graphics card.',
    args: {
      download: { type: 'switch', help: 'Also when models have to be downloaded first. Without it the command then only says how much that is.' },
      out: { type: 'path', help: 'A folder for this result, instead of the one in Settings.' }
    }
  },
  stop: { side: 'main', helper: 'ask', help: 'Stops the render. Finished parts are kept.', args: {} },
  results: {
    side: 'main', helper: 'yes', help: 'The newest results.',
    args: { most: { type: 'number', min: 1, max: 100, whole: true, help: 'How many. 10 without it.' } }
  },
  'save-project': {
    side: 'main', helper: 'no', first: 'path', help: 'Saves a copy of the setup as a .rulzupscale file.',
    args: { path: { type: 'path', required: true, help: 'The new file.' }, replace: { type: 'switch', help: 'Also over a file that is there.' } }
  },
  release: { side: 'main', helper: 'no', help: 'Takes the models out of the memory, so that other programs can use the graphics card. Refused while a render or an install runs.', args: {} },
  quit: { side: 'main', helper: 'no', help: 'Closes the app. Refused while a render or an install runs.', args: {} }
})

export type CommandName = keyof typeof COMMANDS
export const COMMAND_NAMES = Object.keys(COMMANDS) as CommandName[]
export const isCommand = (v: unknown): v is CommandName => typeof v === 'string' && Object.hasOwn(COMMANDS, v)

export type CommandArgs = Record<string, string | number | boolean>

/** One command, as it travels from the command line to the app and from main to the window. */
export interface Command {
  cmd: CommandName
  args: CommandArgs
  only?: Only
}

/** A command that carries this is refused when it does not hold any more. Whoever sends several that belong together needs it, because a
 *  person or another program can come between them. */
export interface Only {
  /** `turn` in the answer of `open`: that file is still the open one. */
  open?: number
  /** `stops` in the answer of `status`: nobody said stop since then. */
  stops?: number
}

/** Why a command was refused, for whoever has more files to render. Most refusals are about one file and have none.
 *  stopped: somebody stopped the render. app: no file can be rendered now, or somebody else works in the app. mode: the models or a license
 *  for this mode are missing. */
export type Why = 'stopped' | 'app' | 'mode'
export const WHYS: readonly Why[] = ['stopped', 'app', 'mode']

/** Checks the arguments of a command against its list. A sentence says what is wrong. Nothing is changed or filled in. */
export function checkArgs(cmd: CommandName, given: unknown): { ok: true; args: CommandArgs } | { ok: false; message: string } {
  const spec: CommandSpec = COMMANDS[cmd]
  const no = (message: string): { ok: false; message: string } => ({ ok: false, message })
  if (given === null || typeof given !== 'object' || Array.isArray(given)) return no(`${cmd} needs its values by name.`)
  const args: CommandArgs = {}
  for (const [name, value] of Object.entries(given)) {
    if (value === undefined || value === null) continue
    const arg = Object.hasOwn(spec.args, name) ? spec.args[name] : undefined
    if (!arg) return no(`${cmd} has no "${name}". It takes ${Object.keys(spec.args).join(', ') || 'nothing'}.`)
    if (arg.type === 'number') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value < arg.min || value > arg.max || (arg.whole && !Number.isInteger(value))) return no(`"${name}" of ${cmd} is a ${arg.whole ? 'whole ' : ''}number from ${arg.min} to ${arg.max}.`)
      args[name] = value
    } else if (arg.type === 'switch') {
      if (typeof value !== 'boolean') return no(`"${name}" of ${cmd} is on or off.`)
      args[name] = value
    } else {
      if (typeof value !== 'string') return no(`"${name}" of ${cmd} is a text.`)
      if (arg.type === 'choice' && !arg.of.includes(value)) return no(`"${name}" of ${cmd} is one of ${arg.of.join(', ')}.`)
      if (arg.type === 'text' && value.length > arg.most) return no(`"${name}" of ${cmd} has at most ${arg.most} letters.`)
      if (arg.type === 'path' && (value === '' || value.length > 32_000 || value.includes('\0'))) return no(`"${name}" of ${cmd} is not a path.`)
      args[name] = value
    }
  }
  const missing = Object.entries(spec.args).find(([name, arg]) => arg.required && args[name] === undefined)
  if (missing) return no(`${cmd} needs "${missing[0]}". ${missing[1].help}`)
  if (args.frame !== undefined && args.second !== undefined) return no('Give a frame or a second, not both.')
  return { ok: true, args }
}

/** The frame that `frame` or `second` names, counted from 0 as everywhere inside the app. null: neither was given. Main and the window both ask
 *  here, so that a second is the same frame for `faces` and for `add-box`. */
export function askedFrame({ frame, second }: CommandArgs, file: { kind: 'video' | 'image'; frames: number; fps: number }): { ok: true; frame: number | null } | { ok: false; message: string } {
  const no = (message: string): { ok: false; message: string } => ({ ok: false, message })
  const last = Math.max(file.frames, 1) - 1
  if (typeof frame === 'number') {
    if (frame - 1 <= last) return { ok: true, frame: frame - 1 }
    return no(file.kind === 'image' ? 'A picture has only one frame.' : `There is no frame ${frame}. The video has ${file.frames} frames.`)
  }
  if (typeof second !== 'number') return { ok: true, frame: null }
  if (file.kind === 'image' || !(file.fps > 0)) return second === 0 ? { ok: true, frame: 0 } : no('A picture has only one frame.')
  // The window shows hundredths and cuts off the rest, so the time it shows for a frame is a little before the frame.
  const at = Math.floor(second * file.fps + Math.min(0.01 * file.fps, 0.5) + 1e-6)
  if (at > last && second > file.frames / file.fps + 0.01) return no(`The video ends at second ${(file.frames / file.fps).toFixed(2)}.`)
  return { ok: true, frame: Math.min(at, last) }
}

// ---------- what the commands answer ----------

export interface ShotView { number: number; from: number; to: number; seconds: number; on: boolean }
export interface BoxView {
  id: string
  name: string
  text: string
  photo: boolean
  /** Its shot, counted from 1. */
  shot: number
  /** In percent of the picture, at the start of its shot. */
  x: number
  y: number
  width: number
  trust: number
  /** still: one place. glides: between places set by hand or found on a face. */
  moves: 'still' | 'glides'
  places: number
}

/** Answer of `show`, `open`, and of every command that changes the project (`said`: one sentence about what happened). */
export interface ProjectView {
  said?: string
  /** Only from `open`: the number of this opening, for `only`. */
  turn?: number
  file: { name: string; kind: 'video' | 'image'; width: number; height: number; frames: number; fps: number; seconds: number; hdr: boolean }
  /** The frame that is shown, counted from 1. */
  frame: number
  mode: string
  speed: string
  size: string
  /** The size the result gets. */
  result: { width: number; height: number }
  save: string
  faithful: boolean
  shots: ShotView[]
  boxes: BoxView[]
  skin: Record<string, string | number | boolean>
  taomate: { text: string; repaint: number; photos: number }
  /** Why a render could not start now, or null. */
  problem: string | null
  undo: boolean
  redo: boolean
  /** The number of the change that `undo` takes back now, or null. Every change has another number, and the next one has the next. */
  step?: number | null
}

export interface JobView {
  id: string
  file: string
  state: string
  stage: string
  detail: string
  /** 0 to 100. */
  percent: number
  elapsed: number
  left: number | null
  download: { name: string; done: number; total: number | null } | null
  error: string | null
  note: string | null
  /** The files of a render that is done. */
  files: string[]
}

/** Answer of `status`, `close`, `start`, `stop` and `quit`. */
export interface StatusView {
  said?: string
  /** How often `stop` came since the app was started, for `only`. */
  stops: number
  /** A `start` is under way and its render has not begun yet: the app may be looking for the models, which takes minutes. */
  starting: boolean
  version: string
  file: { name: string; path: string; kind: 'video' | 'image'; looking: boolean } | null
  engine: { status: string; problem: string | null; models: string; busy: string | null }
  job: JobView | null
}

/** Answer of `save-project`. `missing`: photos that are not there any more, `noted`: photos whose notes could not be taken out. */
export interface SavedView { said: string; path: string; photos: number; noted: string[]; missing: string[] }

/** Places in percent, as `add-box` takes them. `width`: a good width for a box around this face. */
export interface FacesView { frame: number; faces: { number: number; x: number; y: number; width: number }[] }

/** `files`: all that were made. `gone`: those of them that are not there any more. `exists`: none is gone. */
export interface ResultsView { results: { name: string; created: string; mode: string; width: number; height: number; seconds: number; files: string[]; exists: boolean; gone: string[] }[] }
