// What a model gets to see of the app's answers. Names of files and folders never leave main: they are taken out of the answers field by
// field, and out of the app's sentences by looking for them.
import type { CommandName, FacesView, ProjectView, ResultsView, StatusView } from '@shared/commands'
import type { AppState } from '@shared/types'
import { withoutLog } from '../engine/failure'
import { PICTURE_TYPES, VIDEO_TYPES } from '../sources'

/** Letters of one answer. A small model on a small context has to get along with it. */
export const MOST = 5000
const WORDS = 160
const LIST = 30

/** A drive, a server in the network, a folder from the root, or an address of a file. */
const PATH = /\b[A-Za-z]:[\\/]|\\|(^|[\s"'(])~?\/[^\s/]+\/|\b(file|upscaler-media):\/\//
/** The end of a name of a file. */
const ENDS = `\\.(?:${[...VIDEO_TYPES, ...PICTURE_TYPES, 'safetensors', 'gguf', 'bin', 'part', 'json', 'txt', 'log', 'py', 'wav', 'flac', 'mp3', 'exr', 'exe', 'dll'].join('|')})(?![\\p{L}\\p{N}])`
const FILE = new RegExp(`\\S${ENDS}`, 'iu')
const SECRET = 'The app gave a reason that names a file or folder of the person. The person can read it in the window.'

/** Every name and path the app knows now, with what stands in its place. The longest first, because one can be a part of another. */
function names(now: AppState): [string, string][] {
  const found = new Map<string, string>()
  const add = (text: string | null | undefined, instead: string): void => {
    if (text && text.length > 2 && !found.has(text)) found.set(text, instead)
  }
  const { source, job, results, settings, engine } = now
  const open = source?.info.kind === 'image' ? 'the open picture' : 'the open video'
  add(source?.info.path, open)
  add(source?.info.name, open)
  add(job?.sourceName, 'the file of the render')
  for (const r of results) {
    for (const f of r.files) for (const text of [f.path, f.name]) add(text, 'a result')
    add(r.name, 'a result')
    add(r.before.name, 'a file')
  }
  for (const photo of [...(source?.project.boxes.map((b) => b.photo) ?? []), ...(source?.project.taomate.photos.map((p) => p.photo) ?? []), ...now.known.map((k) => k.photo)]) add(photo?.name, 'a photo')
  for (const folder of [settings.outputDir, settings.engineDir, settings.ownWangp, settings.extraModels, engine.folder]) add(folder, 'a folder of the person')
  return [...found].sort(([a], [b]) => b.length - a.length)
}

const plain = (name: string): string => name.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

/** Takes names of files out of a text. */
export function withoutNames(text: string, now: AppState): string {
  let out = text
  for (const [name, instead] of names(now)) out = out.replace(new RegExp(plain(name), 'gi'), instead)
  return out
}

/** The engine names what it makes after the source, with more behind it, and what failed is in no list. */
function withoutMade(text: string, { source, job }: AppState): string {
  let out = text
  for (const name of [source?.info.name, job?.sourceName]) {
    const stem = name?.replace(/\.[^.]*$/, '') ?? ''
    // As _name in engine/upscaler/job.py and plain_name in work.py cut it.
    const starts = [[...stem.replace(/[<>:"/\\|?*\p{Cc}]+/gu, '_').trim()].slice(0, 80).join(''), stem.replace(/[^A-Za-z0-9]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 40)]
    for (const start of starts) if (start.length > 2) out = out.replace(new RegExp(`${plain(start)}[^"'\\n]{0,80}?${ENDS}`, 'giu'), 'a file of the render')
  }
  return out
}

/** What the app said about something that it did. Names in it are those of boxes. When a path is left in it, nothing of it is given on,
 *  because nobody knows where a path ends. */
function saidFor(text: string, now: AppState): string {
  const out = withoutNames(text, now)
  return PATH.test(out) ? SECRET : out.length > 600 ? `${out.slice(0, 600)}…` : out
}

/** A reason or a state. Lines of the log are cut off, and when a name of a file is left that nobody knows, nothing of it is given on. */
export function sentenceFor(text: string, now: AppState): string {
  const out = withoutMade(withoutNames(withoutLog(text), now), now)
  return FILE.test(out) ? SECRET : saidFor(out, now)
}

const short = (text: string): string => (text.length > WORDS ? `${text.slice(0, WORDS)}…` : text)

/** A list that is cut is followed by how many are missing. */
const some = <T>(name: string, list: readonly T[], most: number): Record<string, unknown> => ({ [name]: list.slice(0, most), ...(list.length > most && { [`more_${name}`]: list.length - most }) })

/** These change what the model knows in a way that its sentence does not tell. */
const WHOLE: readonly CommandName[] = ['show', 'undo', 'redo', 'cut', 'join']

function project(cmd: CommandName, v: ProjectView, now: AppState, letters: number): object {
  const say = (text: string): string => sentenceFor(text, now)
  const said = v.said && { said: saidFor(v.said, now) }
  // Only show says what is against a render: after a change models take it for a failure of what they just did.
  if (!WHOLE.includes(cmd)) return said || {}
  const told = { ...said, ...(cmd === 'show' && v.problem && { cannot_render: say(v.problem) }) }
  const { kind, width, height, frames, fps, seconds, hdr } = v.file
  const view = (most: number): object => ({
    ...told,
    file: { kind, width, height, ...(kind === 'video' && { frames, fps, seconds }), hdr },
    frame: v.frame,
    mode: v.mode,
    speed: v.speed,
    size: v.size,
    result: v.result,
    save: v.save,
    faithful: v.faithful,
    ...some('shots', v.shots, most),
    ...some('boxes', v.boxes.map(({ id, name, text, photo, shot, x, y, width: wide, trust, moves }) => ({ id, name: withoutNames(name, now), text: short(withoutNames(text, now)), photo, shot, x, y, width: wide, trust, moves })), most),
    skin: v.skin,
    taomate: { ...v.taomate, text: short(withoutNames(v.taomate.text, now)) },
    undo: v.undo,
    redo: v.redo
  })
  for (let most = LIST; ; most = Math.floor(most / 2)) {
    const made = view(most)
    if (most <= 1 || JSON.stringify(made).length <= letters) return made
  }
}

function status(v: StatusView, now: AppState): object {
  const say = (text: string | null): string | null => text && sentenceFor(text, now)
  const { engine: e, job } = v
  return {
    ...(v.said && { said: say(v.said) }),
    open: v.file && { kind: v.file.kind, looking_for_cuts: v.file.looking },
    engine: { status: e.status, problem: say(e.problem), models: e.models, busy: say(e.busy) },
    render_is_about_to_begin: v.starting,
    render: job && {
      state: job.state,
      stage: say(job.stage),
      detail: say(job.detail),
      percent: job.percent,
      seconds: Math.round(job.elapsed),
      seconds_left: job.left && Math.round(job.left),
      downloading: job.download !== null,
      error: say(job.error),
      note: say(job.note)
    }
  }
}

const results = (v: ResultsView): object =>
  some('results', v.results.map(({ created, mode, width, height, seconds, files, exists }, i) => ({ number: i + 1, created, mode, width, height, seconds, files: files.length, still_there: exists })), LIST)

/** The answer to a command, as the model reads it, in at most about so many letters. */
export function forModel(cmd: CommandName, value: unknown, now: AppState, letters = MOST): string {
  switch (cmd) {
    case 'status':
    case 'start':
    case 'stop':
      return JSON.stringify(status(value as StatusView, now))
    case 'results':
      return JSON.stringify(results(value as ResultsView))
    case 'faces': {
      const { frame, faces } = value as FacesView
      return JSON.stringify({ frame, ...some('faces', faces, LIST) })
    }
    default:
      return JSON.stringify(project(cmd, value as ProjectView, now, letters))
  }
}

export const refusalForModel = (message: string, now: AppState): string => JSON.stringify({ refused: sentenceFor(message, now) })
