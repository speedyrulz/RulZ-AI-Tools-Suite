// The answers as text. Paths stand alone on their line, so that another program can take them.
import type { BoxView, CommandName, FacesView, JobView, ProjectView, ResultsView, StatusView } from '@shared/commands'

const round = (n: number): string => String(Math.round(n * 100) / 100)

/** Names come from files of others: nothing in them may steer the terminal. */
export const plain = (text: string): string => text.replace(/[\u0000-\u0008\u000b-\u001f\u007f-\u009f]/g, ' ')

/** One line of JSON in plain ASCII: then no code page of a console or a pipe can spoil a letter. */
export const jsonLine = (value: unknown): string => JSON.stringify(value).replace(/[\u007f-\uffff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, '0')}`)

export function duration(seconds: number): string {
  const s = Math.round(seconds)
  if (s < 60) return `${s} s`
  const min = Math.round(s / 60)
  return min < 60 ? `${min} min` : `${Math.floor(min / 60)} h ${min % 60} min`
}

const gb = (bytes: number): string => (bytes < 1e9 ? `${Math.round(bytes / 1e6)} MB` : `${(bytes / 1e9).toFixed(1)} GB`)

const ENDED: Record<string, string> = { done: 'finished', stopped: 'stopped', error: 'failed' }
export const isOver = (job: JobView): boolean => Object.hasOwn(ENDED, job.state)

/** Where a render is, on one line. */
export function jobLine(job: JobView): string {
  if (isOver(job)) return `${job.file}: ${ENDED[job.state]}${job.elapsed > 0 ? ` after ${duration(job.elapsed)}` : ''}`
  const { download: d } = job
  const parts = [`${Math.floor(job.percent)} %`, job.state === 'stopping' ? 'Stopping' : job.stage]
  if (d) parts.push(`downloading ${d.name}, ${gb(d.done)}${d.total === null ? '' : ` of ${gb(d.total)}`}`)
  if (job.left !== null) parts.push(`about ${duration(job.left)} left`)
  return `${job.file}: ${parts.filter(Boolean).join(', ')}`
}

const boxLine = (b: BoxView): string =>
  `  ${b.id}  ${b.name}: shot ${b.shot}, x ${round(b.x)}, y ${round(b.y)}, width ${round(b.width)}, trust ${round(b.trust)}${b.moves === 'glides' ? `, moves over ${b.places} places` : ''}${b.photo ? ', with a photo' : ''}${b.text ? `, "${b.text}"` : ''}`

const boxLines = (v: ProjectView): string[] => (v.boxes.length === 0 ? ['Boxes: none'] : ['Boxes:', ...v.boxes.map(boxLine)])

function project(v: ProjectView): string[] {
  const { file, result, skin, taomate } = v
  const onOff = (on: unknown): string => (on ? 'on' : 'off')
  const skinValues = Object.entries(skin).filter(([name]) => name !== 'on').map(([name, value]) => `${name} ${typeof value === 'number' ? round(value) : value}`)
  return [
    `${file.name}: ${file.width} x ${file.height}${file.kind === 'video' ? `, ${file.frames} frames, ${round(file.fps)} per second, ${round(file.seconds)} s` : ''}${file.hdr ? ', HDR' : ''}`,
    ...(file.kind === 'video' ? [`Shown: frame ${v.frame}`] : []),
    `Settings: mode ${v.mode}, speed ${v.speed}, size ${v.size}, save ${v.save}, faithful ${onOff(v.faithful)}`,
    `Result: ${result.width} x ${result.height}`,
    `Real skin: ${onOff(skin.on)}${skinValues.length > 0 ? `, ${skinValues.join(', ')}` : ''}`,
    ...(v.mode === 'taomate' ? [`TaoMate: repaint ${round(taomate.repaint)}, ${taomate.photos} photos, text "${taomate.text}"`] : []),
    ...(file.kind === 'video' ? ['Shots:', ...v.shots.map((s) => `  ${s.number}  frames ${s.from} to ${s.to}, ${round(s.seconds)} s, ${onOff(s.on)}`)] : []),
    ...boxLines(v),
    v.problem === null ? 'Ready to start.' : `Cannot start yet: ${v.problem}`
  ]
}

function status(v: StatusView): string[] {
  const { engine, file, job } = v
  return [
    `RulZ Video Upscaler ${v.version}`,
    `File: ${file ? `${file.path}${file.looking ? ' (still looking for its shots)' : ''}` : 'none is open'}`,
    `Engine: ${engine.status}${engine.busy ? `, busy: ${engine.busy}` : ''}${engine.problem ? `. ${engine.problem}` : ''}`,
    `Models: ${engine.models}`,
    `Render: ${v.starting ? 'about to begin' : job ? jobLine(job) : 'none'}`,
    ...(job?.error ? [job.error] : []),
    ...(job?.files ?? [])
  ]
}

const isRecord = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v)
/** The sentence of an answer, when it has one. */
export const saidIn = (value: unknown): string | null => (isRecord(value) && typeof value.said === 'string' && value.said ? value.said : null)

/** The answer of a command as lines of text. */
export function answerLines(cmd: CommandName, value: unknown): string[] {
  if (!isRecord(value)) return typeof value === 'string' && value ? [value] : ['Done.']
  const said = saidIn(value)
  switch (cmd) {
    case 'status':
      return status(value as unknown as StatusView)
    case 'faces': {
      const { frame, faces } = value as unknown as FacesView
      return [faces.length === 0 ? `No face on frame ${frame}.` : `Frame ${frame}, for add-box:`, ...faces.map((f) => `  ${f.number}  --x ${round(f.x)} --y ${round(f.y)} --width ${round(f.width)}`)]
    }
    case 'results':
      return (value as unknown as ResultsView).results.flatMap((r) => r.files.filter((f) => !r.gone.includes(f)))
  }
  if (isRecord(value.file) && Array.isArray(value.boxes)) {
    const view = value as unknown as ProjectView
    if (cmd === 'show' || cmd === 'open') return [...(said ? [said] : []), ...project(view)]
    // Whoever made or changed a box needs its id next.
    return [said ?? 'Done.', ...(['add-box', 'box', 'box-photo', 'follow', 'remove-box', 'undo', 'redo'].includes(cmd) ? boxLines(view) : [])]
  }
  return [said ?? 'Done.']
}
