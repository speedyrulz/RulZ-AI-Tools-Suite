import type { AgentEvent, PendingPrompt, TimelineItem } from '@shared/types'
import { baseName } from './format'
import { detailLine, MAX_ALLOW_DETAIL, waitingButtons, type WaitingButtons } from './notificationAnswer'
import type { RunEnd } from './runWatch'
import { stepsText, type RunningWork } from './taskProgress'

// Which agent events become phone notifications. Kept free of the phone's plugins so it can be tested.

export interface AlertPrefs {
  /** A task finished (or stopped with an error). */
  finished: boolean
  /** The agent waits for the owner: a permission request, a question, or a pause. */
  waiting: boolean
  /** A waiting notification still there after 5 and 15 minutes sounds again (only with `waiting`). */
  remind: boolean
  /** Keep the connection in the background (needed for both while the app is closed). */
  background: boolean
}

export const DEFAULT_ALERT_PREFS: AlertPrefs = { finished: true, waiting: true, remind: true, background: true }

/** Only one "waiting for you" notification at a time per computer: a newer one replaces it, and an answer removes it. */
export const WAITING_ID = 1
/** Finished notifications rotate through a few ids, so several can show at once. */
const FINISHED_BASE = 100
const FINISHED_SLOTS = 20
/** Each saved computer's notifications use their own block of ids: slot 0 keeps the ids above (1 and 100-119), slot n adds n * 1000. */
const SLOT_SPAN = 1000

/** A computer's notification ids, from its slot (`Computer.slot`). Never 99 (the test notification) or 7420 (the ongoing one). */
export function alertIds(slot = 0): { waiting: number; finished: number[] } {
  const base = Math.max(0, Math.floor(slot)) * SLOT_SPAN
  return { waiting: base + WAITING_ID, finished: Array.from({ length: FINISHED_SLOTS }, (_, i) => base + FINISHED_BASE + i) }
}

/** The id of a computer's next finished notification: `count` were shown before it. */
export function finishedId(count: number, slot = 0): number {
  return alertIds(slot).finished[count % FINISHED_SLOTS]
}

/** Whether an id is a computer's "waiting for you" notification. Same rule as WaitingNotification.isWaitingId (android/). */
export function isWaitingId(id: number): boolean {
  return id === WAITING_ID || (id > SLOT_SPAN && id % SLOT_SPAN === WAITING_ID)
}

export type AlertChannel = 'waiting' | 'finished'

/** The finished task a notification's Reply is about: the reply starts the next task in the same project on the same computer. */
export interface ReplyTo {
  computerId: string
  projectPath: string
  taskId: string
}

export type AlertAction =
  /**
   * `buttons`: a waiting notification that can be answered from its buttons. `reply`: a finished task's notification with
   * Reply. Both only while the app stays connected in the background.
   */
  | { kind: 'show'; id: number; channel: AlertChannel; title: string; body: string; buttons?: WaitingButtons; reply?: ReplyTo }
  | { kind: 'cancel'; id: number }

export interface AlertContext {
  prefs: AlertPrefs
  projectName: string
  /** The conversation so far, for the agent's last words in a finished task. */
  timeline: TimelineItem[]
  /** Counts finished notifications, for their ids. */
  finishedCount: number
  /** Given while the app stays connected in the background: waiting notifications get answer buttons, finished ones Reply. */
  answerFrom?: { computerId: string; projectPath: string }
  /** The computer's notification ids (`Computer.slot`); 0 when left out. */
  slot?: number
  /** The computer's name, given when more than one computer is saved: the titles say which one. */
  computer?: string
}

export const clip = (s: string, n = 180): string => (s.length > n ? `${s.slice(0, n - 1).trimEnd()}…` : s)

/**
 * Markdown to one line of plain text. Only real formatting goes: a name (old_data_file.txt, __init__.py), a pattern
 * (*.txt), a sum (2 * 3) or C# must read as the agent wrote it, and code between backticks is never touched.
 */
export function plainText(md: string): string {
  const code: string[] = []
  return md
    .replace(/```[\s\S]*?```/g, ' ')
    // Code waits outside while the rest is cleaned (private-use characters mark its place).
    .replace(/`([^`]*)`/g, (_, c: string) => `\uE000${code.push(c) - 1}\uE001`)
    .replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1')
    // At the start of a line: rules, headings, quotes and * bullets.
    .replace(/^[ \t]*[*_]{3,}[ \t]*$/gm, '')
    .replace(/^(?:[ \t]*(?:#{1,6}[ \t]+|>[ \t]?|\*[ \t]+))+/gm, '')
    // Pairs around words, over a line break too (not over an empty line). Not next to a letter (except one bold word:
    // **Error**s), and not around a pattern (src/**, *.ts, dist/*); a bold path (**/etc/hosts**) has no other star.
    .replace(/(?<![\w*])\*{3}(?![\s*/\\])((?:(?!\n\s*\n)[\s\S])+?)(?<!\s)\*{3}(?![\w*])/g, '$1')
    .replace(/(?<![\w*])\*\*([/\\][^*\n]*[^\s*/\\.])\*\*(?![\w*/\\.])/g, '$1')
    .replace(/(?<![\w*])\*\*(?![\s*/\\])((?:(?!\n\s*\n)[\s\S])+?)(?<!\s)\*\*(?![\w*])/g, '$1')
    .replace(/(?<![\w*])\*\*([^\s*/\\]+)\*\*(?=\p{L})/gu, '$1')
    .replace(/(?<![\w*./\\-])\*(?![\s*.,;:)/\\])([^*\n]+?)(?<!\s)\*(?![\w*])/g, '$1')
    .replace(/~~(?!\s)(.+?)(?<!\s)~~/g, '$1')
    // One word between double underscores is a name (__main__), not bold.
    .replace(/(?<![\p{L}\p{N}_./\\])__(?![\s_])(?=[^_\n]*[^\p{L}\p{N}_])([^\n]+?)(?<![\s_])__(?![\p{L}\p{N}_])/gu, '$1')
    .replace(/(?<![\p{L}\p{N}_./\\])_(?![\s_])([^_\n]+?)(?<!\s)_(?![\p{L}\p{N}_]|[./\\][\p{L}\p{N}_])/gu, '$1')
    .replace(/\uE000(\d+)\uE001/g, (all, i: string) => code[Number(i)] ?? all)
    .replace(/\s+/g, ' ')
    .trim()
}

export interface StatusInput {
  computer: string
  link: 'connected' | 'connecting' | 'stopped'
  project?: string
  running: boolean
  /** The running task's title. */
  task?: string
  /** What the agent says it is doing ("Installing the pieces your app needs"). */
  doing?: string
  prompt: PendingPrompt | null
  /** The running task's time, steps and checklist: only while connected with the computer's whole state read. */
  work?: RunningWork
}

/** What the ongoing notification says: what the agent is doing right now. */
export function statusLine(s: StatusInput): { title: string; text: string } {
  if (s.link === 'connecting') return { title: `Reconnecting to ${s.computer}…`, text: 'I keep trying. Notifications resume once connected.' }
  if (s.link === 'stopped') return { title: `Not connected to ${s.computer}`, text: 'Open the app to see why.' }
  const where = s.project ? ` · ${s.project}` : ''
  const p = s.prompt
  if (p?.kind === 'approval') return { title: `Waiting for your OK${where}`, text: clip(plainText(p.action), 200) }
  if (p?.kind === 'question') return { title: `Question for you${where}`, text: clip(plainText(p.question), 200) }
  if (p?.kind === 'stuck') return { title: `Paused${where}`, text: clip(plainText(p.message), 200) }
  if (s.running) {
    const steps = stepsText(s.work?.steps ?? 0)
    // The steps come after the cut, so a long sentence never hides them.
    return { title: `Working on “${clip(s.task ?? 'your task', 50)}”`, text: `${clip(s.doing || 'Working…', 200)}${steps ? ` · ${steps}` : ''}` }
  }
  return { title: `Connected to ${s.computer}`, text: 'Nothing running. You’ll get a notification when a task finishes or needs you.' }
}

export function alertFor(e: AgentEvent, ctx: AlertContext): AlertAction[] {
  const project = ctx.projectName
  const ids = alertIds(ctx.slot)
  const on = ctx.computer ? ` on ${ctx.computer}` : ''
  if (e.type === 'prompt') {
    if (!e.prompt) return [{ kind: 'cancel', id: ids.waiting }]
    if (!ctx.prefs.waiting) return []
    const p = e.prompt
    const [title, body] =
      p.kind === 'approval'
        ? [`Permission needed · ${project}${on}`, p.risk ? `${p.action}\n${p.risk}` : p.action]
        : p.kind === 'question'
          ? [`Question · ${project}${on}`, p.question]
          : [`Paused · ${project}${on}`, p.message]
    const shown = clip(plainText(body), 300)
    if (!ctx.answerFrom) return [{ kind: 'show', id: ids.waiting, channel: 'waiting', title, body: shown }]
    // The command or file goes on its own line exactly as the Allow check saw it: not cut, no markdown removed.
    // Longer than MAX_ALLOW_DETAIL it is cut, but then Allow opens the app anyway.
    const detail = p.kind === 'approval' ? clip(detailLine(p), MAX_ALLOW_DETAIL) : ''
    return [{ kind: 'show', id: ids.waiting, channel: 'waiting', title, body: detail ? `${shown}\n${detail}` : shown, buttons: waitingButtons(p, ctx.answerFrom) }]
  }
  if (e.type === 'task-end') {
    const actions: AlertAction[] = [{ kind: 'cancel', id: ids.waiting }]
    // Stopped tasks were stopped by someone on purpose.
    if (!ctx.prefs.finished || e.task.outcome === 'stopped' || e.task.outcome === 'running') return actions
    const said = [...ctx.timeline].reverse().find((i) => i.kind === 'assistant' && i.taskId === e.task.id && i.text.trim())
    const failed = e.task.outcome === 'error'
    const title = `${failed ? 'Didn’t finish' : 'Done'}${on}: ${clip(e.task.title, 60)}`
    const body = said ? clip(plainText(said.text)) : failed ? `Something went wrong in ${project}.` : `Finished in ${project}.`
    const reply = ctx.answerFrom && { ...ctx.answerFrom, taskId: e.task.id }
    actions.push({ kind: 'show', id: finishedId(ctx.finishedCount, ctx.slot), channel: 'finished', title, body, ...(reply ? { reply } : {}) })
    return actions
  }
  return []
}

/** "3 of 5 solved", counted as the practice sheet does: only tries the model had its chance at. What else became of the run follows. */
function scoreText(r: Extract<RunEnd, { run: 'batch' }>): string {
  const parts = [r.scored ? `${r.solved} of ${r.scored} solved` : 'Nothing was scored']
  if (r.uncounted) parts.push(`${r.uncounted} not counted`)
  if (r.notRun) parts.push(`${r.notRun} not run`)
  return parts.join(', ')
}

/** The notification for a queue or practice batch that ended (or paused) by itself. Follows "When a task is finished". */
export function runAlert(r: RunEnd, ctx: Pick<AlertContext, 'prefs' | 'finishedCount' | 'slot' | 'computer'>): AlertAction[] {
  if (!ctx.prefs.finished) return []
  const where = `${baseName(r.projectPath)}${ctx.computer ? ` on ${ctx.computer}` : ''}`
  const show = (what: string, body: string): AlertAction[] => [
    { kind: 'show', id: finishedId(ctx.finishedCount, ctx.slot), channel: 'finished', title: `${what} · ${where}`, body: clip(body, 300) }
  ]
  if (r.run === 'queue') {
    if (r.ended === 'paused') return show('Queue paused', plainText(r.why) || 'Something went wrong. Open the app to have a look.')
    if (!r.total) return show('Queue finished', 'All its requests have run.')
    if (r.done < r.total) return show('Queue finished', `${r.done} of ${r.total} requests done.`)
    return show('Queue finished', r.total === 1 ? '1 request done.' : `All ${r.total} requests done.`)
  }
  // The score comes first: a long reason is cut, the score is not.
  const label = plainText(r.label)
  const score = `${label ? `${label}: ` : ''}${scoreText(r)}.`
  const why = plainText(r.why)
  return show(r.ended === 'finished' ? 'Practice batch finished' : 'Practice batch stopped', why ? `${score} ${why}` : score)
}
