import type { ApprovalRequest, PendingPrompt, PromptAnswer } from '@shared/types'
import type { AlertAction } from './alerts'

// Answering a "waiting for you" notification from its buttons (Allow, Don't allow, Reply, Keep going, Stop).
// Android hands the press to the app's web part (KeepAlivePlugin's "notificationAction" event); this decides
// whether it may be sent and what answer it is. Kept free of the phone's plugins so it can be tested.

/** Allow works from the notification only for a command or file name of at most this many characters, on one line. Longer ones open the app. */
export const MAX_ALLOW_DETAIL = 200

const ch = (code: number): string => String.fromCharCode(code)
const range = (from: number, to: number): string => `${ch(from)}-${ch(to)}`

/**
 * Characters that break a line, hide, or reorder text on screen: they could make a command look like something
 * else. C0 and C1 controls (C1 includes NEL, U+0085), DEL, the Arabic letter mark (U+061C), zero-width
 * characters and direction marks (U+200B-U+200F), the line and paragraph separators (U+2028, U+2029),
 * direction embeddings and overrides (U+202A-U+202E), direction isolates (U+2066-U+2069), and U+FEFF.
 */
const HIDDEN = new RegExp(
  '[\\x00-\\x1f\\x7f' + range(0x80, 0x9f) + ch(0x061c) + range(0x200b, 0x200f) + range(0x2028, 0x202e) + range(0x2066, 0x2069) + ch(0xfeff) + ']'
)
/**
 * Padding that could push the end of a command out of view: two or more spaces in a row, and the other space
 * characters (no-break space U+00A0, U+1680, U+2000-U+200A, U+202F, U+205F, U+3000).
 */
const PADDING = new RegExp('  |[' + ch(0xa0) + ch(0x1680) + range(0x2000, 0x200a) + ch(0x202f) + ch(0x205f) + ch(0x3000) + ']')
/** What Allow may act on from the notification: printable ASCII, words separated by single spaces. */
const PLAIN = /^[\x21-\x7e]+(?: [\x21-\x7e]+)*$/
/** Line breaks, for the first line of a command: CR LF, LF, CR, NEL, line and paragraph separators. */
const LINE_BREAK = new RegExp('\\r\\n|[\\n\\r' + ch(0x85) + ch(0x2028) + ch(0x2029) + ']')

/** The command or file name the notification shows for an approval (its first line), as the Allow check tested it. */
export function detailLine(prompt: ApprovalRequest): string {
  return prompt.detail.trim().split(LINE_BREAK)[0] ?? ''
}

/**
 * Allow may act from the notification: no risk warning, and the whole command or file name is there, on one
 * short line that shows in full, with nothing hidden in it. An empty one opens the app instead.
 */
export function allowFromNotification(prompt: ApprovalRequest): boolean {
  // Tested before trimming: trim() also removes U+FEFF, U+2028 and U+2029 at the ends.
  if (HIDDEN.test(prompt.detail)) return false
  // Only plain ASCII spaces are trimmed; then an allow list, not a block list: printable ASCII with single
  // spaces. Anything else (other scripts, invisible or blank fillers, padding) opens the app instead.
  const detail = prompt.detail.replace(/^ +| +$/g, '')
  return !prompt.risk?.trim() && detail.length > 0 && detail.length <= MAX_ALLOW_DETAIL && PLAIN.test(detail) && !PADDING.test(detail)
}

/** What the notification's buttons answer: sent to KeepAlivePlugin.notify, which puts it in each button. */
export interface WaitingButtons {
  computerId: string
  projectPath: string
  promptId: string
  kind: PendingPrompt['kind']
  /** Approval only: Allow acts from the notification (on Android 12 and later); otherwise it opens the app. */
  allowHere: boolean
  /** With allowHere: the whole command Allow runs. The collapsed (heads-up) notification shows it, next to Allow. Otherwise empty. */
  command: string
}

export function waitingButtons(prompt: PendingPrompt, where: { computerId: string; projectPath: string }): WaitingButtons {
  const allowHere = prompt.kind === 'approval' && allowFromNotification(prompt)
  return {
    computerId: where.computerId,
    projectPath: where.projectPath,
    promptId: prompt.id,
    kind: prompt.kind,
    allowHere,
    command: allowHere && prompt.kind === 'approval' ? detailLine(prompt) : ''
  }
}

/** A button press, as KeepAlivePlugin hands it over. */
export interface NotificationPress {
  token: string
  computerId: string
  projectPath: string
  promptId: string
  kind: string
  /** allow | deny | reply | continue | stop */
  decision: string
  /** Reply only: what the owner typed. */
  text?: string
}

export interface PressContext {
  connected: boolean
  /** The computer the app is connected to (or trying to). */
  computerId: string | null
  computerName: string
  /** The project open on the computer. */
  projectPath: string | null
  /** The prompt waiting now. */
  prompt: PendingPrompt | null
}

export type PressCheck = { ok: true; answer: PromptAnswer } | { ok: false; message: string }

const samePath = (a: string, b: string): boolean => a.toLowerCase() === b.toLowerCase()

/** Whether a press may be answered now, and with what. The reason it can't is shown in the notification. */
export function checkPress(press: NotificationPress, ctx: PressContext): PressCheck {
  const no = (message: string): PressCheck => ({ ok: false, message })
  if (!ctx.computerId || ctx.computerId !== press.computerId) return no('The app is connected to another computer now.')
  if (!ctx.connected) return no(`Not connected to ${ctx.computerName}.`)
  if (!ctx.projectPath || !samePath(ctx.projectPath, press.projectPath)) return no('Another project is open on the computer now.')
  const prompt = ctx.prompt
  if (!prompt || prompt.id !== press.promptId) return no('That question was already answered.')
  if (prompt.kind !== press.kind) return no('That question was already answered.')
  switch (prompt.kind) {
    case 'approval':
      if (press.decision === 'deny') return { ok: true, answer: { kind: 'approval', decision: 'deny' } }
      if (press.decision === 'allow') {
        if (!allowFromNotification(prompt)) return no('Open the app to allow this one.')
        return { ok: true, answer: { kind: 'approval', decision: 'allow' } }
      }
      break
    case 'question':
      if (press.decision === 'reply') {
        const text = (press.text ?? '').trim()
        if (!text) return no('The answer was empty.')
        return { ok: true, answer: { kind: 'question', text } }
      }
      break
    case 'stuck':
      if (press.decision === 'continue' || press.decision === 'stop') return { ok: true, answer: { kind: 'stuck', decision: press.decision } }
      break
  }
  return no('That button doesn’t fit this question. Open the app to answer it.')
}

/**
 * One writer for the waiting notification. While a press is being answered, KeepAlivePlugin owns the
 * notification until the app reports back, so the app's own changes to it are dropped: showing that same
 * prompt again (the app puts it back when sending fails) and removing it (the prompt clears as the answer
 * goes out, or the task ends). A new prompt still shows, and takes the notification back.
 * `promptId`: the prompt a waiting "show" is for; `shown`: the prompt last shown; `pressing`: prompts being answered.
 * Returns the actions to carry out and the prompt shown after them.
 */
export function waitingActions(
  actions: AlertAction[],
  s: { promptId: string | null; shown: string | null; pressing: ReadonlySet<string> },
  waitingId: number
): { actions: AlertAction[]; shown: string | null } {
  let shown = s.shown
  const kept = actions.filter((a) => {
    if (a.id !== waitingId) return true
    if (a.kind === 'cancel') return !(shown !== null && s.pressing.has(shown))
    return !(s.promptId !== null && s.pressing.has(s.promptId))
  })
  for (const a of kept) {
    if (a.id === waitingId) shown = a.kind === 'show' ? s.promptId : null
  }
  return { actions: kept, shown }
}
