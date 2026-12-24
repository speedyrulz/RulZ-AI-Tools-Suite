import type { WaitingDraft } from '../stores/draftSync'
import type { Tab } from '../stores/ui'
import { isEntryPath, parseDraftKey } from './autosave'
import type { LinkState } from './remote'

// The words and decisions of the screens for working without the computer (docs/PLAN-offline.md, section 6).
// Everything here is pure; the screens are components/WaitingTexts.tsx, NeedsComputer.tsx and the pages.

// ---- the list of texts that wait ---------------------------------------------------------------------------------------

const plural = (n: number, one: string, many: string): string => (n === 1 ? one : many)

/** "3 texts wait for your computer". */
export const waitingLine = (n: number): string => `${n} ${plural(n, 'text waits', 'texts wait')} for your computer`

/** "2 need you". */
export const needsLine = (n: number): string => `${n} ${plural(n, 'needs', 'need')} you`

export function summarize(list: Pick<WaitingDraft, 'state'>[]): { total: number; needs: number } {
  return { total: list.length, needs: list.filter((d) => d.state === 'needs').length }
}

/** What a text is called in the list: its name, else a word for what it is (never the path). */
export function draftName(d: Pick<WaitingDraft, 'name' | 'path'>): string {
  const name = d.name.trim()
  if (name) return name
  return isEntryPath(d.path) ? 'A story bible entry' : 'A scene'
}

export const draftProject = (d: Pick<WaitingDraft, 'project'>): string => d.project.trim() || 'A project on your computer'

/** The id of a bible entry from the path of its file (bible/<id>.md); null for anything else. */
export function entryIdOf(path: string): string | null {
  const m = /^bible\/(.+)\.md$/.exec(path)
  return m ? m[1] : null
}

/** The first part of a text for the list: no blank lines before it, cut where it is long, never in half of a character. */
export function previewOf(text: string, max = 600): string {
  const body = text.replace(/^(?:[ \t]*\r?\n)+/, '')
  if (body.length <= max) return body
  let cut = body.slice(0, max)
  if (/[\uD800-\uDBFF]$/.test(cut)) cut = cut.slice(0, -1)
  return `${cut.trimEnd()}…`
}

export function stateWord(d: Pick<WaitingDraft, 'state'>): string {
  return d.state === 'sending' ? 'Sending now' : d.state === 'needs' ? 'Needs you' : 'Waits for your computer'
}

export const GONE_SCENE = 'This scene was removed on your computer. Restoring it there from the trash sends this text.'
export const GONE_ENTRY = 'This entry was removed on your computer. Open it to make it again, or copy the text.'

/** Why a text needs the owner (empty for the others). A removed file always says what to do about it. */
export function reasonOf(d: Pick<WaitingDraft, 'state' | 'why' | 'reason' | 'path'>): string {
  if (d.state !== 'needs') return ''
  if (d.reason.trim()) return d.reason
  if (d.why === 'gone') return isEntryPath(d.path) ? GONE_ENTRY : GONE_SCENE
  return ''
}

export interface DraftActions {
  open: boolean
  retry: boolean
  copy: boolean
  throwAway: boolean
}

/**
 * The buttons of one text. Not while it is being sent: Open and Throw away would meet the sending. A scene that was
 * removed can't be opened (there is no file); a text found beside a newer one (`canOpen` false) can only be copied or
 * thrown away; an old-format text has no computer in its key, so it is never sent by itself and Try again does nothing.
 */
export function draftActions(d: Pick<WaitingDraft, 'key' | 'path' | 'state' | 'why' | 'canOpen'>, connected: boolean): DraftActions {
  const sending = d.state === 'sending'
  const oldFormat = parseDraftKey(d.key)?.computerId === ''
  const goneScene = d.why === 'gone' && !isEntryPath(d.path)
  return {
    open: !sending && d.canOpen && !goneScene,
    retry: d.state === 'needs' && connected && d.canOpen && !oldFormat,
    copy: true,
    throwAway: !sending
  }
}

export const THROW_AWAY_QUESTION = 'Throw this text away? It is deleted from this phone for good and can’t be brought back.'

// ---- the pages -----------------------------------------------------------------------------------------------------------

/**
 * A project of a list that comes from the phone's copy can be opened only when there is a copy of it. Until the copies
 * are known nothing is held back.
 */
export function canOpenFromCopy(o: { listFromCopy: boolean; loaded: boolean; copies: string[]; folder: string }): boolean {
  return !o.listFromCopy || !o.loaded || o.copies.includes(o.folder)
}

/**
 * The strip over the page says "Offline: your text is kept on this phone" while the computer is not reached and the owner
 * chose to work offline or the open project comes from the copy. A refusal and a version problem keep their own
 * message: waiting does not help there.
 */
export function offlineBanner(kind: LinkState['kind'], offline: boolean, fromCopy: boolean): boolean {
  return kind === 'connecting' && (offline || fromCopy)
}

export const OFFLINE_BANNER = 'Offline: your text is kept on this phone'

export const WORK_OFFLINE_LINE = 'Open the projects kept on this phone. What you write is sent when your computer answers.'

export const FROM_COPY_LINE = 'From the copy on this phone'

export const NOT_ON_PHONE = 'Not on this phone yet'

export type NeedsFeature = 'guided' | 'state' | 'check' | 'interview' | 'history'
export type NeedsAction = 'ai' | 'outline' | 'entries' | 'interview' | 'model' | 'create'

/** The tabs that are replaced by a calm panel while the project is open from the copy (and only then). */
export function needsTab(tab: Tab, fromCopy: boolean): boolean {
  return fromCopy && (tab === 'guided' || tab === 'state' || tab === 'check' || tab === 'interview')
}

export const NEEDS_COMPUTER = 'This needs your computer'

const PANEL: Record<NeedsFeature, string> = {
  guided: 'Guided writing plans and writes with the AI on your computer.',
  state: 'The story state is kept and changed by your computer.',
  check: 'Checks read the whole project on your computer.',
  interview: 'Interviews talk to the AI on your computer.',
  history: 'Earlier versions of a scene are kept on your computer.'
}

/** The one sentence under "This needs your computer". */
export const needsPanelLine = (f: NeedsFeature): string => PANEL[f]

const LINES: Record<NeedsAction, string> = {
  ai: 'Writing with AI needs your computer.',
  outline: 'Changing chapters and scenes needs your computer.',
  entries: 'Adding and deleting entries needs your computer.',
  interview: 'Interviews need your computer.',
  model: 'Choosing the model needs your computer.',
  create: 'New projects and adventures need your computer.'
}

/** The one line that says why something is off (not an error: there is nothing to fix on the phone). */
export const needsComputerLine = (a: NeedsAction): string => LINES[a]

/** Under the buttons of an open entry while the project comes from the copy: Delete (and Interview for a character) are off. */
export const entrySheetLine = (character: boolean): string => (character ? 'Interviews and deleting an entry need your computer.' : 'Deleting an entry needs your computer.')

/** Under New project and Adventures: why they are off. Nothing while the computer is connected. */
export const newThingsHint = (connected: boolean): string => (connected ? '' : needsComputerLine('create'))

// ---- search without the computer ------------------------------------------------------------------------------------------

/** Over the search fields while the project can't be read on the computer. */
export const SEARCH_COPIES_LINE = 'Searching the copies on this phone. Replace and Undo need your computer.'
/** Over results that came from the copies, once the computer is there again. */
export const OLD_RESULTS_LINE = 'These results are from the copies on this phone. Search again to search your computer.'

// ---- Settings --------------------------------------------------------------------------------------------------------------

/** How much room the copies take, in words ("about"). */
export function copySizeLine(bytes: number | null): string {
  if (bytes === null) return 'Measuring the size…'
  if (bytes <= 0) return 'No copies are kept on this phone yet.'
  if (bytes < 1024) return 'The copies take less than 1 KB on this phone.'
  const kb = Math.round(bytes / 1024)
  if (kb < 1024) return `The copies take about ${kb} KB on this phone.`
  const mb = bytes / 1_048_576
  const shown = mb < 10 ? String(Math.round(mb * 10) / 10) : String(Math.round(mb))
  return `The copies take about ${shown} MB on this phone.`
}

/** In the question before a computer is forgotten: the texts that would be left unsendable. Empty when none. */
export function forgetLine(count: number): string {
  if (count <= 0) return ''
  return `${count} ${plural(count, 'text', 'texts')} written for this computer ${plural(count, 'has', 'have')} not been sent yet. If you forget it, ${plural(count, 'it', 'they')} can’t be sent any more.`
}

// ---- a file that is gone from the computer -----------------------------------------------------------------------------------

/** The words of the sheet for a scene or an entry the computer no longer has. */
export function goneSheet(entry: boolean): { title: string; description: string; keepHelp: string; makeHelp: string | null } {
  return entry
    ? {
        title: 'This entry was removed on your computer',
        description: 'Your text is still here, and only here.',
        keepHelp: 'Keep it on this phone closes the entry. The text waits in the list on the Projects page.',
        makeHelp: 'Make it again creates the entry on your computer with this text.'
      }
    : {
        title: 'This scene was removed on your computer',
        description: 'Your text is still here, and only here.',
        keepHelp: 'Keep it on this phone closes the scene. The text waits in the list on the Projects page, and restoring the scene from the trash on your computer sends it.',
        makeHelp: null
      }
}

/** The notice over a text whose file was removed on the computer. `button` null: nothing to press. */
export function deletedBanner(entry: boolean, unsaved: boolean): { title: string; text: string; button: string | null } {
  const title = entry ? 'This entry was removed on your computer' : 'This scene was removed on your computer'
  if (unsaved) {
    return {
      title,
      text: entry
        ? 'What you wrote after that is only on this phone. Saving shows your choices: make the entry again, keep the text on this phone, copy it or throw it away.'
        : 'What you wrote after that is only on this phone. Saving shows your choices: keep the text on this phone, copy it or throw it away.',
      button: 'Save now'
    }
  }
  return {
    title,
    text: entry
      ? 'The text on screen is the last one this phone had. Type in it to get the choice to make the entry again.'
      : 'The text on screen is the last one this phone had. Restoring the scene from the trash on your computer clears this notice.',
    button: null
  }
}
