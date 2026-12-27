import type { NovelProjectState } from '@shared/novel'
import { isNotSent } from '../lib/autosave'
import { BIG_CHANNELS } from '../lib/bigChannels'
import { link, NotSentError } from '../lib/remote'
import { currentComputer } from './link'

// Which projects this phone holds open on the computer: the one on screen, and those that work in the background needs
// (sending waiting texts and quick notes, reading a list of entries). Everything else is closed. The phone has one owner
// id per connection on the computer, so one close closes a project for all of them: only this file sends
// novel:openProject, novel:closeProject and novel:createProject.
//
// - Whoever opens a project holds it first, and lets go when the work has ended, or when the project is on screen.
// - A close goes out when nothing holds the project and it is not on screen. That is looked at and sent in one step, so
//   an open asked for later reaches the computer later.
// - A close goes only over the connection the project was opened on: the computer lets go of everything when a connection
//   ends, and the next one can be to another computer, with a project of its own in a folder of the same name.

BIG_CHANNELS.add('novel:openProject')

/** A project this phone asked the computer to open. */
interface Opened {
  /** The connection: RemoteLink makes a new state object for each one, and keeps it as long as that one lasts. */
  on: unknown
  folder: string
  /** Requests that went out, or may have. (The answer says nothing: it can be lost, or come after the close.) */
  sent: number
}
interface Use {
  holds: number
  opened: Opened | null
}
const uses = new Map<string, Use>()

/** The computer answers with its own spelling of a folder, and compares them without regard to case. */
const keyOf = (folder: string): string => folder.replace(/\\/g, '/').toLowerCase()
const useOf = (folder: string): Use => {
  const key = keyOf(folder)
  let use = uses.get(key)
  if (!use) uses.set(key, (use = { holds: 0, opened: null }))
  return use
}

/** The folder of the project on screen that has to be open on the computer; null when there is none. */
let onScreen: () => string | null = () => null
/** Set by the project store. Call closeUnused() when the answer has changed. */
export function setOnScreen(folder: typeof onScreen): void {
  onScreen = folder
}

/** The connection is still that of another computer than the chosen one (which is being paired). */
export const isOtherComputer = (): boolean => typeof link.computerId === 'string' && link.computerId !== (currentComputer()?.id ?? '')
export const notYet = (): NotSentError => new NotSentError('Your computer is being connected.')

/**
 * Projects being made. Their folders are not known yet, and one may be a folder this phone asked for before: a close sent
 * now could reach the new project. So none goes out until the answer is there.
 */
let making = 0

/** Closes what nothing needs any more. Settled when the computer has answered (a failure is no trouble). */
export function closeUnused(): Promise<void> {
  if (making > 0) return Promise.resolve()
  const closes: Promise<unknown>[] = []
  const screen = onScreen()
  for (const [key, use] of [...uses]) {
    if (use.holds > 0 || (screen !== null && keyOf(screen) === key)) continue
    const { opened } = use
    const isOpen = !!opened?.sent && link.connected && link.state === opened.on
    // (Kept: the computer it is open on may be chosen again without a new connection.)
    if (isOpen && isOtherComputer()) continue
    uses.delete(key)
    if (!isOpen) continue
    closes.push(link.invoke('novel:closeProject', opened.folder).catch(() => undefined))
  }
  return Promise.all(closes).then(() => undefined)
}

/** Keeps a project open on the computer, once it is opened, until the returned function is called. */
export function holdProject(folder: string): () => void {
  const use = useOf(folder)
  use.holds++
  let held = true
  return () => {
    if (!held) return
    held = false
    use.holds--
    void closeUnused()
  }
}

/** The same for work that needs several projects: each is held from its first `hold` until `release`. */
export function holdProjects(): { hold: (folder: string) => void; release: () => void } {
  const held = new Map<string, () => void>()
  return {
    hold: (folder) => {
      if (!held.has(folder)) held.set(folder, holdProject(folder))
    },
    release: () => {
      for (const letGo of held.values()) letGo()
      held.clear()
    }
  }
}

/** Opens a project on the computer. Hold it first, or it is closed at the next occasion. */
export function openProject(folder: string): Promise<NovelProjectState> {
  if (isOtherComputer()) return Promise.reject(notYet())
  // (Refused by the link.)
  if (!link.connected) return link.invoke('novel:openProject', folder)
  const use = useOf(folder)
  const opened: Opened = use.opened && use.opened.on === link.state ? use.opened : { on: link.state, folder, sent: 0 }
  use.opened = opened
  opened.sent++
  const answer = link.invoke('novel:openProject', folder)
  void answer.catch((e) => {
    if (isNotSent(e)) opened.sent--
  })
  return answer
}

/** Makes a project, which opens it. Its folder is known only from the answer: it is held from then on. */
export async function createProject(title: string): Promise<{ state: NovelProjectState; release: () => void }> {
  if (isOtherComputer()) throw notYet()
  const on = link.state
  making++
  try {
    const state = await link.invoke('novel:createProject', title)
    const release = holdProject(state.folder)
    useOf(state.folder).opened = { on, folder: state.folder, sent: 1 }
    return { state, release }
  } finally {
    making--
    void closeUnused()
  }
}
