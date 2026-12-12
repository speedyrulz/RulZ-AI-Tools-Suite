// The Help panel's state and its calls (docs: phase 7). The state lives in the address as a hash ("#help=<topic>",
// "#help=setting:<key>", "#help" for the list), because the pages that rewrite their query (Train's open cards, Compare,
// Runs) drop an unknown parameter but never read the hash. A page change (navigate) drops the hash too: the store puts it
// back, so the panel stays where it was and a reload reopens it.
import { useSyncExternalStore } from 'react'
import { getJson } from './api'

export type HelpView = { kind: 'list' } | { kind: 'topic'; id: string } | { kind: 'setting'; key: string }

export interface HelpState {
  open: boolean
  view: HelpView
  /** The views the Back button returns to (the newest last). */
  stack: HelpView[]
}

export interface TopicInfo {
  id: string
  title: string
  group: string
  families: string[] | null
  summary: string
}
export interface TopicBody {
  id: string
  title: string
  group: string
  markdown: string
  settings: string[]
}
export interface SettingHelp {
  key: string
  long: string
  topics: string[]
}
export interface IndexTopic {
  id: string
  title: string
  summary: string
  headings: string[]
  words: string
}

const NAV_EVENT = 'rulz:navigate'
const CLOSED: HelpState = { open: false, view: { kind: 'list' }, stack: [] }

let state: HelpState = CLOSED
/** The element that had the focus when the panel opened: the focus goes back to it on close. */
let opener: HTMLElement | null = null
let skipRestore = false
const listeners = new Set<() => void>()

function emit(): void {
  listeners.forEach((l) => l())
}

export const helpState = (): HelpState => state
export function subscribeHelp(l: () => void): () => void {
  listeners.add(l)
  return () => listeners.delete(l)
}
export function useHelp(): HelpState {
  return useSyncExternalStore(subscribeHelp, helpState)
}

// ---------------------------------------------------------------- the address

/** "#help=setting:rank" -> a setting view; "#help=lora" -> a topic; "#help" -> the list; anything else -> null (closed). */
export function parseHelpHash(hash: string): HelpView | null {
  const h = hash.startsWith('#') ? hash.slice(1) : hash
  if (h === 'help') return { kind: 'list' }
  if (!h.startsWith('help=')) return null
  let v = h.slice(5)
  try {
    v = decodeURIComponent(v)
  } catch {
    /* keep the raw text */
  }
  if (v === '') return { kind: 'list' }
  if (v.startsWith('setting:')) return v.length > 8 ? { kind: 'setting', key: v.slice(8) } : { kind: 'list' }
  return { kind: 'topic', id: v }
}

export function helpHash(view: HelpView): string {
  if (view.kind === 'list') return '#help'
  if (view.kind === 'topic') return `#help=${encodeURIComponent(view.id)}`
  return `#help=${encodeURIComponent(`setting:${view.key}`)}`
}

function writeAddress(push = false): void {
  if (typeof history === 'undefined' || typeof location === 'undefined') return
  const want = state.open ? helpHash(state.view) : ''
  if (location.hash === want || (want === '' && location.hash === '')) return
  // a hash that is not ours stays alone
  if (!state.open && parseHelpHash(location.hash) == null) return
  // a step of the person's (open, follow a link, close) is a history entry, so the browser's Back retraces it; a page
  // change that dropped the hash is only put right
  const url = location.pathname + location.search + want
  if (push) history.pushState(null, '', url)
  else history.replaceState(history.state, '', url)
}

/**
 * Follow the address: the first read, a back or forward step, a hash change. A page change by the app (navigate) puts our
 * hash back instead, so the panel stays open across pages. Returns the function that removes the listeners.
 */
export function installHelpAddress(): () => void {
  const fromHash = () => {
    const v = parseHelpHash(location.hash)
    if (v) {
      if (!state.open || JSON.stringify(state.view) !== JSON.stringify(v)) {
        // a step back onto the view the panel came from takes it off the Back stack; anything else starts a new one
        const top = state.stack[state.stack.length - 1]
        const back = state.open && top != null && JSON.stringify(top) === JSON.stringify(v)
        state = { open: true, view: v, stack: back ? state.stack.slice(0, -1) : [] }
        emit()
      }
    } else if (state.open) {
      state = { ...state, open: false }
      emit()
    }
  }
  const onNav = () => writeAddress()
  fromHash()
  window.addEventListener('popstate', fromHash)
  window.addEventListener('hashchange', fromHash)
  window.addEventListener(NAV_EVENT, onNav)
  return () => {
    window.removeEventListener('popstate', fromHash)
    window.removeEventListener('hashchange', fromHash)
    window.removeEventListener(NAV_EVENT, onNav)
  }
}

// ---------------------------------------------------------------- actions

function set(next: HelpState): void {
  state = next
  writeAddress(true)
  emit()
}

const focused = (): HTMLElement | null => {
  const a = typeof document === 'undefined' ? null : document.activeElement
  return a && a !== document.body ? (a as HTMLElement) : null
}

/** The element to give the focus back to when the panel closes (null: none known). */
export const helpOpener = (): HTMLElement | null => opener
/** True once after a close that must not move the focus (a jump to a setting puts it on the control). */
export function consumeSkipRestore(): boolean {
  const s = skipRestore
  skipRestore = false
  return s
}

/** Open the panel at a view (the list when none): what was shown before goes on the Back stack. */
export function openHelp(view: HelpView = { kind: 'list' }, from?: HTMLElement | null): void {
  if (!state.open) opener = from ?? focused()
  const same = JSON.stringify(state.view) === JSON.stringify(view)
  const stack = state.open && !same ? [...state.stack, state.view].slice(-30) : state.open ? state.stack : []
  set({ open: true, view, stack })
}
export const openTopic = (id: string, from?: HTMLElement | null): void => openHelp({ kind: 'topic', id }, from)
export const openSetting = (key: string, from?: HTMLElement | null): void => openHelp({ kind: 'setting', key }, from)

export function closeHelp(opts: { restoreFocus?: boolean } = {}): void {
  if (!state.open) return
  skipRestore = opts.restoreFocus === false
  set({ ...state, open: false, stack: [] })
}

export function toggleHelp(): void {
  if (state.open) closeHelp()
  else openHelp()
}

export function helpBack(): void {
  if (!state.open) return
  const stack = state.stack.slice(0, -1)
  const view = state.stack[state.stack.length - 1] ?? { kind: 'list' as const }
  set({ open: true, view, stack })
}

/** Tests: back to a closed panel, no listeners. */
export function resetHelp(): void {
  state = CLOSED
  opener = null
  skipRestore = false
  forgetHelp()
  emit()
}

// ---------------------------------------------------------------- the calls (cached; a failure is not kept)

let topicsP: Promise<TopicInfo[]> | null = null
let indexP: Promise<IndexTopic[]> | null = null
const bodies = new Map<string, Promise<TopicBody>>()
const settings = new Map<string, Promise<SettingHelp | null>>()

export function forgetHelp(): void {
  topicsP = null
  indexP = null
  bodies.clear()
  settings.clear()
}

function keep<T>(map: Map<string, Promise<T>>, key: string, make: () => Promise<T>): Promise<T> {
  let p = map.get(key)
  if (!p) {
    p = make().catch((e: unknown) => {
      map.delete(key)
      throw e
    })
    map.set(key, p)
  }
  return p
}

export function fetchTopics(): Promise<TopicInfo[]> {
  topicsP ??= getJson<{ topics: TopicInfo[] }>('/api/v1/help/topics').then(
    (r) => r.topics ?? [],
    (e: unknown) => {
      topicsP = null
      throw e
    }
  )
  return topicsP
}

export function fetchIndex(): Promise<IndexTopic[]> {
  indexP ??= getJson<{ topics: IndexTopic[] }>('/api/v1/help/index').then(
    (r) => r.topics ?? [],
    (e: unknown) => {
      indexP = null
      throw e
    }
  )
  return indexP
}

export const fetchTopic = (id: string): Promise<TopicBody> =>
  keep(bodies, id, () => getJson<TopicBody>(`/api/v1/help/topics/${encodeURIComponent(id)}`))

/** A setting's long text; null when the server has none yet (404). */
export const fetchSetting = (key: string): Promise<SettingHelp | null> =>
  keep(settings, key, () =>
    getJson<SettingHelp>(`/api/v1/help/settings/${encodeURIComponent(key)}`).catch((e: unknown) => {
      if (e && typeof e === 'object' && (e as { status?: number }).status === 404) return null
      throw e
    })
  )
