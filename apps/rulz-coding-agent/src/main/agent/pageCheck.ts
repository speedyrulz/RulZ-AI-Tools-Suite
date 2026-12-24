// check_page: opens a page of the owner's app in a hidden browser window and reports errors and
// what it shows. This file holds the parts that don't need Electron (which page, and the report).
import { promises as fs } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, resolve } from 'node:path'
import { pathToFileURL, fileURLToPath } from 'node:url'
import type { EncodedImage } from './imageProcess'
import { resolveInProject, unquotePath } from './pathGuard'

export interface PageTarget {
  /** Address loaded in the hidden window. */
  url: string
  /** Pages may only move to addresses that start with this (same server, or the project folder). */
  allowedPrefix: string
  /**
   * A coding practice task's folder: the page may then load nothing but files whose real path is inside it (no
   * address of any kind, not even on this computer, and no file outside), and runs no workers. Unset for ordinary checks.
   */
  practiceFolder?: string
}

export interface PageMessage {
  level: 'error' | 'warning'
  message: string
  source?: string
  line?: number
  /** The step (1-based) after which it appeared; 0 or missing: while the page loaded. */
  step?: number
}

/**
 * One step of trying out a page (check_page's `actions`). A stable, documented shape: step lists may
 * be saved to disk and run again later.
 * - click: `target` is a button, link or field.
 * - type: replaces the text of the field `target` with `text` (up to 2,000 characters).
 * - select: picks the option of the list `target` whose visible text or value is `text`.
 * - press: presses the key `text` (one of PAGE_KEYS), in `target` when given, else where the focus is.
 * - wait: waits `seconds` (0 to 10).
 * - reload: reloads the page; what the page saved (storage, cookies) is kept within one check.
 * A target is a label from the report's "Buttons and fields" line, optionally with `#N` or `near "text"`
 * to pick one of several, or a CSS selector.
 */
export interface PageAction {
  do: PageActionKind
  target?: string
  text?: string
  seconds?: number
}

export const PAGE_ACTION_KINDS = ['click', 'type', 'select', 'press', 'wait', 'reload'] as const
export type PageActionKind = (typeof PAGE_ACTION_KINDS)[number]
export const PAGE_KEYS = ['Enter', 'Escape', 'Tab', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Backspace', 'Space'] as const
export const MAX_PAGE_ACTIONS = 20
export const MAX_TYPE_TEXT = 2000
export const MAX_WAIT_STEP_SECONDS = 10

/** What one step did. */
export interface PageStepResult {
  action: PageAction
  status: 'done' | 'failed' | 'not run'
  /** The control it acted on, as the report names it (`button "Add"`). */
  what?: string
  /** Why it failed. */
  error?: string
  /** Extra facts: the page moved, what a field shows now. */
  notes?: string[]
}

/** A pop-up (alert, confirm, prompt, a "Leave site?" question, a print or a file dialog) the page opened; it was answered without showing anything. */
export interface PagePopup {
  kind: 'alert' | 'confirm' | 'prompt' | 'leave' | 'print' | 'file'
  message: string
  /** What it was answered (confirm: OK; prompt: its default text or nothing). */
  answer?: string
  step?: number
}

/** A link, redirect, frame, window or request that was stopped. */
export interface PageBlocked {
  kind: 'link' | 'redirect' | 'frame' | 'window' | 'request'
  url: string
  method?: string
  step?: number
}

export interface PageReport {
  url: string
  title: string
  /** HTTP status of the page itself (web servers only). */
  status?: number
  /** Why the page didn't load at all. */
  loadError?: string
  /** The page froze or its window crashed. */
  crashed?: string
  messages: PageMessage[]
  failedRequests: { url: string; problem: string }[]
  text: string
  controls: string[]
  /** Images, canvases, videos and drawings on the page. */
  visuals: number
  /** Steps run in the page (only when check_page was given actions). */
  steps?: PageStepResult[]
  /** Text lines that appeared or went away between before the first step and after the last. */
  changes?: { appeared: string[]; disappeared: string[] }
  popups?: PagePopup[]
  blocked?: PageBlocked[]
  /** A picture of the page after the steps, already scaled down (only when check_page was asked for one). */
  screenshot?: EncodedImage
  /** Why no screenshot was made when one was asked for. */
  screenshotProblem?: string
}

export const LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\]|0\.0\.0\.0)$/i

/** Most places where a "?" or "#" in a page's path is tried as the end of the file's name. */
const MAX_PATH_CUTS = 20

/**
 * The file part of a page the model gave as a path (or file: address), and its "?query" and "#route" (`tail`, or '').
 * "#" is allowed in file and folder names ("C# shop"), and a route has slashes of its own ("index.html#/cart"), so the
 * longest part that is a file in the project is the file. When none is, `path` is only the name to say so about.
 * Checks nothing for the caller: `path` must still go through resolveInProject.
 */
export async function splitPagePath(root: string, raw: string): Promise<{ path: string; tail: string }> {
  if (/^file:/i.test(raw)) {
    const url = new URL(raw)
    return { path: fileURLToPath(url), tail: url.search + url.hash }
  }
  const cuts = [...raw.matchAll(/[?#]/g)].map((m) => m.index).filter((i) => i > 0)
  const ends = [raw.length, ...cuts.slice(0, MAX_PATH_CUTS).reverse()]
  if (ends.length === 1) return { path: raw, tail: '' }
  for (const end of ends) {
    // A part outside the project is refused by its path alone, before the file system is asked about it.
    const found = await resolveInProject(root, raw.slice(0, end)).catch(() => null)
    const st = found && (await fs.stat(found.abs).catch(() => null))
    if (st?.isFile()) return { path: raw.slice(0, end), tail: raw.slice(end) }
  }
  const end = ends.find((e) => /\.html?$/i.test(raw.slice(0, e))) ?? ends[ends.length - 1]
  return { path: raw.slice(0, end), tail: raw.slice(end) }
}

/** Works out which page to open: a local web address, or an HTML file in the project. */
export async function pageTarget(root: string, input: unknown): Promise<PageTarget> {
  const raw = typeof input === 'string' ? unquotePath(input) : ''
  if (!raw) throw new Error('Give the page to check: a local address like "http://localhost:5173" or an HTML file in the project like "index.html".')
  if (/^https?:\/\//i.test(raw)) {
    let url: URL
    try {
      url = new URL(raw)
    } catch {
      throw new Error(`"${raw}" is not a valid web address.`)
    }
    if (!LOCAL_HOST.test(url.hostname)) {
      throw new Error(`check_page only opens the owner's own app: addresses on this computer (localhost) or HTML files in the project. "${raw}" is on the internet.`)
    }
    if (url.hostname === '0.0.0.0') url.hostname = 'localhost'
    return { url: url.href, allowedPrefix: `${url.origin}/` }
  }
  const { path, tail } = await splitPagePath(root, raw)
  const target = await resolveInProject(root, path)
  const st = await fs.stat(target.abs).catch(() => null)
  if (!st?.isFile()) throw new Error(`"${target.rel || raw}" is not a file in the project. Give an HTML file like "index.html", or a local address like "http://localhost:5173".`)
  return { url: new URL(pathToFileURL(target.abs).href + tail).href, allowedPrefix: pathToFileURL(root).href.replace(/\/?$/, '/') }
}

/**
 * True when `url` is a file: URL whose real path is inside `folder`'s real path (for a file that isn't there: the real
 * path of its nearest existing folder plus the rest). Short (8.3) and long names of the same folder are the same folder.
 */
export async function fileUrlInside(url: string, folder: string): Promise<boolean> {
  const path = localFilePath(url)
  return !!path && (await insideFolder(folder, path))
}

/** A path with a Windows short (8.3) name in it, like RUNNER~1: only the file system can say what it stands for. */
const hasShortName = (p: string): boolean => /~\d/.test(p)

/** The real path of `p`, or for a path that isn't there, the real path of its nearest existing folder plus the rest. */
async function realOfNearest(p: string): Promise<string> {
  let base = resolve(p)
  const rest: string[] = []
  for (;;) {
    const real = await fs.realpath(base).catch(() => null)
    if (real) return rest.length ? join(real, ...rest.reverse()) : real
    const up = dirname(base)
    if (up === base) return resolve(p)
    rest.push(basename(base))
    base = up
  }
}

/**
 * `path` is inside `folder`: by path first, with no file system call (a network path is refused outright, and so is a
 * path outside unless a short 8.3 name could hide that it is the same folder), then by real paths (links leading out).
 */
async function insideFolder(folder: string, path: string): Promise<boolean> {
  if (isNetworkPath(folder) || isNetworkPath(path)) return false
  if (!lexicallyInside(folder, path) && !hasShortName(folder) && !hasShortName(path)) return false
  return lexicallyInside(await realOfNearest(folder), await realOfNearest(path))
}

/** A UNC or other network path (\\host\share, //host/share): never opened by a practice page. */
const isNetworkPath = (p: string): boolean => /^[\\/]{2}/.test(p)

/** A file: URL on another computer (file://host/share, file:////host/share): only asking for it can send that computer the owner's Windows sign-in. */
export function isNetworkFileUrl(url: string): boolean {
  if (!/^file:/i.test(url)) return false
  try {
    const u = new URL(url)
    if (u.host !== '' && u.host.toLowerCase() !== 'localhost') return true
    return isNetworkPath(u.pathname) || isNetworkPath(u.pathname.replace(/%2f/gi, '/').replace(/%5c/gi, '\\'))
  } catch {
    return true
  }
}

/** The local path of a file: URL with no host, or null (another scheme, a host, a network path, a bad URL). */
function localFilePath(url: string): string | null {
  try {
    const u = new URL(url)
    if (u.protocol !== 'file:' || (u.host !== '' && u.host.toLowerCase() !== 'localhost')) return null
    const path = fileURLToPath(u)
    return isNetworkPath(path) ? null : path
  } catch {
    return null
  }
}

/** `p` is `root` or inside it, by path alone (case ignored on Windows). */
function lexicallyInside(root: string, p: string): boolean {
  const a = process.platform === 'win32' ? resolve(root).toLowerCase() : resolve(root)
  const b = process.platform === 'win32' ? resolve(p).toLowerCase() : resolve(p)
  const rel = relative(a, b)
  return rel === '' || (!rel.startsWith('..') && !isAbsolute(rel))
}

/**
 * For a coding practice task: why this page may not be opened, or null when it is a file whose real
 * path is inside the task's folder. Any address (localhost included: another app or server on this
 * computer) and any file outside the folder is refused.
 */
export async function practicePageRefusal(root: string, input: unknown): Promise<string | null> {
  const raw = typeof input === 'string' ? unquotePath(input) : ''
  if (!raw) return null
  if (/^[a-z][a-z0-9+.-]*:/i.test(raw) && !/^file:/i.test(raw) && !/^[a-z]:[\\/]/i.test(raw)) {
    return `"${raw}" is an address, not a file in this folder.`
  }
  const outside = `"${raw}" is not a file inside this folder.`
  try {
    const path = /^file:/i.test(raw) ? localFilePath(raw) : (await splitPagePath(root, raw)).path
    // By path first (no file system call for a network path or a plain outside path), then by real paths.
    if (!path || !(await insideFolder(root, isAbsolute(path) ? path : resolve(root, path)))) return outside
    const target = await resolveInProject(root, path)
    if (!(await insideFolder(root, target.abs))) return outside
    return null
  } catch {
    return outside
  }
}

export const clip = (s: string, n: number): string => (s.length > n ? `${s.slice(0, n)}…` : s)
const MAX_TEXT = 3000
const MAX_LINES = 15

/** What a report calls what was tried out: check_page's page, or check_app's window in the app. */
export interface ReportWords {
  tool: string
  /** "page" or "window". */
  thing: string
  /** Where errors come from: "page" or "app". */
  whole: string
  /** What the next call starts from. */
  again: string
}
const PAGE_WORDS: ReportWords = { tool: 'check_page', thing: 'page', whole: 'page', again: 'starts again from a fresh page' }

function where(m: PageMessage): string {
  if (!m.source) return ''
  const file = m.source.split(/[\\/]/).pop()?.replace(/[?#].*$/, '') || m.source
  return ` (${file}${m.line ? `:${m.line}` : ''})`
}

/** True when the report shows something is wrong with the page. */
export function pageHasProblems(r: PageReport): boolean {
  return !!(r.loadError || r.crashed || (r.status && r.status >= 400) || r.failedRequests.length || r.messages.some((m) => m.level === 'error'))
}

/** True when check_page should be reported as failed: a problem with the page, or a step that failed. */
export function pageCheckFailed(r: PageReport): boolean {
  return pageHasProblems(r) || !!r.steps?.some((s) => s.status === 'failed')
}

const quote = (s: string, n = 60): string => `"${clip(s, n)}"`

/**
 * A step in plain words: `type "milk" in field (text) "New item"`. `what` is the control it was found to be. `whole`:
 * its texts are not shortened (for a question that has to be complete).
 */
export function describePageAction(a: PageAction, what?: string, thing = 'page', whole = false): string {
  const on = what || (a.target ? quote(a.target, whole ? Infinity : 80) : `the ${thing}`)
  const text = quote(a.text ?? '', whole ? Infinity : undefined)
  switch (a.do) {
    case 'click':
      return `click ${on}`
    case 'type':
      return `type ${text} in ${on}`
    case 'select':
      return `select ${text} in ${on}`
    case 'press':
      return `press ${a.text ?? ''}${a.target || what ? ` in ${on}` : ''}`
    case 'wait':
      return `wait ${a.seconds ?? 1} second${a.seconds === 1 ? '' : 's'}`
    case 'reload':
      return `reload the ${thing}`
  }
}

function blockedLine(b: PageBlocked): string {
  const url = clip(b.url, 200)
  if (b.kind === 'link') return `a link to ${url} was blocked: check_page only follows links on the same server or in the project folder`
  if (b.kind === 'redirect') return `a redirect to ${url} was blocked: check_page only follows addresses on the same server or in the project folder`
  if (b.kind === 'frame') return `a frame showing ${url} was blocked: check_page only shows pages on the same server or in the project folder in frames`
  if (b.kind === 'window') return `a new window for ${url} was blocked: check_page doesn't open new windows`
  return `sending data to ${url}${b.method ? ` (${b.method})` : ''} was blocked: in check_page the page may not send data to the internet`
}

function popupLine(p: PagePopup, w: ReportWords): string {
  if (p.kind === 'leave') return 'a "Leave site?" question (beforeunload) was answered Leave without showing it'
  if (p.kind === 'print') return `the ${w.thing} asked to print (window.print): the print dialog was not shown and nothing was printed`
  if (p.kind === 'file') return `the ${w.thing} opened a file dialog: it was not shown and no file was chosen`
  const answer = p.kind === 'alert' ? '' : p.kind === 'confirm' ? ' (answered OK)' : ` (answered ${p.answer ? quote(p.answer) : 'with nothing'})`
  return `pop-up message (${p.kind}): ${quote(p.message, 200)}${answer}`
}

const MAX_CHANGE_LINES = 30
const MAX_CHANGE_CHARS = 2000

/** Lines of text that appeared and went away between two snapshots (each line counted as often as it occurs). */
export function textChanges(before: string, after: string): { appeared: string[]; disappeared: string[] } {
  const split = (t: string): string[] => t.split('\n').map((l) => l.replace(/\s+/g, ' ').trim()).filter(Boolean)
  const count = (ls: string[]): Map<string, number> => {
    const m = new Map<string, number>()
    for (const l of ls) m.set(l, (m.get(l) ?? 0) + 1)
    return m
  }
  const b = split(before)
  const a = split(after)
  const bc = count(b)
  const ac = count(a)
  const appeared: string[] = []
  const disappeared: string[] = []
  for (const l of a) {
    const n = bc.get(l) ?? 0
    if (n > 0) bc.set(l, n - 1)
    else appeared.push(l)
  }
  for (const l of b) {
    const n = ac.get(l) ?? 0
    if (n > 0) ac.set(l, n - 1)
    else disappeared.push(l)
  }
  return { appeared, disappeared }
}

function changeLines(c: { appeared: string[]; disappeared: string[] }, w: ReportWords): string[] {
  if (!c.appeared.length && !c.disappeared.length) return [`Nothing ${w.thing === 'page' ? 'on' : 'in'} the ${w.thing} changed: its text is the same as before the first step.`]
  const all = [...c.appeared.map((l) => `+ ${clip(l, 200)}`), ...c.disappeared.map((l) => `- ${clip(l, 200)}`)]
  const out: string[] = []
  let chars = 0
  for (const l of all) {
    if (out.length >= MAX_CHANGE_LINES || chars + l.length > MAX_CHANGE_CHARS) {
      out.push(`…and ${all.length - out.length} more changed lines`)
      break
    }
    out.push(l)
    chars += l.length
  }
  return ['("+" appeared, "-" went away)', ...out]
}

function stepLines(r: PageReport, w: ReportWords): string[] {
  const steps = r.steps ?? []
  const lines = [`\nSteps (${steps.length}):`]
  steps.forEach((s, i) => {
    const n = i + 1
    const result = s.status === 'done' ? 'done' : s.status === 'failed' ? `failed: ${s.error ?? 'unknown problem'}` : 'not run'
    lines.push(`${n}. ${describePageAction(s.action, s.what, w.thing)}: ${result}`)
    for (const note of s.notes ?? []) lines.push(`   - ${note}`)
    for (const p of r.popups ?? []) if (p.step === n) lines.push(`   - ${popupLine(p, w)}`)
    for (const b of r.blocked ?? []) if (b.step === n) lines.push(`   - ${blockedLine(b)}`)
    const errors = r.messages.filter((m) => m.level === 'error' && m.step === n).length
    if (errors) lines.push(`   - ${errors} new error${errors === 1 ? '' : 's'} in the ${w.whole} (listed below)`)
  })
  if (steps.some((s) => s.status === 'failed')) lines.push(`The steps after a failed step were not run. Each ${w.tool} call ${w.again}.`)
  return lines
}

/** The report as text for the model. */
export function formatPageReport(r: PageReport): string {
  const lines: string[] = []
  if (r.loadError) {
    lines.push(`The page did not load: ${r.loadError}`)
    if (/ERR_CONNECTION_REFUSED/i.test(r.loadError)) lines.push('Nothing is answering at that address. Start the server first (start_background_command) and check its output for the address it uses.')
    if (r.steps?.length) lines.push('None of the steps were run.')
    return lines.join('\n')
  }
  lines.push(`Opened ${r.url}${r.status ? ` (status ${r.status})` : ''}. Title: ${r.title ? `"${clip(r.title, 120)}"` : '(none)'}`)
  lines.push(...whatHappened(r), ...whatItShows(r))
  return lines.join('\n')
}

/** The part of a report about the steps, the errors and what was stopped. */
export function whatHappened(r: PageReport, w: ReportWords = PAGE_WORDS): string[] {
  const lines: string[] = []
  const withSteps = !!r.steps?.length
  if (r.crashed) lines.push(`Problem: ${r.crashed}`)

  if (withSteps) {
    lines.push(...stepLines(r, w))
    if (r.changes) lines.push(`\nWhat changed ${w.thing === 'page' ? 'on' : 'in'} the ${w.thing}:`, ...changeLines(r.changes, w))
  }
  // Without steps, or before the first one: while the page loaded.
  const loadPopups = (r.popups ?? []).filter((p) => !withSteps || !p.step)
  const loadBlocked = (r.blocked ?? []).filter((b) => !withSteps || !b.step)

  const when = (m: PageMessage): string => (!withSteps ? '' : m.step ? ` (after step ${m.step})` : ` (while the ${w.thing} loaded)`)
  const errors = r.messages.filter((m) => m.level === 'error')
  const warnings = r.messages.filter((m) => m.level === 'warning')
  if (errors.length) {
    lines.push(`\nErrors in the ${w.whole} (${errors.length}):`)
    for (const m of errors.slice(0, MAX_LINES)) lines.push(`- ${clip(m.message, 500)}${where(m)}${when(m)}`)
    if (errors.length > MAX_LINES) lines.push(`- …and ${errors.length - MAX_LINES} more`)
  } else lines.push(`${withSteps ? '\n' : ''}No errors in the ${w.whole}.`)
  if (warnings.length) {
    lines.push(`\nWarnings (${warnings.length}):`)
    for (const m of warnings.slice(0, 5)) lines.push(`- ${clip(m.message, 300)}${where(m)}${when(m)}`)
  }
  if (r.failedRequests.length) {
    lines.push(`\nFiles or requests that failed to load (${r.failedRequests.length}):`)
    for (const f of r.failedRequests.slice(0, MAX_LINES)) lines.push(`- ${clip(f.url, 200)}: ${f.problem}`)
  }
  if (loadPopups.length) {
    lines.push(`\nPop-ups ${withSteps ? `while the ${w.thing} loaded` : `the ${w.thing} opened`} (answered without showing them):`)
    for (const p of loadPopups.slice(0, MAX_LINES)) lines.push(`- ${popupLine(p, w)}`)
  }
  if (loadBlocked.length) {
    lines.push(`\nBlocked${withSteps ? ` while the ${w.thing} loaded` : ''}:`)
    for (const b of loadBlocked.slice(0, MAX_LINES)) lines.push(`- ${blockedLine(b)}`)
  }
  return lines
}

/** The part of a report with the text, buttons and fields. `when`: what the reader is told about the moment it is from. */
export function whatItShows(r: PageReport, w: ReportWords = PAGE_WORDS, when = r.steps?.length ? ' after the steps' : ''): string[] {
  const lines: string[] = []
  const text = r.text.replace(/\n{3,}/g, '\n\n').trim()
  if (text) lines.push(`\nWhat the ${w.thing} shows${when} (its text):\n${clip(text, MAX_TEXT)}`)
  if (r.controls.length) lines.push(`\nButtons and fields: ${r.controls.slice(0, 40).join(', ')}${r.controls.length > 40 ? ', …' : ''}`)
  if (r.visuals) lines.push(`Images and drawings ${w.thing === 'page' ? 'on' : 'in'} the ${w.thing}: ${r.visuals}`)
  if (!text && !r.visuals && !r.controls.length) lines.push(`\nThe ${w.thing} looks empty: no text, buttons or images are visible. Something probably went wrong (check the errors above, or the script that builds the ${w.thing}).`)
  return lines
}

/**
 * Runs inside the page to describe what it shows. Kept as a string so it doesn't depend on how
 * the bundler transforms functions.
 */
export const PAGE_SNAPSHOT_SCRIPT = `(() => {
  const visible = (el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' }
  const label = (el) => (el.getAttribute('aria-label') || el.innerText || el.value || el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('name') || '').trim().replace(/\\s+/g, ' ').slice(0, 60)
  const controls = []
  for (const el of document.querySelectorAll('button, a[href], input, select, textarea, [role=button]')) {
    if (!visible(el) || controls.length >= 60) continue
    const tag = el.tagName.toLowerCase()
    const kind = tag === 'input' ? 'field (' + (el.type || 'text') + ')' : tag === 'a' ? 'link' : tag === 'select' ? 'list' : tag === 'textarea' ? 'text box' : 'button'
    const name = label(el)
    controls.push(name ? kind + ' "' + name + '"' : kind)
  }
  const visuals = [...document.querySelectorAll('img, canvas, svg, video')].filter(visible).length
  return { title: document.title || '', text: document.body ? document.body.innerText.slice(0, 20000) : '', controls, visuals }
})()`

// ---- Trying out the page: steps (check_page `actions`) ----

const KEY_ALIASES: Record<string, (typeof PAGE_KEYS)[number]> = {
  esc: 'Escape',
  return: 'Enter',
  up: 'ArrowUp',
  down: 'ArrowDown',
  left: 'ArrowLeft',
  right: 'ArrowRight',
  spacebar: 'Space',
  ' ': 'Space'
}

function pageKey(raw: unknown): (typeof PAGE_KEYS)[number] | null {
  if (typeof raw !== 'string') return null
  if (raw === ' ') return 'Space'
  const k = raw.trim().toLowerCase()
  return PAGE_KEYS.find((p) => p.toLowerCase() === k) ?? KEY_ALIASES[k] ?? null
}

const STEP_SHAPE =
  'Each step is an object like {"do": "click", "target": "Add to cart"}, {"do": "type", "target": "New item", "text": "milk"}, ' +
  '{"do": "select", "target": "Colour", "text": "Red"}, {"do": "press", "text": "Enter"}, {"do": "wait", "seconds": 1} or {"do": "reload"}.'

/**
 * Reads check_page's `actions`: a list of steps (or the same list as JSON text, or one step on its own).
 * Missing or empty: no steps. Returns plain-English errors the model can act on.
 */
export function parsePageActions(input: unknown): { actions: PageAction[] } | { error: string } {
  let raw = input
  if (raw === undefined || raw === null || raw === '') return { actions: [] }
  if (typeof raw === 'string') {
    try {
      raw = JSON.parse(raw)
    } catch {
      return { error: `"actions" must be a list of steps. ${STEP_SHAPE}` }
    }
  }
  if (raw && typeof raw === 'object' && !Array.isArray(raw)) raw = [raw]
  if (!Array.isArray(raw)) return { error: `"actions" must be a list of steps. ${STEP_SHAPE}` }
  if (raw.length > MAX_PAGE_ACTIONS) return { error: `"actions" has ${raw.length} steps; one check can run at most ${MAX_PAGE_ACTIONS}. Split it into a few checks, each testing one thing.` }
  const actions: PageAction[] = []
  for (let i = 0; i < raw.length; i++) {
    const n = i + 1
    const s = raw[i] as Record<string, unknown>
    if (!s || typeof s !== 'object' || Array.isArray(s)) return { error: `Step ${n} is not a step. ${STEP_SHAPE}` }
    const kind = String(s.do ?? s.action ?? s.type ?? '').trim().toLowerCase()
    if (!(PAGE_ACTION_KINDS as readonly string[]).includes(kind)) {
      return { error: `Step ${n}: "do" must be one of ${PAGE_ACTION_KINDS.join(', ')}${kind ? ` (it was "${kind.slice(0, 40)}")` : ''}. ${STEP_SHAPE}` }
    }
    const target = typeof s.target === 'string' ? s.target.trim() : typeof s.target === 'number' ? String(s.target) : ''
    const textRaw = s.text ?? s.value ?? s.key
    const text = typeof textRaw === 'string' ? textRaw : typeof textRaw === 'number' ? String(textRaw) : undefined
    if (target.length > 300) return { error: `Step ${n}: "target" is too long. Use the label of the button or field, or a short CSS selector.` }
    const needTarget = (what: string): { error: string } => ({ error: `Step ${n} (${kind}) needs a "target": the label of the ${what} as the report lists it under "Buttons and fields", or a CSS selector.` })
    switch (kind) {
      case 'click':
        if (!target) return needTarget('button, link or field')
        actions.push({ do: 'click', target })
        break
      case 'type':
        if (!target) return needTarget('field')
        if (text === undefined) return { error: `Step ${n} (type) needs a "text": what to type in the field (it replaces what the field holds; "" empties it).` }
        if (text.length > MAX_TYPE_TEXT) return { error: `Step ${n} (type): "text" is ${text.length} characters; at most ${MAX_TYPE_TEXT} can be typed in one step.` }
        actions.push({ do: 'type', target, text })
        break
      case 'select':
        if (!target) return needTarget('list')
        if (!text?.trim()) return { error: `Step ${n} (select) needs a "text": the visible text or value of the option to pick.` }
        actions.push({ do: 'select', target, text: text.trim() })
        break
      case 'press': {
        const key = pageKey(text)
        if (!key) return { error: `Step ${n} (press) needs a "text" naming the key: one of ${PAGE_KEYS.join(', ')}.` }
        actions.push(target ? { do: 'press', target, text: key } : { do: 'press', text: key })
        break
      }
      case 'wait': {
        const sec = s.seconds ?? s.wait_seconds ?? s.text
        const seconds = sec === undefined || sec === '' ? 1 : Number(sec)
        if (!Number.isFinite(seconds) || seconds < 0 || seconds > MAX_WAIT_STEP_SECONDS) return { error: `Step ${n} (wait): "seconds" must be a number from 0 to ${MAX_WAIT_STEP_SECONDS}.` }
        actions.push({ do: 'wait', seconds })
        break
      }
      case 'reload':
        actions.push({ do: 'reload' })
        break
    }
  }
  return { actions }
}

/** Whether check_page's arguments carry steps to run (valid ones). */
export function hasPageActions(args: Record<string, unknown>): boolean {
  const parsed = parsePageActions(args.actions)
  return 'actions' in parsed && parsed.actions.length > 0
}

/** A control on the page that a step's target may name (collected in the page). */
export interface PageCandidate {
  kind: string
  /** The label as the report shows it. */
  shown: string
  /** Every name it can be found by: the label, aria-label, placeholder, its <label>, name, id, title. */
  names: string[]
  /** Text next to it (its row), to tell several with the same label apart. */
  near: string
  /** The texts `near "text"` is compared with, one after the other, until one picks something (missing: only `near`). */
  nearby?: string[]
  visible: boolean
}

export interface PageCollected {
  controls: PageCandidate[]
  /** The target read as a CSS selector: `valid` false when it isn't one. */
  css: { valid: boolean; items: PageCandidate[] }
}

export type TargetChoice = { source: 'control' | 'css'; index: number; what: string } | { error: string }

const named = (c: PageCandidate): string => (c.shown ? `${c.kind} "${c.shown}"` : c.kind)
const unquote = (s: string): string => s.trim().replace(/^["'“”‘’]+|["'“”‘’]+$/g, '').trim()

/**
 * Finds the control a step's target names: a label from "Buttons and fields" (exactly, then ignoring
 * case), with `#N` or `near "text"` to pick one of several; else a CSS selector.
 */
export function resolveTarget(target: string, found: PageCollected): TargetChoice {
  const whole = target.trim()
  // The whole target is tried as a label first, so "Item #2" or "Stores near me" can be a button's own label.
  const plain = byLabel(whole, found)
  if (plain) return plain
  let base = whole
  let nth: number | undefined
  let near: string | undefined
  const num = /^(.*\S)\s+#(\d+)$/.exec(whole)
  const by = num ? null : /^(.*\S)\s+near\s+(.+)$/i.exec(whole)
  if (num) {
    base = num[1]
    nth = Number(num[2])
  } else if (by) {
    base = by[1]
    near = unquote(by[2])
  }
  const picked = base !== whole ? byLabel(base, found, nth, near) : null
  if (picked) return picked

  if (found.css.valid && found.css.items.length === 1) return { source: 'css', index: 0, what: named(found.css.items[0]) }
  if (found.css.valid && found.css.items.length > 1) {
    const list = found.css.items
      .slice(0, 10)
      .map((c, i) => `${i + 1}. ${named(c)}${c.near ? ` near "${c.near}"` : ''}`)
      .join('\n')
    return { error: `The CSS selector "${target}" matches ${found.css.items.length} elements; make it match only one.\n${list}` }
  }
  const labels = [...new Set(found.controls.filter((c) => c.visible).map(named))]
  const have = labels.length
    ? `The buttons and fields are: ${labels.slice(0, 40).join(', ')}${labels.length > 40 ? ', …' : ''}.`
    : 'The page has no buttons or fields that can be seen.'
  const shown = splitKind(base).label || target
  return { error: `There is no button, link or field called "${shown}" on the page. ${have} Use one of these labels, or a CSS selector like "#save" or "form button".` }
}

/** `button "Add"` (copied whole from the report) → kind and label; anything else is the label, without quotes. */
function splitKind(text: string): { kind?: string; label: string } {
  const typed = /^(button|link|list|text box|field(?:\s*\([^)]*\))?)\s+"(.*)"$/i.exec(text.trim())
  return typed ? { kind: typed[1].toLowerCase().replace(/\s*\(.*$/, ''), label: typed[2] } : { label: unquote(text) }
}

/** The control a label names, with `nth` / `near` to pick one of several; null when no control has that label. */
function byLabel(text: string, found: PageCollected, nth?: number, near?: string): TargetChoice | null {
  const { kind, label } = splitKind(text)
  const pool = found.controls.map((c, index) => ({ c, index })).filter((x) => !kind || x.c.kind.toLowerCase().startsWith(kind))
  const lower = label.toLowerCase()
  let matches = pool.filter((x) => x.c.names.includes(label))
  if (!matches.length) matches = pool.filter((x) => x.c.names.some((n) => n.toLowerCase() === lower))

  if (label && matches.length) {
    const vis = matches.filter((x) => x.c.visible)
    if (!vis.length) return { error: `"${label}" is on the page but hidden, so a person couldn't use it. Something may need to happen first to show it.` }
    const list = (xs: typeof vis): string =>
      xs
        .slice(0, 15)
        .map((x) => `${vis.indexOf(x) + 1}. ${named(x.c)}${x.c.near ? ` near "${x.c.near}"` : ''}`)
        .join('\n')
    const how = `Say which one, like "${label} #2" or '${label} near "some text next to it"'.`
    if (nth !== undefined) {
      if (nth < 1 || nth > vis.length) return { error: `There is no "${label}" #${nth}: there ${vis.length === 1 ? 'is 1' : `are ${vis.length}`}.\n${list(vis)}` }
      const x = vis[nth - 1]
      return { source: 'control', index: x.index, what: named(x.c) }
    }
    let pick = vis
    if (near) {
      const n = near.toLowerCase()
      const texts = (c: PageCandidate): string[] => c.nearby ?? [c.near]
      pick = []
      for (let i = 0; !pick.length && vis.some((x) => i < texts(x.c).length); i++) pick = vis.filter((x) => (texts(x.c)[i] ?? '').toLowerCase().includes(n))
      if (!pick.length) return { error: `None of the ${vis.length} "${label}" is near "${near}".\n${list(vis)}\n${how}` }
    }
    if (pick.length === 1) return { source: 'control', index: pick[0].index, what: named(pick[0].c) }
    return { error: `"${label}" matches ${pick.length} buttons or fields.\n${list(pick)}\n${how}` }
  }
  return null
}

/** Runs in the page: lists the controls a target may name (and keeps them for PAGE_ACT_SCRIPT). Call with the target. */
export const PAGE_COLLECT_SCRIPT = `(target) => {
  const squash = (s) => String(s || '').trim().replace(/\\s+/g, ' ')
  const visible = (el) => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el); return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' }
  const label = (el) => squash(el.getAttribute('aria-label') || el.innerText || el.value || el.getAttribute('placeholder') || el.getAttribute('title') || el.getAttribute('name') || '').slice(0, 60)
  const kind = (el) => { const tag = el.tagName.toLowerCase(); return tag === 'input' ? 'field (' + (el.type || 'text') + ')' : tag === 'a' ? 'link' : tag === 'select' ? 'list' : tag === 'textarea' ? 'text box' : tag === 'button' || el.getAttribute('role') === 'button' ? 'button' : tag }
  const names = (el) => {
    const out = [label(el)]
    for (const a of ['aria-label', 'placeholder', 'title', 'name', 'id']) { const v = el.getAttribute(a); if (v) out.push(squash(v)) }
    if (el.labels) for (const l of el.labels) out.push(squash(l.innerText))
    const by = el.getAttribute('aria-labelledby')
    if (by) for (const id of by.split(' ')) { const t = id && document.getElementById(id); if (t) out.push(squash(t.innerText)) }
    if (el.innerText) out.push(squash(el.innerText))
    return [...new Set(out.filter(Boolean))]
  }
  // The nearest text around the control, whatever it is. A saved check may name it, so it is still compared first.
  // Many controls share the same parents: each parent's text is read once per call, and cut once per label.
  const inner = new Map()
  const rests = new Map()
  const restOf = (p, own) => {
    if (!inner.has(p)) { inner.set(p, squash(p.innerText)); rests.set(p, new Map()) }
    const t = inner.get(p)
    const known = rests.get(p)
    if (!known.has(own)) known.set(own, squash(own ? t.split(own).join(' ') : t).slice(0, 80))
    return known.get(own)
  }
  const nearest = (el, own) => {
    let p = el.parentElement
    for (let i = 0; p && i < 6; i++, p = p.parentElement) {
      const rest = restOf(p, own)
      if (rest) return rest
    }
    return ''
  }
  const CONTROLS = 'button, a[href], input, select, textarea, [role=button]'
  /** Pieces of the page textOf may still look at: a huge page must not use up the step's time (what is left is found by nearest). */
  let budget = 100000
  /** The start of the text shown in p, without the parts \`skip\` says yes to. */
  const textOf = (p, skip) => {
    let out = ''
    let gap = false
    let last = null
    const walk = document.createTreeWalker(p, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, (n) => {
      if (n.nodeType === 1 && skip(n)) { gap = true; return NodeFilter.FILTER_REJECT }
      return NodeFilter.FILTER_ACCEPT
    })
    for (let n = walk.nextNode(); n && out.length < 200 && budget-- > 0; n = walk.nextNode()) {
      if (n.nodeType === 1) { if (n.tagName === 'BR') gap = true; continue }
      let box = n.parentElement
      if (!n.data.trim()) { if (n.data) gap = true; continue }
      if (!box.getClientRects().length || getComputedStyle(box).visibility === 'hidden') continue
      // Words of two cells or lines are kept apart; a word with a bold part stays whole.
      while (box !== p && getComputedStyle(box).display === 'inline') box = box.parentElement
      out += (gap || box !== last ? ' ' : '') + n.data
      gap = false
      last = box
    }
    return squash(out).slice(0, 80)
  }
  /**
   * The text of the control's row: the parts around it that hold no other control with the same label. Other buttons
   * and links in it (Edit beside Delete) tell nothing, so they count only when the row has no other text.
   */
  const near = (el, same) => {
    const control = (n) => n === el || n.matches(CONTROLS)
    let withControls = ''
    let p = el.parentElement
    for (let i = 0; p && i < 6 && !same.some((o) => o !== el && p.contains(o)); i++, p = p.parentElement) {
      const text = textOf(p, control)
      if (text) return text
      withControls = textOf(p, (n) => n === el) || withControls
    }
    if (withControls) return withControls
    for (let i = 0, q = el.parentElement; q && i < 6; i++, q = q.parentElement) {
      const text = textOf(q, control)
      if (text) return text
    }
    return ''
  }
  const describeAll = (list) => {
    const labels = list.map(label)
    const seen = list.map(visible)
    const groups = new Map()
    list.forEach((el, i) => { const k = labels[i].toLowerCase(); if (seen[i]) groups.set(k, [...(groups.get(k) || []), el]) })
    return list.map((el, i) => {
      const old = nearest(el, labels[i])
      const row = near(el, groups.get(labels[i].toLowerCase()) || []) || old
      return { kind: kind(el), shown: labels[i], names: names(el), near: row, nearby: [old, row], visible: seen[i] }
    })
  }
  const els = [...document.querySelectorAll(CONTROLS)].filter((el) => !(el.tagName === 'INPUT' && el.type === 'hidden')).slice(0, 300)
  window.__rulzControls = els
  window.__rulzCss = []
  let css = { valid: false, items: [] }
  try {
    const hits = [...document.querySelectorAll(target)].slice(0, 50)
    window.__rulzCss = hits
    css = { valid: true, items: describeAll(hits) }
  } catch (e) {}
  return { controls: describeAll(els), css }
}`

/**
 * Runs in the page: does one step on a control PAGE_COLLECT_SCRIPT found (or, for a key press with no
 * target, where the focus is). Call with { source: 'control' | 'css' | 'focus', index, action }.
 * Typing sets the value with the browser's own setter and sends input and change events, which works
 * with React's controlled inputs and doesn't need the window to have the keyboard focus.
 */
export const PAGE_ACT_SCRIPT = `(req) => {
  const a = req.action
  const squash = (s) => String(s || '').trim().replace(/\\s+/g, ' ')
  const short = (e) => {
    const tag = e.tagName.toLowerCase()
    const t = squash(e.getAttribute('aria-label') || e.innerText || '').slice(0, 50)
    const id = e.id ? '#' + e.id : e.classList && e.classList.length ? '.' + [...e.classList].slice(0, 2).join('.') : ''
    return tag + id + (t ? ' "' + t + '"' : '')
  }
  const fire = (el, type, init) => el.dispatchEvent(new Event(type, Object.assign({ bubbles: true }, init || {})))
  const textField = (el) => el.tagName === 'TEXTAREA' || (el.tagName === 'INPUT' && !['checkbox', 'radio', 'button', 'submit', 'reset', 'file', 'image', 'range', 'color', 'hidden'].includes(el.type))
  const setValue = (el, value) => {
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype
    Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, value)
    el.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: value }))
  }
  /** Whether pressing the topmost element reaches el: it is el, something in it, or its label (but not a link in the label). */
  const reaches = (top, el) => {
    if (top === el || el.contains(top)) return true
    const label = top.closest('label')
    return !!label && label.control === el && top.closest('label, a[href], button, input, select, textarea') === label
  }
  /** Where the last control unusable() said yes to can be pressed. */
  let spot = null
  /** Why a person couldn't use the control (hidden, disabled, covered, out of reach), or '' when they could. */
  const unusable = (el) => {
    // At once: a page with "scroll-behavior: smooth" would still be on its way there.
    el.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' })
    const r = el.getBoundingClientRect()
    const st = getComputedStyle(el)
    if (!(r.width > 0 && r.height > 0 && st.visibility !== 'hidden' && st.display !== 'none')) return 'it is not visible on the page'
    if (el.disabled || (el.getAttribute && el.getAttribute('aria-disabled') === 'true') || (el.closest && el.closest('fieldset:disabled'))) return 'it is disabled (greyed out), so it can\\'t be used yet'
    // Its middle, or that of one of its pieces: the middle of a link that wraps over two lines can be beside it.
    for (const b of [r, ...el.getClientRects()]) {
      if (!(b.width > 0 && b.height > 0)) continue
      const x = b.left + b.width / 2
      const y = b.top + b.height / 2
      const at = document.elementFromPoint(x, y)
      if (at && reaches(at, el)) { spot = { x, y }; return '' }
    }
    const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)
    if (!top) return 'its middle is outside the page\\'s window even after scrolling, so a person could not reach it'
    return 'it is covered by ' + short(top) + ', so a person could not click it'
  }
  let el = null
  if (req.source === 'focus') {
    el = document.activeElement && document.activeElement !== document.body ? document.activeElement : null
    const why = el ? unusable(el) : ''
    if (why) return { ok: false, error: why + ' (the control that has the focus: ' + short(el) + ')' }
  } else {
    const list = req.source === 'css' ? window.__rulzCss : window.__rulzControls
    el = list ? list[req.index] : null
    if (!el || !el.isConnected) return { ok: false, error: 'the page changed before this step could run, and the control is gone' }
    const why = unusable(el)
    if (why) return { ok: false, error: why }
  }
  const notes = []
  if (a.do === 'click') {
    const at = { bubbles: true, cancelable: true, composed: true, view: window, button: 0, clientX: spot.x, clientY: spot.y }
    el.dispatchEvent(new PointerEvent('pointerdown', Object.assign({ pointerType: 'mouse', isPrimary: true }, at)))
    el.dispatchEvent(new MouseEvent('mousedown', at))
    if (typeof el.focus === 'function') el.focus({ preventScroll: true })
    el.dispatchEvent(new PointerEvent('pointerup', Object.assign({ pointerType: 'mouse', isPrimary: true }, at)))
    el.dispatchEvent(new MouseEvent('mouseup', at))
    // Drawings (SVG) and other elements without click() get the click event itself.
    if (typeof el.click === 'function') el.click()
    else el.dispatchEvent(new MouseEvent('click', at))
    return { ok: true, notes }
  }
  if (a.do === 'type') {
    if (el.tagName === 'SELECT') return { ok: false, error: 'it is a list: use "select" to pick one of its options' }
    if (el.tagName === 'INPUT' && (el.type === 'checkbox' || el.type === 'radio')) return { ok: false, error: 'it is a checkbox or option button: use "click" to tick it' }
    if (el.isContentEditable) {
      el.focus()
      const range = document.createRange()
      range.selectNodeContents(el)
      const sel = getSelection()
      sel.removeAllRanges()
      sel.addRange(range)
      if (!document.execCommand('insertText', false, a.text)) { el.textContent = a.text; fire(el, 'input') }
      return { ok: true, notes }
    }
    if (!textField(el)) return { ok: false, error: 'it is not a field you can type in' }
    if (el.readOnly) return { ok: false, error: 'the field is read-only' }
    el.focus({ preventScroll: true })
    try { el.select() } catch (e) {}
    setValue(el, a.text)
    fire(el, 'change')
    if (el.value !== a.text) notes.push('after typing, the field shows "' + String(el.value).slice(0, 100) + '" (the page changed or limited the text)')
    return { ok: true, notes }
  }
  if (a.do === 'select') {
    if (el.tagName !== 'SELECT') return { ok: false, error: 'it is not a list: use "click" or "type" instead' }
    const want = a.text
    const opts = [...el.options]
    const opt = opts.find((o) => squash(o.text) === want) || opts.find((o) => o.value === want) || opts.find((o) => squash(o.text).toLowerCase() === want.toLowerCase())
    if (!opt) return { ok: false, error: 'it has no option "' + want + '". Its options are: ' + opts.slice(0, 30).map((o) => '"' + squash(o.text) + '"').join(', ') }
    if (opt.disabled) return { ok: false, error: 'the option "' + want + '" is disabled' }
    el.focus({ preventScroll: true })
    el.selectedIndex = opt.index
    fire(el, 'input')
    fire(el, 'change')
    return { ok: true, notes }
  }
  if (a.do === 'press') {
    const keys = { Enter: ['Enter', 'Enter', 13], Escape: ['Escape', 'Escape', 27], Tab: ['Tab', 'Tab', 9], ArrowUp: ['ArrowUp', 'ArrowUp', 38], ArrowDown: ['ArrowDown', 'ArrowDown', 40], ArrowLeft: ['ArrowLeft', 'ArrowLeft', 37], ArrowRight: ['ArrowRight', 'ArrowRight', 39], Backspace: ['Backspace', 'Backspace', 8], Space: [' ', 'Space', 32] }
    const k = keys[a.text]
    if (!k) return { ok: false, error: 'unknown key ' + a.text }
    if (el && req.source !== 'focus' && typeof el.focus === 'function') el.focus({ preventScroll: true })
    const t = el || document.body
    const ev = (type) => new KeyboardEvent(type, { key: k[0], code: k[1], keyCode: k[2], which: k[2], charCode: type === 'keypress' ? k[2] : 0, bubbles: true, cancelable: true, composed: true, view: window })
    const go = t.dispatchEvent(ev('keydown'))
    // A page can also refuse the key in keypress. As in a browser, that stops typing, sending a form and Enter on a
    // button; a link follows Enter from keydown, and Space presses a button from keyup, so those still happen.
    const typed = go && (a.text === 'Enter' || a.text === 'Space') ? t.dispatchEvent(ev('keypress')) : go
    if (go) {
      const clickable = t.tagName === 'BUTTON' || (t.tagName === 'A' && t.hasAttribute('href')) || (t.getAttribute && t.getAttribute('role') === 'button') || (t.tagName === 'INPUT' && ['button', 'submit', 'reset', 'checkbox', 'radio', 'image'].includes(t.type))
      if (a.text === 'Enter') {
        if (!typed && t.tagName !== 'A') {
          // refused by the page
        } else if (t.tagName === 'INPUT' && textField(t) && t.form) {
          // What a browser does: press the form's first submit button, or submit it when there is none.
          const btn = [...t.form.elements].find((e) => (e.tagName === 'BUTTON' && e.type === 'submit') || (e.tagName === 'INPUT' && (e.type === 'submit' || e.type === 'image')))
          if (btn) { if (!btn.disabled) btn.click() } else t.form.requestSubmit()
        } else if (clickable && !(t.tagName === 'INPUT' && (t.type === 'checkbox' || t.type === 'radio'))) t.click()
      } else if (a.text === 'Space') {
        if (clickable && t.tagName !== 'A') t.click()
        else if (typed && textField(t) && !t.readOnly) setValue(t, t.value + ' ')
      } else if (a.text === 'Tab') {
        const all = [...document.querySelectorAll('a[href], button, input, select, textarea, [tabindex]')].filter((e) => !e.disabled && e.tabIndex >= 0 && e.getBoundingClientRect().width > 0)
        const next = all[(all.indexOf(t) + 1) % Math.max(all.length, 1)]
        if (next) next.focus()
      } else if (a.text === 'Backspace') {
        if (textField(t) && !t.readOnly) setValue(t, t.value.slice(0, -1))
      } else if (t.tagName === 'SELECT' && a.text.startsWith('Arrow')) {
        const step = a.text === 'ArrowUp' || a.text === 'ArrowLeft' ? -1 : 1
        const i = Math.min(t.options.length - 1, Math.max(0, t.selectedIndex + step))
        if (i !== t.selectedIndex) { t.selectedIndex = i; fire(t, 'input'); fire(t, 'change') }
      }
    }
    t.dispatchEvent(ev('keyup'))
    if (req.source === 'focus' && el) notes.push('pressed in ' + short(el))
    return { ok: true, notes }
  }
  return { ok: false, error: 'unknown step' }
}`

/**
 * Runs in every frame before the page's own scripts. Replaces alert, confirm and prompt so they don't
 * block the hidden window (the window also answers real ones through the DevTools protocol, which
 * covers anything this misses), and print and the file pickers, whose system dialogs would show on the
 * owner's screen (the window catches the dialog of a file field itself); refuses service workers (they
 * would outlive the check) and WebRTC connections (they reach the internet past the request filter). Each event is logged to the console
 * with `token` in front, so the window can report it. confirm answers OK; prompt its default text.
 * Frames the page makes itself (about:blank) get the same: the protocol runs it in every new frame,
 * and as a backup it is applied when such a frame is added or the page reaches into it.
 */
export function popupScript(token: string): string {
  return `(() => {
  const log = console.debug.bind(console)
  const tell = (kind, message, answer) => log(${JSON.stringify(token)} + JSON.stringify({ kind, message: String(message === undefined ? '' : message).slice(0, 1000), answer }))
  const fix = (obj, name, value) => { try { Object.defineProperty(obj, name, { value, writable: false, configurable: false }) } catch (e) {} }
  const guard = (w) => {
    try {
      if (!w || w.__rulzPopups) return
      fix(w, '__rulzPopups', true)
      // Plain assignments: a page may have a \`function confirm\`, \`const prompt\` or \`function print\` of its own, which a
      // fixed one would break. The browser's own are out of reach once replaced, also after a delete.
      w.alert = function alert(message) { tell('alert', message) }
      w.confirm = function confirm(message) { tell('confirm', message, 'OK'); return true }
      w.prompt = function prompt(message, value) { const answer = value === undefined || value === null ? '' : String(value); tell('prompt', message, answer); return answer }
      // The events a page may wait for around printing are still sent.
      const printed = () => { tell('print', ''); for (const type of ['beforeprint', 'afterprint']) w.dispatchEvent(new w.Event(type)) }
      w.print = function print() { printed() }
      const exec = w.Document.prototype.execCommand
      w.Document.prototype.execCommand = function execCommand(name) { if (String(name).toLowerCase() !== 'print') return exec.apply(this, arguments); printed(); return true }
      // As if the person closed the dialog without choosing.
      for (const name of ['showOpenFilePicker', 'showSaveFilePicker', 'showDirectoryPicker']) if (name in w) w[name] = function () { tell('file', ''); return Promise.reject(new w.DOMException('The user aborted a request.', 'AbortError')) }
      const refuse = function RTCPeerConnection() { tell('webrtc', 'RTCPeerConnection'); throw new w.DOMException('check_page does not allow WebRTC connections', 'NotAllowedError') }
      for (const name of ['RTCPeerConnection', 'webkitRTCPeerConnection']) if (name in w) fix(w, name, refuse)
      if (w.ServiceWorkerContainer) fix(w.ServiceWorkerContainer.prototype, 'register', function register(url) { tell('serviceworker', String(url)); return Promise.reject(new w.DOMException('check_page does not allow service workers', 'SecurityError')) })
      for (const [type, prop] of [[w.HTMLIFrameElement, 'contentWindow'], [w.HTMLIFrameElement, 'contentDocument'], [w.HTMLFrameElement, 'contentWindow'], [w.HTMLObjectElement, 'contentWindow']]) {
        const d = type && Object.getOwnPropertyDescriptor(type.prototype, prop)
        if (!d || !d.get) continue
        const get = d.get
        Object.defineProperty(type.prototype, prop, { configurable: false, enumerable: d.enumerable, get() { const v = get.call(this); try { guard(prop === 'contentDocument' ? v && v.defaultView : v) } catch (e) {} return v } })
      }
    } catch (e) {}
  }
  guard(window)
  // Frames put into the page are guarded as they arrive too (reading contentWindow runs the getter above).
  // The window also runs this whole script in every new frame, blank ones included, through the DevTools protocol.
  try {
    const touch = (n) => { try { void n.contentWindow } catch (e) {} }
    new MutationObserver((list) => {
      for (const m of list) for (const n of m.addedNodes) {
        if (n.nodeType !== 1) continue
        if (/^(IFRAME|FRAME|OBJECT)$/.test(n.tagName)) touch(n)
        else for (const x of n.querySelectorAll('iframe, frame, object')) touch(x)
      }
    }).observe(document, { childList: true, subtree: true })
  } catch (e) {}
})()`
}
