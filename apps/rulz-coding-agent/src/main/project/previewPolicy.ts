// What the preview window (previewWindow.ts) lets a page do. Pure rules and file checks, no Electron import.
// The page is written by an AI and may be hostile, so everything here refuses what it does not know.
//
// A page that is a file in the project is NOT opened as a file: address. Electron's request filter (webRequest) and its
// protocol handlers do not see what a worker loads from a file: page (checked on Electron 44: fetch, importScripts and
// import() in a worker all reach any file on the computer), so nothing could keep such a page inside its folder. It is
// served from an address of our own instead, rulz-preview://app/. Chromium gives that address no right to any file,
// in no kind of frame or worker, and every file it does get goes through findProjectFile below.
import { createHash } from 'node:crypto'
import { constants, promises as fs, realpath as realpathCb } from 'node:fs'
import { dirname, extname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { LOCAL_HOST } from '../agent/pageCheck'
import { isInside } from '../agent/pathGuard'
import { fixedExcludeOf } from '../github/secrets'
import { wellFormed } from '../rulz/wellFormed'
import { isBlockedName } from './projectFiles'

export const PREVIEW_SCHEME = 'rulz-preview'
const PREVIEW_HOST = 'app'
export const PREVIEW_ORIGIN = `${PREVIEW_SCHEME}://${PREVIEW_HOST}`

/** What the preview was asked to show. */
export type PreviewTarget = { kind: 'file'; rel: string } | { kind: 'server'; url: string }

/** The app a preview shows: its own address (scheme, host and port), and the page it starts with. */
export interface PreviewApp {
  kind: PreviewTarget['kind']
  /** "rulz-preview://app" or "http://localhost:5173". */
  origin: string
  startUrl: string
}

/** A sentence for the owner. */
export class PreviewError extends Error {}

/** The window's guards could not be put on: nothing is wrong with the page itself. */
export class UnsafePreviewError extends PreviewError {}

/** The saved session of a project. The key is only ever used as a hash, so no text in it can name another session. */
export const previewPartition = (projectKey: string): string => `persist:preview-${createHash('sha256').update(projectKey).digest('hex').slice(0, 40)}`

// ---------------------------------------------------------------------------------------------------------------- text

/** Control characters, and the invisible ones that turn or hide text (bidi marks, zero-width, line separators). */
// eslint-disable-next-line no-control-regex
const HIDDEN = /[\u0000-\u001f\u007f-\u009f\u00ad\u061c\u180e\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff\ufff9-\ufffb]+/g

/** Text from the page as one plain line of at most `max` characters. */
export function plainLine(text: unknown, max: number): string {
  // Cut first: a page may hand over megabytes.
  const s = wellFormed(String(text ?? '').slice(0, max * 4))
    .replace(HIDDEN, ' ')
    .replace(/ {2,}/g, ' ')
    .trim()
  return s.length > max ? wellFormed(`${s.slice(0, max - 1)}…`) : s
}

/** The same for the text of a dialog, which keeps its line breaks. */
export function plainText(text: unknown, max: number): string {
  const s = wellFormed(String(text ?? '').slice(0, max * 4))
    .replace(/\r\n?/g, '\n')
    .split('\n')
    .map((line) => line.replace(/\t/g, '    ').replace(HIDDEN, ' '))
    .join('\n')
  return s.length > max ? wellFormed(`${s.slice(0, max - 1)}…`) : s
}

export const previewTitle = (projectName: string): string => `Preview: ${plainLine(projectName, 80) || 'your app'}`

// ----------------------------------------------------------------------------------------------------------- addresses

function parse(url: string): URL | null {
  try {
    return new URL(url)
  } catch {
    return null
  }
}

/** scheme://host:port, also for our own scheme (whose URL.origin is "null" in Node). Null for data:, blob:, about: ... */
function originOf(url: string): string | null {
  const u = parse(url)
  if (!u) return null
  if (u.protocol === `${PREVIEW_SCHEME}:`) return u.host === PREVIEW_HOST && !u.username && !u.password ? PREVIEW_ORIGIN : null
  return u.protocol === 'http:' || u.protocol === 'https:' ? u.origin : null
}

/** An address of the app itself: its own pages and nothing else on this computer (another port is another program). */
export const isAppUrl = (url: string, app: PreviewApp): boolean => originOf(url) === app.origin

/** The same, also for the app's own WebSocket addresses. */
export const isAppRequest = (url: string, app: PreviewApp): boolean => isAppUrl(url.replace(/^ws(s?):/i, 'http$1:'), app)

/** The app a server address stands for. Only a server on this computer: anything else belongs in the browser. */
export function serverApp(url: string): PreviewApp {
  const u = parse(url.trim())
  if (!u || !/^https?:$/.test(u.protocol)) throw new PreviewError('The preview only shows web pages, and this address is not one.')
  if (!LOCAL_HOST.test(u.hostname) || u.username || u.password) throw new PreviewError('The preview only shows an app that runs on this computer. Open other addresses in your browser.')
  // What a server listens on, not an address to visit.
  if (u.hostname === '0.0.0.0') u.hostname = 'localhost'
  return { kind: 'server', origin: u.origin, startUrl: u.href }
}

/** A web page in the project (its path is relative to the project, with either slash): its address in the preview, and the file itself. */
export async function projectPage(root: string, rel: string): Promise<{ url: string; path: string }> {
  const parts = rel.replace(/\\/g, '/').split('/').filter((p) => p !== '' && p !== '.')
  const url = `${PREVIEW_ORIGIN}/${parts.map(encodeURIComponent).join('/')}`
  const shown = plainLine(rel, 120)
  const found = parts.includes('..') || isAbsolute(rel) ? ({ kind: 'refused' } as const) : await findProjectFile(root, url)
  if (found.kind === 'missing') throw new PreviewError(`There is no page "${shown}" in your project.`)
  if (found.kind === 'refused') throw new PreviewError(`The preview can't show "${shown}": it is outside your project folder, or its name says that it may hold keys or passwords.`)
  if (!isPageFile(found.path)) throw new PreviewError(`The preview can't show "${shown}": it is not a web page.`)
  return { url, path: found.path }
}

/** The app a page in the project stands for. */
export async function fileApp(root: string, rel: string): Promise<PreviewApp> {
  return { kind: 'file', origin: PREVIEW_ORIGIN, startUrl: (await projectPage(root, rel)).url }
}

/** Mail fields a link may fill in. Not "attach": some mail programs would add a file from this computer. */
const MAIL_FIELDS = new Set(['to', 'cc', 'bcc', 'subject', 'body'])
/** Windows does not take longer addresses. */
const MAX_EXTERNAL = 2000

/** The address to hand to the owner's browser or mail program, or null for anything that is not a plain web or mail link. */
export function externalUrl(url: string): string | null {
  const u = parse(url)
  if (!u) return null
  if (u.protocol === 'http:' || u.protocol === 'https:') {
    if (!u.hostname) return null
    // A name before the "@" is only good for making an address look like another one.
    u.username = ''
    u.password = ''
    return u.href.length <= MAX_EXTERNAL ? u.href : null
  }
  if (u.protocol !== 'mailto:') return null
  // Written anew from its parts: the address reaches another program's command line, so quotes and spaces must not.
  const strict = (s: string): string => encodeURIComponent(s).replace(/['()*!]/g, (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`)
  try {
    const to = decodeURIComponent(u.pathname).split(',').map((a) => strict(a.trim()).replace(/%40/g, '@')).join(',')
    const fields = u.search
      .slice(1)
      .split('&')
      .map((f) => f.split('='))
      .filter(([name]) => MAIL_FIELDS.has((name ?? '').toLowerCase()))
      .map(([name, ...value]) => `${name.toLowerCase()}=${strict(decodeURIComponent(value.join('=')))}`)
    const href = `mailto:${to}${fields.length ? `?${fields.join('&')}` : ''}`
    return href.length <= MAX_EXTERNAL ? href : null
  } catch {
    return null
  }
}

/** Chromium's own PDF viewer, which it puts in the frame that shows a PDF, and the parts it is made of. */
const isPdfViewer = (url: string): boolean => url.startsWith('chrome-extension://mhjfbmdgcfjbbpaeojofohoefgiehjai/') || url.startsWith('chrome://resources/')

/** Addresses a frame in the page may show: web pages, the app's own, and what the page made itself. */
export const isFrameUrl = (url: string, app: PreviewApp): boolean => isAppUrl(url, app) || isPdfViewer(url) || /^(https?:|data:|blob:|about:(blank|srcdoc)([?#]|$))/i.test(url)

/** How long after a click (or key) something the page does still counts as asked for by the owner. */
const CLICK_COUNTS_MS = 5_000
const FILE_CLICK_COUNTS_MS = 30_000

/** 'click': a click, a tap, or Enter or Space, which press a button. 'key': another key that does something in a page. */
export type OwnerInput = 'click' | 'key'

/**
 * The owner's clicks, as the window itself sees them (a script can't make one). Each click opens at most one address
 * outside the preview, so a page can't open a hundred tabs. Other keys count for copying and saving (Ctrl+S) only:
 * typing in a page is no reason to leave it.
 */
export class ClickGate {
  private last = -Infinity
  private lastClick = -Infinity
  private used = true
  private usedForFile = true

  constructor(private readonly now: () => number = Date.now) {}

  saw(input: OwnerInput): void {
    this.last = this.now()
    this.usedForFile = false
    if (input !== 'click') return
    this.lastClick = this.last
    this.used = false
  }

  /** Another page is shown: a click on the one before it says nothing about this one. */
  forget(): void {
    this.last = this.lastClick = -Infinity
    this.used = true
    this.usedForFile = true
  }

  /** There was a click (or key) just now. */
  recent(ms = CLICK_COUNTS_MS): boolean {
    return this.now() - this.last <= ms
  }

  /** Uses up the click. */
  take(): boolean {
    if (this.used || this.now() - this.lastClick > CLICK_COUNTS_MS) return false
    this.used = true
    return true
  }

  /** Uses up the click for one file to save, which may come later: the page may have to make it first. */
  takeForFile(): boolean {
    if (this.usedForFile || !this.recent(FILE_CLICK_COUNTS_MS)) return false
    this.usedForFile = true
    return true
  }
}

/**
 * What an input event of the window stands for. Null for a moved mouse, a held key, and every key that is not a character
 * or Enter: Shift, Ctrl or Alt alone, Escape, Tab, arrows ... are pressed for other reasons, as are our own shortcuts.
 */
export function ownerInput(input: { type: string; key?: string; modifiers?: readonly string[] }): OwnerInput | null {
  if (input.type !== 'rawKeyDown' && input.type !== 'keyDown') return input.type === 'mouseUp' || input.type === 'gestureTap' || input.type === 'touchEnd' ? 'click' : null
  const held = new Set(input.modifiers?.map((m) => m.toLowerCase()))
  const key = input.key ?? ''
  if (held.has('isautorepeat') || (key !== 'Enter' && [...key].length !== 1)) return null
  const shortcut = ['control', 'ctrl', 'alt', 'meta', 'command', 'cmd'].some((m) => held.has(m))
  if (key === 'Enter' || key === ' ') return shortcut ? 'key' : 'click'
  return shortcut && /^[-+=0r]$/i.test(key) ? null : 'key'
}

/** Growth (bytes) of this process that no ordinary page or work of the app causes in one go. */
const ENDLESS_PILE = 1_000_000_000
/** Growth of less than this in this time is an end to it. */
const PILE_STEP = 100_000_000
const PILE_STEP_MS = 5_000

/**
 * Tells a page that fills this process's memory without end from one that needs a lot of it once (a file it makes) and
 * from the app's own work: the growth goes on and on, and the page's processes are busy all the while.
 */
export class PileWatch {
  private start: { at: number; memory: number; cpu: number } | null = null
  private step = { at: -Infinity, memory: 0 }

  /** Called at every beat. `cpu`: processor time (seconds) the page has used, null when unknown; only asked while there is growth. */
  endless(now: number, memory: number, cpu: () => number | null): boolean {
    if (memory - this.step.memory < PILE_STEP) {
      if (now - this.step.at <= PILE_STEP_MS && memory >= this.step.memory) return false
      this.start = null
      this.step = { at: now, memory }
      return false
    }
    this.step = { at: now, memory }
    const used = cpu()
    if (used === null) this.start = null
    else if (!this.start) this.start = { at: now, memory, cpu: used }
    else if (used - this.start.cpu < (now - this.start.at) / 2 / 1000) this.start = null
    else return memory - this.start.memory > ENDLESS_PILE
    return false
  }
}

// ------------------------------------------------------------------------------------------------------------ requests

export interface PreviewRequest {
  url: string
  resourceType: string
  /** The origin that asked; absent when the window itself did. */
  initiatorOrigin?: string
  /** The addresses of the asking frame and the frames around it. */
  frames?: readonly string[]
  /** A frame from the internet has been in the window (see isStranger). */
  strangers?: boolean
}

/**
 * A frame that shows a page from elsewhere. Once there was one, whoever can't be told from it gets no project files: it
 * can turn itself, or a worker it starts, into a page without an origin (data:, sandbox).
 */
export const isStranger = (url: string, app: PreviewApp): boolean => /^https?:/i.test(url) && !isAppUrl(url, app)

/**
 * Whether a request may go out. The internet is open, as in the owner's browser. The project's files are only for the
 * app's own pages: not for a page on a server, and not for a frame from the internet inside the app.
 * A worker's requests have no frames, only the origin of the page that started it.
 */
export function mayRequest(r: PreviewRequest, app: PreviewApp): boolean {
  const scheme = parse(r.url)?.protocol
  if (!scheme) return false
  if (r.resourceType === 'mainFrame') return isAppUrl(r.url, app)
  if (scheme === `${PREVIEW_SCHEME}:`) {
    if (app.kind !== 'file' || !isAppUrl(r.url, app)) return false
    // A script is run, never shown: the page around a frame could read its text there.
    if (/^(subFrame|object)$/.test(r.resourceType) && /^[mc]?js$/.test(extOf(parse(r.url)!.pathname))) return false
    // Nothing says who asks.
    if (r.strangers && !r.initiatorOrigin && !r.frames?.length) return false
    if (r.initiatorOrigin && r.initiatorOrigin !== PREVIEW_ORIGIN && (r.initiatorOrigin !== 'null' || r.strangers)) return false
    return !r.frames?.some((f) => /^https?:/i.test(f))
  }
  return isPdfViewer(r.url) || ['http:', 'https:', 'ws:', 'wss:', 'data:', 'blob:', 'about:'].includes(scheme)
}

// --------------------------------------------------------------------------------------------------------------- files

export type FoundFile = { kind: 'file'; path: string; size: number } | { kind: 'missing' } | { kind: 'refused' }

/** Names Windows keeps for devices, with any extension (the small raised digits count too). */
const DEVICE = /^(con|prn|aux|nul|com[0-9\u00b9\u00b2\u00b3]|lpt[0-9\u00b9\u00b2\u00b3]|conin\$|conout\$)\s*(\.|$)/i
/** Files a web page is made of. */
const WEB_FILE = /\.(html?|xhtml|css|m?js|svg|png|jpe?g|gif|webp|avif|ico|woff2?|ttf|otf|mp3|mp4|webm|ogg|wav)$/i

/** A script or folder that is called just that ("secrets.js", "client_secret.js", "secret_key.js", "apiToken.js"), unlike "secret-santa.js". */
const JUST_SECRET = /^(.*[-_.])?((api[-_]?)?(secrets?|credentials?)([-_]?(keys?|config))?|api[-_]?tokens?)(\.[mc]?js)?$/i

/**
 * The path (from the project folder, forward slashes) holds a name that is kept from every page: keys, .env, .git ...
 * The words are fine in the name of a page's own files: a password generator has a password.js, a Secret Santa app a
 * secret-santa.js.
 */
export function isPrivatePath(rel: string): boolean {
  const parts = rel.split('/').filter(Boolean)
  const web = WEB_FILE.test(rel)
  const harmless = (name: string): string => (web && !JUST_SECRET.test(name) ? name.replace(/^id_/i, 'x').replace(/token|password|secret|credential/gi, 'x') : name)
  if (parts.some((p) => isBlockedName(harmless(p)))) return true
  // Installed packages may be used by a page, so that one rule does not count here.
  return fixedExcludeOf(parts.filter((p) => p.toLowerCase() !== 'node_modules').join('/')) !== null
}

/** A name that can't be a plain file or folder in the project, or that could mean something else on Windows. */
const isOddName = (part: string): boolean =>
  part === '' || part === '.' || part === '..' || /[\\/:\0]/.test(part) || /[. ]$/.test(part) || DEVICE.test(part) || /\.asar$/i.test(part)

const realNative = (p: string): Promise<string> => new Promise((ok, fail) => realpathCb.native(p, (e, real) => (e ? fail(e) : ok(real))))

const relOf = (root: string, path: string): string => relative(root, path).split(sep).join('/')

/** Longest chain of links followed to one file. */
const MAX_LINKS = 20

/**
 * Follows the links (symlinks, junctions) on the way to `path` itself, one at a time. A link that leads out of `root` is
 * refused before anything touches where it leads: on Windows only looking at \\server\share already sends the owner's
 * sign-in to that server. `given` is the same folder as the project was opened (a short name of Windows, or through a
 * link): a link may name its target that way.
 */
async function followInside(root: string, path: string, given: string): Promise<{ path: string } | 'missing' | 'refused'> {
  let links = 0
  let todo = relative(root, path).split(sep).filter(Boolean)
  let at = root
  while (todo.length) {
    const next = join(at, todo[0])
    let st
    try {
      st = await fs.lstat(next)
    } catch (e) {
      const code = (e as NodeJS.ErrnoException).code
      return code === 'ENOENT' || code === 'ENOTDIR' ? 'missing' : 'refused'
    }
    if (!st.isSymbolicLink()) {
      at = next
      todo = todo.slice(1)
      continue
    }
    if (++links > MAX_LINKS) return 'refused'
    let to = resolve(at, await fs.readlink(next))
    if (!isInside(root, to) && isInside(given, to)) to = resolve(root, relative(resolve(given), to))
    if (!isInside(root, to)) return 'refused'
    todo = [...relative(root, to).split(sep).filter(Boolean), ...todo.slice(1)]
    at = root
  }
  return { path: at }
}

/** The file of the project that a preview address stands for. Never throws; anything unexpected is refused. */
export async function findProjectFile(root: string, url: string): Promise<FoundFile> {
  const refused: FoundFile = { kind: 'refused' }
  try {
    if (originOf(url) !== PREVIEW_ORIGIN) return refused
    let parts: string[]
    try {
      parts = new URL(url).pathname.slice(1).split('/').map(decodeURIComponent)
    } catch {
      return refused
    }
    // The folder itself, or a folder ("about/"): there is no page there, as in a browser.
    if (parts[parts.length - 1] === '') return parts.slice(0, -1).some(isOddName) ? refused : { kind: 'missing' }
    if (parts.some(isOddName) || isPrivatePath(parts.join('/'))) return refused

    const realRoot = await realNative(root)
    const path = resolve(realRoot, ...parts)
    if (!isInside(realRoot, path)) return refused
    const followed = await followInside(realRoot, path, root)
    if (typeof followed === 'string') return { kind: followed }
    // As the disk names it: a short name (SECRE~1.TXT, GIT~1) shows what it stands for.
    const real = await realNative(followed.path)
    const rel = relOf(realRoot, real)
    if (!isInside(realRoot, real) || isPrivatePath(rel) || rel.split('/').some(isOddName)) return refused
    const st = await fs.stat(real)
    if (st.isDirectory()) return { kind: 'missing' }
    // Not a pipe or a device: reading one could wait forever.
    return st.isFile() ? { kind: 'file', path: real, size: st.size } : refused
  } catch {
    return refused
  }
}

/** Opens what findProjectFile found, without following a link that was put there in the meantime. */
export const openFound = (path: string): Promise<fs.FileHandle> => fs.open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0))

const TYPES: Record<string, string> = {
  html: 'text/html', htm: 'text/html', xhtml: 'application/xhtml+xml', css: 'text/css', js: 'text/javascript', mjs: 'text/javascript', cjs: 'text/javascript',
  json: 'application/json', map: 'application/json', webmanifest: 'application/manifest+json', wasm: 'application/wasm', xml: 'text/xml', txt: 'text/plain', md: 'text/plain', csv: 'text/plain',
  vtt: 'text/vtt', svg: 'image/svg+xml', png: 'image/png', jpg: 'image/jpeg', jpeg: 'image/jpeg', gif: 'image/gif', webp: 'image/webp', avif: 'image/avif', bmp: 'image/bmp', ico: 'image/x-icon',
  woff: 'font/woff', woff2: 'font/woff2', ttf: 'font/ttf', otf: 'font/otf',
  mp3: 'audio/mpeg', wav: 'audio/wav', ogg: 'audio/ogg', oga: 'audio/ogg', m4a: 'audio/mp4', aac: 'audio/aac', flac: 'audio/flac', opus: 'audio/ogg',
  mp4: 'video/mp4', m4v: 'video/mp4', webm: 'video/webm', ogv: 'video/ogg', mov: 'video/quicktime', pdf: 'application/pdf'
}
const extOf = (path: string): string => extname(path).slice(1).toLowerCase()

export const isPageFile = (path: string): boolean => /^(html?|xhtml|svg)$/.test(extOf(path))

/**
 * Sent with every project file. A page opened as a file can't read other files with fetch in a browser, and the same
 * goes here: connect-src leaves the project's own address out. It holds in workers and in frames the page makes, too.
 */
export const FILE_PAGE_POLICY = 'connect-src http: https: ws: wss: data: blob:'

/** The headers a project file is served with. */
export function fileHeaders(path: string): Record<string, string> {
  const ext = extOf(path)
  // Text, data and the like can be shown in a frame, but `sandbox` keeps the page around it from reading them there.
  // Pages and scripts are the app itself, and a script needs its own address to start another worker.
  const own = isPageFile(path) || /^([mc]?js|pdf)$/.test(ext)
  return {
    'Content-Type': TYPES[ext] ?? 'application/octet-stream',
    'Content-Security-Policy': own ? FILE_PAGE_POLICY : `${FILE_PAGE_POLICY}; sandbox`,
    // A file is only what its name says: no JSON or text read as a script or a style sheet.
    'X-Content-Type-Options': 'nosniff',
    // Always the file as it is now: the agent may just have changed it.
    'Cache-Control': 'no-store',
    'Accept-Ranges': 'bytes'
  }
}

/** The part of a file a "Range" header asks for (players seek with it): null for all of it, 'bad' when there is no such part. */
export function rangeOf(header: string | null, size: number): { start: number; end: number } | 'bad' | null {
  const m = header?.match(/^bytes=(\d{0,15})-(\d{0,15})$/)
  if (!m || (!m[1] && !m[2])) return null
  const start = m[1] ? Number(m[1]) : Math.max(0, size - Number(m[2]))
  const end = m[1] && m[2] ? Math.min(Number(m[2]), size - 1) : size - 1
  return start > end || start >= size ? 'bad' : { start, end }
}

/** The project folder, checked before a page in it is opened. */
export async function checkRoot(root: string): Promise<void> {
  const st = await fs.stat(root).catch(() => null)
  if (!st?.isDirectory() || dirname(resolve(root)) === resolve(root)) throw new PreviewError('The preview could not find your project folder.')
}

// -------------------------------------------------------------------------------------------------------------- errors

export interface PreviewProblem {
  /** 'script': an error in the page's code. 'missing': a file or answer of the app itself that failed. */
  kind: 'script' | 'missing'
  message: string
  /** Where it happened: a path in the project (or on the app's server), or a web address. */
  source?: string
  line?: number
  /** How often it happened. */
  count: number
}

const MAX_PROBLEMS = 50
const MAX_MESSAGE = 500
const MAX_SOURCE = 200

/** An address as the owner and the model know it: the path for the app's own, short for the rest. */
export function shownUrl(url: string, app: PreviewApp): string {
  if (!isAppRequest(url, app)) return plainLine(url, MAX_SOURCE)
  const u = new URL(url)
  let path = u.pathname
  try {
    path = decodeURIComponent(path)
  } catch {
    // shown as it is
  }
  return plainLine(app.kind === 'file' ? path.slice(1) : path, MAX_SOURCE)
}

/** The page's problems since it was loaded: the same one is counted, not listed twice, and there is a limit. */
export class ProblemList {
  private items = new Map<string, PreviewProblem>()
  /** What was added since another page is on its way. It may never arrive: a link to a download leaves the page as it is. */
  private next: Map<string, PreviewProblem> | null = null

  /** Another page is on its way. */
  begin(): void {
    this.next = new Map()
  }

  /** It is there. Its missing files stay, but not what the page before it logged in the meantime. */
  arrive(): void {
    this.items = this.next ?? new Map()
    this.next = null
    for (const [key, p] of this.items) if (p.kind === 'script') this.items.delete(key)
  }

  /** False when nothing was added (the list is full). */
  add(p: Omit<PreviewProblem, 'count'>): boolean {
    if (this.next) this.addTo(this.next, p)
    return this.addTo(this.items, p)
  }

  private addTo(items: Map<string, PreviewProblem>, p: Omit<PreviewProblem, 'count'>): boolean {
    const message = plainLine(p.message, MAX_MESSAGE) || 'An error without a message'
    const source = p.source ? plainLine(p.source, MAX_SOURCE) : undefined
    const key = JSON.stringify([p.kind, message, source, p.line])
    const same = items.get(key)
    if (same) same.count++
    else if (items.size >= MAX_PROBLEMS) return false
    else items.set(key, { kind: p.kind, message, ...(source ? { source } : {}), ...(p.line ? { line: p.line } : {}), count: 1 })
    return true
  }

  clear(): void {
    this.items.clear()
    this.next = null
  }

  list(): PreviewProblem[] {
    return [...this.items.values()].map((p) => ({ ...p }))
  }
}

/** A line of the page's console, as Electron reports it. */
export interface ConsoleLine {
  level: string
  message: string
  sourceId?: string
  lineNumber?: number
  /** The address of the frame it came from, when known. */
  frameUrl?: string
}

/** The script error a console line stands for, or null: another level, a frame from the internet, or a failed request. */
export function scriptProblem(line: ConsoleLine, app: PreviewApp): Omit<PreviewProblem, 'count'> | null {
  if (line.level !== 'error') return null
  if (line.frameUrl && /^https?:/i.test(line.frameUrl) && !isAppUrl(line.frameUrl, app)) return null
  const message = line.message.slice(0, MAX_MESSAGE * 4)
  const at = { source: line.sourceId ? shownUrl(line.sourceId, app) : undefined, line: line.lineNumber || undefined }
  // Failed requests are counted from the requests themselves, which tell the app's own from the internet's.
  if (/^Failed to load resource:/.test(message)) return null
  // The same for a file that isn't there or is refused: the answer is a plain sentence, not a script or a style sheet.
  if (/^Refused to (apply style|execute script) from 'rulz-preview:[^']*' because its MIME type \('text\/plain'\)/.test(message)) return null
  // Our own policy at work: said as what it means, or the model would go looking for a policy in the project.
  const ours = message.includes(`"${FILE_PAGE_POLICY}"`) || /^Fetch API cannot load rulz-preview:/.test(message)
  if (ours) {
    const url = /^Connecting to '([^']*)' violates/.exec(message)?.[1]
    if (!url) return null
    const what = isAppUrl(url, app) ? `another file of the project (${shownUrl(url, app)})` : `an address it may not use (${plainLine(url, 120)})`
    return { kind: 'script', message: `The page tried to read ${what} with fetch, XMLHttpRequest or a JSON import. Browsers refuse that for a page that is opened as a file: put the data in a .js file, or give the app a local server.`, ...at }
  }
  // About one address: only the app's own counts.
  const about = /^(?:Access to .*? at|WebSocket connection to|EventSource's response|Fetch API cannot load) '?([a-z]+:\/\/[^\s']+)/i.exec(message)?.[1]
  if (about && !isAppRequest(about, app)) return null
  return { kind: 'script', message, ...at }
}

/** A project file the page asked for and does not get. Without this the page would just not work, and nobody told why. */
export function refusedProblem(url: string, app: PreviewApp): Omit<PreviewProblem, 'count'> {
  const what = shownUrl(url, app)
  const why = isPrivatePath(what)
    ? 'its name says that it may hold keys or passwords. A page is no place for those: anyone who opens it can read them. If there are none in it, give the file another name.'
    : 'it is outside the project folder, or its name can not be used on Windows.'
  return { kind: 'missing', message: `The preview does not give the page the file ${what}: ${why}`, source: what }
}

/** Said once, whatever was asked for: a frame from the internet may be the one that asks. */
export const STRANGERS_PROBLEM: Omit<PreviewProblem, 'count'> = {
  kind: 'missing',
  message: 'A sandboxed frame or a worker asked for a file of the project and did not get it: the preview gives them none once the page has shown a frame from the internet, which could read them that way. Take one of the two out, then close the preview and open it again.'
}

/** A form that is sent to a page opened as a file. */
export const formProblem = (url: string, app: PreviewApp): Omit<PreviewProblem, 'count'> => {
  const what = shownUrl(url, app) || '/'
  return { kind: 'missing', message: `The page sent a form (method="post") to ${what}, and nothing took it: a page that is opened as a file has no server. Handle the form in the page's script, or give the app a local server.`, source: what }
}

/** window.open() without an address, to write into. */
export const POPUP_PROBLEM: Omit<PreviewProblem, 'count'> = {
  kind: 'script',
  message: 'The page tried to open an empty window with window.open() and got null: the preview has no second window. This works in a browser. To see it work here, show it in the page itself.'
}

/** Asked for by the browser itself, not by the page. */
const isFavicon = (url: string): boolean => parse(url)?.pathname === '/favicon.ico'

/** The problem a finished or failed request stands for, or null when it is not the app's own or nothing is wrong. */
export function requestProblem(r: { url: string; status?: number; error?: string }, app: PreviewApp): Omit<PreviewProblem, 'count'> | null {
  if (!isAppRequest(r.url, app) || isFavicon(r.url)) return null
  const what = shownUrl(r.url, app) || '/'
  if (r.status !== undefined) {
    if (r.status < 400) return null
    return { kind: 'missing', message: r.status === 404 ? `${what} was not found` : `${what} failed with status ${r.status}`, source: what }
  }
  // Aborted: the page moved on. Blocked: this window's own rules.
  if (!r.error || /ERR_ABORTED|ERR_BLOCKED_BY/.test(r.error)) return null
  return { kind: 'missing', message: /ERR_CONNECTION_REFUSED/.test(r.error) ? `${what} could not be loaded: the app's server did not answer` : `${what} could not be loaded (${r.error})`, source: what }
}
