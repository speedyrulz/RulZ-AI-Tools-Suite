// The rules of the preview process, which shows a page a model wrote, and what goes over the pipe between it and the app.
// No electron import: tests can load this file.

/** Starts the program as the preview process instead of the app. */
export const PREVIEW_FLAG = '--rulz-preview-process'
/** The pipe is the child's fourth: Electron gives a main process on Windows an empty stdin, and on Linux page processes inherit the first three. */
export const PIPE_FD = 3
export const MAX_PAGE_BYTES = 2 * 1024 * 1024
/** Of all processes of the preview together. */
export const MAX_MEMORY_KB = 1.5 * 1024 * 1024
/** How often the page is asked for a sign of life and the memory is read, and how many unanswered times in a row make a hang (10 s). */
export const TICK_MS = 500
export const HANG_TICKS = 20

export const PREVIEW_TITLE = 'Preview (model-written page, no internet)'
export const PREVIEW_SCHEME = 'rulz-preview'

/** Every name and address is "not found", without a lookup. Apart from connection-allowlist below, nothing else stops lookups. */
export const RESOLVER_RULES = 'MAP * ~NOTFOUND'
/** Nothing listens there. `<-loopback>`: also for addresses on this PC, where the app's own API server is. */
export const DEAD_PROXY = 'socks5://127.0.0.1:1'
export const PROXY_BYPASS = '<-loopback>'
/** What Chromium calls DEAD_PROXY when it is asked. */
export const DEAD_PROXY_READ = 'SOCKS5 127.0.0.1:1'
export const WEBRTC_POLICY = 'disable_non_proxied_udp'
/** The Chromium feature behind the connection-allowlist header. */
export const ALLOWLIST_FEATURE = 'ConnectionAllowlists'
/** Without it, WebRTC does not get ready to announce made-up names on the local network. */
export const MDNS_FEATURE = 'WebRtcHideLocalIpsWithMdns'

export const PREVIEW_CSP = [
  "default-src 'none'",
  "script-src 'unsafe-inline'",
  "style-src 'unsafe-inline'",
  'img-src data: blob:',
  'font-src data:',
  'media-src data: blob:',
  "connect-src 'none'",
  "worker-src 'none'",
  "frame-src 'none'",
  "object-src 'none'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
  'sandbox allow-scripts'
].join('; ')

export const PAGE_HEADERS: Record<string, string> = {
  'content-type': 'text/html; charset=utf-8',
  'content-security-policy': PREVIEW_CSP,
  // No connection of any kind, WebRTC and lookups included: checked in Chromium's network process, apart from the policy above.
  'connection-allowlist': '();webrtc=block',
  'x-content-type-options': 'nosniff',
  'referrer-policy': 'no-referrer',
  'cache-control': 'no-store'
}

/**
 * Run beside the page, out of its reach: a click on a link does nothing, unless it runs the page's own code. Without it Chromium shows an empty error page in
 * place of the page, because PAGE_HEADERS stops the link before Electron can ("will-frame-navigate").
 */
export const LINK_GUARD = `for (const type of ['click', 'auxclick']) addEventListener(type, (e) => {
  const link = e.composedPath().find((n) => n.matches?.('a, area') && (n.href?.baseVal ?? n.href))
  if (!link || /^#/.test(link.getAttribute('href') ?? link.getAttribute('xlink:href') ?? '')) return
  if (URL.parse(link.href.baseVal ?? link.href)?.protocol !== 'javascript:') e.preventDefault()
}, true)`

/** The page itself, and what it carries inside it. */
export function mayLoad(url: string, resourceType: string, page: string): boolean {
  return (url === page && resourceType === 'mainFrame') || /^(?:data|blob):/i.test(url)
}

/** `page`: the address of the page, whose "//cdn.example/a.js" becomes "rulz-preview://cdn.example/a.js". */
export const isOnline = (url: string, page?: string): boolean => /^(?:https?|wss?|ftp):/i.test(url) || (!!page && url.startsWith(`${PREVIEW_SCHEME}://`) && !url.startsWith(page))

/**
 * A console message of Chromium about a file from the internet that the page's policy stopped. Not the one about a <base>,
 * which loads nothing. The page can write messages too, as many and as long as it likes: this must stay quick for any text.
 */
export function saysBlocked(message: string, page?: string): boolean {
  const url = /^(?:Loading|Connecting|Fetching|Framing) [^']{0,40}'([^']{1,100})/.exec(message)?.[1]
  return !!url && isOnline(url, page) && message.slice(0, 4000).includes('Content Security Policy')
}

// ---- The pipe ----
// To the preview: the length of the page (4 bytes) and the page, once. From it: words of a fixed list, one per line.

export function packPage(page: string): Buffer {
  const text = Buffer.from(page, 'utf8')
  const size = Buffer.alloc(4)
  size.writeUInt32BE(text.length)
  return Buffer.concat([size, text])
}

/** Returns the page once it is complete. Throws for a page that is too long and for anything after it. */
export class PageReader {
  private parts: Buffer[] = []
  private bytes = 0
  private done = false

  push(chunk: Buffer): string | null {
    if (this.done) throw new Error('More than one page')
    this.parts.push(chunk)
    this.bytes += chunk.length
    if (this.bytes < 4) return null
    if (this.parts[0].length < 4) this.parts = [Buffer.concat(this.parts)]
    const size = this.parts[0].readUInt32BE(0)
    if (size > MAX_PAGE_BYTES || this.bytes > size + 4) throw new Error('Not a page')
    if (this.bytes < size + 4) return null
    this.done = true
    const page = Buffer.concat(this.parts).toString('utf8', 4)
    this.parts = []
    return page
  }
}

/** `alive`: sent every tick. `refused`: a protection could not be confirmed, so the page was not opened. `left`: the page went elsewhere as soon as it opened. */
export const WORDS = ['ready', 'alive', 'blocked', 'refused', 'closed', 'hung', 'memory', 'crashed', 'left'] as const
export type PreviewWord = (typeof WORDS)[number]

/** The words in what the preview sent. Throws for anything else, and for more than MAX_WORDS between two calls of `tick`. */
export class WordReader {
  static readonly MAX_WORDS = 50
  private rest = ''
  private count = 0

  push(chunk: Buffer): PreviewWord[] {
    if (chunk.length > 1024) throw new Error('Too much')
    const lines = (this.rest + chunk.toString('latin1')).split('\n')
    this.rest = lines.pop()!
    this.count += lines.length
    if (this.rest.length > 16 || this.count > WordReader.MAX_WORDS || lines.some((l) => !(WORDS as readonly string[]).includes(l))) throw new Error('Not a word')
    return lines as PreviewWord[]
  }

  tick(): void {
    this.count = 0
  }
}

// ---- How it is started ----

/**
 * The name of the preview's own data folder, in the temp folder, before the six characters that make it unique: it has the
 * app's process id. The app deletes only folders with such a name.
 */
export const folderPrefix = (app: number): string => `rulz-llm-preview-${app}-`
/** The process id of the app that made a preview folder; null for any other folder. */
export const previewFolderOf = (name: string): number | null => Number(/^rulz-llm-preview-([1-9]\d{0,9})-[A-Za-z0-9]{6}$/.exec(name)?.[1]) || null

/** `appPath`: set where Electron is started with the app's folder (run.bat, development), not in the installed app. */
export const previewArgs = (folder: string, appPath?: string): string[] => [...(appPath ? [appPath] : []), PREVIEW_FLAG, `--user-data-dir=${folder}`]

const ENV = new Set(['SYSTEMROOT', 'SYSTEMDRIVE', 'WINDIR', 'TEMP', 'TMP', 'USERPROFILE', 'APPDATA', 'LOCALAPPDATA', 'PROGRAMDATA', 'HOME', 'LANG', 'DISPLAY', 'WAYLAND_DISPLAY', 'XAUTHORITY', 'XDG_RUNTIME_DIR', 'RULZ_BACKGROUND'])

/** What a window needs from the environment, and nothing else: no keys, tokens or proxies. */
export function previewEnv(env: Record<string, string | undefined>): Record<string, string> {
  return Object.fromEntries(Object.entries(env).filter((e): e is [string, string] => e[1] !== undefined && ENV.has(e[0].toUpperCase())))
}
