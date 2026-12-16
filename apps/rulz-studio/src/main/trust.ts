// Which pages may talk to the main process, and which web addresses the app may open in the browser.
import { pathToFileURL } from 'node:url'
import { join } from 'node:path'

export interface TrustedPage {
  /** ELECTRON_RENDERER_URL in dev. */
  devUrl?: string
  /** Absolute path of the built renderer/index.html. */
  indexHtml: string
}

function parse(url: string): URL | null {
  try {
    return new URL(url)
  } catch {
    return null
  }
}

/** True for the dev server's origin (any path) or exactly the app's own index.html file. */
export function isTrustedUrl(url: string, page: TrustedPage): boolean {
  const u = parse(url)
  if (!u) return false
  if (page.devUrl) {
    const dev = parse(page.devUrl)
    return !!dev && (dev.protocol === 'http:' || dev.protocol === 'https:') && u.origin === dev.origin
  }
  if (u.protocol !== 'file:') return false
  const want = pathToFileURL(page.indexHtml)
  return u.pathname.toLowerCase() === want.pathname.toLowerCase() && u.host === want.host
}

/** The value for Access-Control-Allow-Origin on a studio-media: answer, or undefined for none. Only the app's own
 *  page may read the pictures (the Test page draws them onto a canvas): in dev that is the dev server's origin, in a
 *  built app the page is a file: page, whose request Origin is the string 'null'. Any other origin gets no header. */
export function mediaCorsOrigin(requestOrigin: string | null | undefined, page: TrustedPage): string | undefined {
  if (!requestOrigin) return undefined
  if (page.devUrl) {
    const dev = parse(page.devUrl)
    return dev && (dev.protocol === 'http:' || dev.protocol === 'https:') && requestOrigin === dev.origin ? requestOrigin : undefined
  }
  // the built app's page is a file: page and sends Origin null; the app loads no other file: or sandboxed pages
  return requestOrigin === 'null' ? 'null' : undefined
}

export function indexHtmlPath(dirname: string): string {
  return join(dirname, '../renderer/index.html')
}

/** The minimal shape of an ipcMain event. */
export interface SenderEventLike {
  senderFrame?: { url: string; parent: unknown | null } | null
}

/** True when the call comes from the top frame of the given window's page, at a trusted address. */
export function isTrustedSender(
  event: SenderEventLike,
  topFrame: unknown,
  page: TrustedPage
): boolean {
  const f = event.senderFrame
  if (!f || f !== topFrame || f.parent) return false
  return isTrustedUrl(f.url, page)
}

/** Where the Rental page sends the user: the vast.ai account, and the model pages with their licence. */
const RENTAL_SITES = ['https://cloud.vast.ai', 'https://huggingface.co']

/** Web addresses the app may open in the default browser: pages of the configured servers (any path on their origin),
 *  the app's own GitHub pages (repository and wiki), vast.ai and Hugging Face. */
export function isAllowedExternal(url: string, serverUrls: string[]): boolean {
  const u = parse(url)
  if (!u || (u.protocol !== 'http:' && u.protocol !== 'https:') || u.username || u.password) return false
  if (u.protocol === 'https:' && u.host === 'github.com' && (u.pathname === '/speedyrulz' || u.pathname.startsWith('/speedyrulz/'))) {
    return true
  }
  if (RENTAL_SITES.includes(u.origin)) return true
  return serverUrls.some((s) => parse(s)?.origin === u.origin)
}
