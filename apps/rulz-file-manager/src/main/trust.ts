// Which page may talk to the main process, and the one web address the app may open.
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

export const HELP_URL = 'https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/File-Manager'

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

export function indexHtmlPath(dirname: string): string {
  return join(dirname, '../renderer/index.html')
}

/** The minimal shape of an ipcMain event. */
export interface SenderEventLike {
  senderFrame?: { url: string; parent: unknown | null } | null
}

/** True when the call comes from the top frame of the given window's page, at a trusted address. */
export function isTrustedSender(event: SenderEventLike, topFrame: unknown, page: TrustedPage): boolean {
  const f = event.senderFrame
  if (!f || f !== topFrame || f.parent) return false
  return isTrustedUrl(f.url, page)
}
