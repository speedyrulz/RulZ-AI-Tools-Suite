// Which page may talk to the main process, and the web addresses the app may open.
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'
import type { LinkId } from '@shared/types'

export const LINKS: Record<LinkId, string> = {
  'ltx-licence': 'https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x',
  'wangp-licence': 'https://github.com/deepbeepmeep/Wan2GP/blob/2f8de1aa48df28b53c6e7b0a775895307c83e584/LICENSE.txt',
  wangp: 'https://github.com/deepbeepmeep/Wan2GP',
  morpho: 'https://github.com/Arturogpj/crisalida-studio',
  driver: 'https://www.nvidia.com/en-us/drivers/',
  vcredist: 'https://aka.ms/vs/17/release/vc_redist.x64.exe',
  wiki: 'https://github.com/speedyrulz/RulZ-AI-Tools-Suite/wiki/Video-Upscaler',
  ltx: 'https://huggingface.co/Lightricks/LTX-2.5',
  'h3-licence': 'https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE',
  'h3-permission': 'https://platform.minimax.io/h3-license',
  'h3-report': 'https://github.com/speedyrulz/RulZ-AI-Tools-Suite/issues',
  taomate: 'https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR',
  skins: 'https://huggingface.co/datasets/digitalrealitylab/HSRD-100'
}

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
