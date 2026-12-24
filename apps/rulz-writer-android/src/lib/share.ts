import { Capacitor, registerPlugin } from '@capacitor/core'
import { safeFileName } from './manuscript'

// Hands a text to another app through Android's share sheet (ShareOutPlugin.java): Android's WebView has no
// navigator.share. In a browser, its own share is used, or the text is copied.
//
// 'shared' means the share sheet was opened with it, not that anything received it. A failure throws.

export type ShareResult = 'shared' | 'copied' | 'cancelled'

/** Longer text goes as a file: what an Intent can carry is limited, and many apps cut very long text. */
export const SHARE_AS_FILE_OVER = 100_000

export interface SharedDoc {
  title: string
  /** The file name, when it goes as a file. */
  name: string
  mime: string
  text: string
}

interface ShareOutPlugin {
  shareFile(doc: SharedDoc): Promise<void>
  shareText(doc: { title: string; text: string }): Promise<void>
}

const ShareOut = registerPlugin<ShareOutPlugin>('ShareOut')

async function inBrowser(title: string, text: string): Promise<ShareResult> {
  try {
    if (typeof navigator !== 'undefined' && navigator.share) {
      await navigator.share({ title, text })
      return 'shared'
    }
    await navigator.clipboard.writeText(text)
    return 'copied'
  } catch (e) {
    if (e instanceof Error && e.name === 'AbortError') return 'cancelled'
    throw e
  }
}

/** Shares the text as a file. */
export async function shareFile(doc: SharedDoc): Promise<ShareResult> {
  if (!Capacitor.isNativePlatform()) return inBrowser(doc.title, doc.text)
  await ShareOut.shareFile({ ...doc, name: safeFileName(doc.name, 200) })
  return 'shared'
}

/** Shares the text as text, or as a file when it is long. */
export async function shareText(doc: SharedDoc): Promise<ShareResult> {
  if (!Capacitor.isNativePlatform()) return inBrowser(doc.title, doc.text)
  if (doc.text.length > SHARE_AS_FILE_OVER) return shareFile(doc)
  await ShareOut.shareText({ title: doc.title, text: doc.text })
  return 'shared'
}
