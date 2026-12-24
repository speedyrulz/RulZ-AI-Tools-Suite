import { toast } from 'sonner'
import { openInBrowser } from './native'

/** Opens a web address in the phone's browser, and says so when the phone can't (no browser on it, say). */
export function openLink(url: string): void {
  openInBrowser(url).catch(() => void toast.error('The phone couldn’t open that link. It needs a browser app.'))
}
