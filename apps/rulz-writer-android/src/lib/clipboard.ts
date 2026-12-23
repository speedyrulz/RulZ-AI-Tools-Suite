import { toast } from 'sonner'

/** Copies a text, and says whether that worked. */
export function copyText(text: string): void {
  const done = navigator.clipboard?.writeText(text)
  if (!done) {
    toast.error('Could not copy.')
    return
  }
  void done.then(
    () => toast.success('Copied.'),
    () => toast.error('Could not copy.')
  )
}
