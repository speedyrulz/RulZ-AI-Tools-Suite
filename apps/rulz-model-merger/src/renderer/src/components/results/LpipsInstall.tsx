import { Download, Loader2 } from 'lucide-react'
import { useEffect } from 'react'
import { LPIPS_INSTALL_HELP, LPIPS_INSTALLED_TEXT } from '../../lib/scores'
import { useLpips } from '../../stores/lpips'
import { Button } from '../ui'

/**
 * The "Install LPIPS" button of the scores note: installs the lpips package into the app's own folder (the main process
 * does it; ComfyUI's Python is only used to run pip, and nothing is installed into its folder).
 */
export function LpipsInstall() {
  const status = useLpips((s) => s.status)
  const installing = useLpips((s) => s.installing)
  const result = useLpips((s) => s.result)
  const install = useLpips((s) => s.install)
  // Also true for an install that the Quantize page started.
  const running = installing || status?.busy === true

  useEffect(() => {
    void useLpips.getState().load()
  }, [])

  if (status?.installed) {
    return <p>{result?.ok ? result.message : LPIPS_INSTALLED_TEXT}</p>
  }
  return (
    <div className="space-y-2">
      <p>{LPIPS_INSTALL_HELP}</p>
      <div className="flex flex-wrap items-center gap-3">
        <Button size="sm" disabled={running} onClick={() => void install()}>
          {running ? <Loader2 size={14} className="animate-spin" /> : <Download size={14} />}
          Install LPIPS
        </Button>
        {running && <span aria-live="polite">Installing. This can take a minute.</span>}
      </div>
      {result && !result.ok && <p className="break-words text-danger-text">{result.message}</p>}
    </div>
  )
}
