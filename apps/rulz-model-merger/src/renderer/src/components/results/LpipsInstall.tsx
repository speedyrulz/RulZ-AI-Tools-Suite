import { Download, Loader2 } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { LpipsInstallResult, LpipsStatus } from '@shared/scores'
import { errText, invoke } from '../../lib/api'
import { LPIPS_INSTALL_HELP, LPIPS_INSTALLED_TEXT } from '../../lib/scores'
import { Button } from '../ui'

/**
 * The "Install LPIPS" button of the scores note: installs the lpips package into the app's own folder (the main process
 * does it; ComfyUI's Python is only used to run pip, and nothing is installed into its folder).
 */
export function LpipsInstall() {
  const [status, setStatus] = useState<LpipsStatus | null>(null)
  const [installing, setInstalling] = useState(false)
  const [result, setResult] = useState<LpipsInstallResult | null>(null)
  const alive = useRef(true)

  useEffect(() => {
    alive.current = true
    invoke('lpips:status')
      .then((s) => {
        if (alive.current) setStatus(s)
      })
      .catch(() => undefined)
    return () => {
      alive.current = false
    }
  }, [])

  const install = async (): Promise<void> => {
    setInstalling(true)
    setResult(null)
    try {
      const r = await invoke('lpips:install')
      if (!alive.current) return
      setResult(r)
      if (r.ok) setStatus({ installed: true, busy: false })
    } catch (e) {
      if (alive.current) setResult({ ok: false, message: errText(e), missing: [], output: '' })
    } finally {
      if (alive.current) setInstalling(false)
    }
  }

  if (status?.installed) {
    return <p>{result?.ok ? result.message : LPIPS_INSTALLED_TEXT}</p>
  }
  return (
    <div className="space-y-2">
      <p>{LPIPS_INSTALL_HELP}</p>
      <div className="flex flex-wrap items-center gap-3">
        <Button size="sm" disabled={installing || status?.busy === true} onClick={() => void install()}>
          {installing ? <Loader2 size={14} className="animate-spin" /> : <Download size={14} />}
          Install LPIPS
        </Button>
        {installing && <span aria-live="polite">Installing. This can take a minute.</span>}
      </div>
      {result && !result.ok && <p className="break-words text-danger-text">{result.message}</p>}
    </div>
  )
}
