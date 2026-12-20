import { useEffect, useState } from 'react'
import { Toaster } from 'sonner'
import { CodingPracticeDialog } from './components/CodingPractice'
import { NotConnectedScreen } from './components/NotConnected'
import { SettingsDialog } from './components/SettingsDialog'
import { Button, TooltipProvider } from './components/ui'
import { errorMessage } from './lib/api'
import { Home } from './pages/Home'
import { Wizard } from './pages/Wizard'
import { Workspace } from './pages/Workspace'
import { useApp } from './stores/app'
import { useWorkspace } from './stores/workspace'

export function App() {
  const settings = useApp((s) => s.settings)
  const connection = useApp((s) => s.connection)
  const project = useWorkspace((s) => s.project)
  const codingOpen = useApp((s) => s.codingOpen)
  const setCodingOpen = useApp((s) => s.setCodingOpen)
  const [ready, setReady] = useState(false)
  const [startError, setStartError] = useState<string | null>(null)
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    setStartError(null)
    useApp
      .getState()
      .init()
      .then(() => setReady(true), (e) => setStartError(errorMessage(e)))
  }, [attempt])

  if (startError && (!ready || !settings)) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center text-sm">
        <p className="text-danger">I could not start: {startError}</p>
        <Button onClick={() => setAttempt((n) => n + 1)}>Try again</Button>
      </div>
    )
  }

  if (!ready || !settings) {
    return <div className="flex h-full items-center justify-center text-sm text-faint">Starting RulZ Coding Agent…</div>
  }

  let page
  if (!settings.firstRunDone) page = <Wizard />
  else if (project) page = <Workspace />
  else if (connection.status !== 'connected' && connection.status !== 'checking') page = <NotConnectedScreen />
  else page = <Home />

  return (
    <TooltipProvider>
      {page}
      <SettingsDialog />
      {/* Here, not in a page: a coding practice run opens other projects while it runs, and the dialog stays. */}
      <CodingPracticeDialog open={codingOpen} onOpenChange={setCodingOpen} />
      <Toaster
        theme={settings.theme === 'light' ? 'light' : settings.theme === 'system' ? 'system' : 'dark'}
        position="bottom-right"
        richColors
        closeButton
        toastOptions={{ style: { whiteSpace: 'pre-wrap' } }}
      />
    </TooltipProvider>
  )
}
