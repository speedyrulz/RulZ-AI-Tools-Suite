import { useEffect, useLayoutEffect, useRef } from 'react'
import { Toaster } from 'sonner'
import { FinishMissingDialog } from './components/grid/FinishMissing'
import { NavRail } from './components/shell/NavRail'
import { AddToSweepDialog } from './components/results/AddToSweep'
import { ZoomInDialog } from './components/results/ZoomIn'
import { TopBar } from './components/shell/TopBar'
import { TooltipProvider } from './components/ui'
import { HistoryPage } from './pages/HistoryPage'
import { LoraMergePage } from './pages/LoraMergePage'
import { MergePage } from './pages/MergePage'
import { QuantizePage } from './pages/QuantizePage'
import { QueuePage } from './pages/QueuePage'
import { ResultsPage } from './pages/ResultsPage'
import { ServerPage } from './pages/ServerPage'
import { SettingsPage } from './pages/SettingsPage'
import { SweepPage } from './pages/SweepPage'
import { useApp, type Page } from './stores/app'
import { useDiff } from './stores/diffmap'
import { useCombine } from './stores/combine'
import { useExtract } from './stores/extract'
import { useGrid } from './stores/grid'
import { useScores } from './stores/scores'
import { useHistory } from './stores/history'
import { useLoraMerge } from './stores/loraMerge'
import { useMerge } from './stores/merge'
import { useQuant } from './stores/quant'
import { useQueue } from './stores/queue'
import { useMeasure } from './stores/quantMeasure'
import { useMix } from './stores/quantMix'
import { useRentals } from './stores/quantRentals'
import { useVerify } from './stores/quantVerify'

function CurrentPage({ page }: { page: Page }) {
  switch (page) {
    case 'merge':
      return <MergePage />
    case 'loras':
      return <LoraMergePage />
    case 'quantize':
      return <QuantizePage />
    case 'sweep':
      return <SweepPage />
    case 'queue':
      return <QueuePage />
    case 'results':
      return <ResultsPage />
    case 'history':
      return <HistoryPage />
    case 'server':
      return <ServerPage />
    case 'settings':
      return <SettingsPage />
  }
}

export function App() {
  const page = useApp((s) => s.page)
  const theme = useApp((s) => s.settings?.theme ?? 'dark')
  const ready = useApp((s) => s.settings !== null)
  const init = useApp((s) => s.init)
  const setTheme = useApp((s) => s.setTheme)

  // One scroll area serves every page: a new page starts at its top, not where the last one was left.
  const main = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    if (main.current) main.current.scrollTop = 0
  }, [page])

  useEffect(() => init(), [init])
  // Merge jobs are followed for the whole session, also while another page is open.
  useEffect(() => useMerge.getState().init(), [])
  useEffect(() => useLoraMerge.getState().init(), [])
  useEffect(() => useExtract.getState().init(), [])
  useEffect(() => useCombine.getState().init(), [])
  useEffect(() => useDiff.getState().init(), [])
  useEffect(() => useQuant.getState().init(), [])
  useEffect(() => useMeasure.getState().init(), [])
  useEffect(() => useMix.getState().init(), [])
  // Rented machines are followed for the whole session too: the badge on the Quantize entry is seen from every page.
  useEffect(() => useRentals.getState().init(), [])
  useEffect(() => useVerify.getState().init(), [])
  useEffect(() => useGrid.getState().init(), [])
  useEffect(() => useScores.getState().init(), [])
  useEffect(() => useHistory.getState().init(), [])
  // The queue is followed for the whole session too: the count beside its icon and the buttons on the other pages need it.
  useEffect(() => useQueue.getState().init(), [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === 'l') {
        e.preventDefault()
        void setTheme(useApp.getState().settings?.theme === 'light' ? 'dark' : 'light')
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [setTheme])

  return (
    <TooltipProvider>
      <div className="flex h-full flex-col bg-bg text-text">
        <TopBar />
        <div className="flex min-h-0 flex-1">
          <NavRail />
          <main ref={main} className="min-w-0 flex-1 overflow-y-auto">
            <div className="mx-auto max-w-[1280px] p-8">{ready ? <CurrentPage page={page} /> : <p className="text-[13px] text-muted">Loading your settings.</p>}</div>
          </main>
        </div>
      </div>
      <FinishMissingDialog />
      <ZoomInDialog />
      <AddToSweepDialog />
      <Toaster theme={theme} position="bottom-right" />
    </TooltipProvider>
  )
}
