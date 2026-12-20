import { useEffect } from 'react'
import { Toaster, toast } from 'sonner'
import { RentalDialogs } from './components/rental/Dialogs'
import { NavRail } from './components/shell/NavRail'
import { SendToNotices } from './components/shell/SendToNotices'
import { TopBar } from './components/shell/TopBar'
import { TooltipProvider } from './components/ui'
import { setNotifier } from './lib/notify'
import { CreatePage } from './pages/CreatePage'
import { EditPage } from './pages/EditPage'
import { GalleryPage } from './pages/GalleryPage'
import { QueuePage } from './pages/QueuePage'
import { RentalPage } from './pages/RentalPage'
import { SettingsPage } from './pages/SettingsPage'
import { TestPage } from './pages/TestPage'
import { VideoPage } from './pages/VideoPage'
import { WorkflowsPage } from './pages/WorkflowsPage'
import { useApp, type Page } from './stores/app'
import { bootStores, startEvents } from './stores/events'
import { useSendTo } from './stores/sendTo'

function CurrentPage({ page }: { page: Page }) {
  switch (page) {
    case 'create':
      return <CreatePage />
    case 'edit':
      return <EditPage />
    case 'video':
      return <VideoPage />
    case 'workflows':
      return <WorkflowsPage />
    case 'test':
      return <TestPage />
    case 'rental':
      return <RentalPage />
    case 'queue':
      return <QueuePage />
    case 'gallery':
      return <GalleryPage />
    case 'settings':
      return <SettingsPage />
  }
}

export function App() {
  const page = useApp((s) => s.page)
  const theme = useApp((s) => s.settings?.theme)
  const setTheme = useApp((s) => s.setTheme)

  useEffect(() => {
    setNotifier({ error: (m) => void toast.error(m), info: (m) => void toast(m) })
    const stop = startEvents()
    // A LoRA that another RulZ app handed over is taken only once everything is loaded (Create's start replaces the LoRAs)
    void bootStores().then(() => useSendTo.getState().start())
    return stop
  }, [])

  useEffect(() => {
    // Until the settings arrive, main.tsx's first-paint class stays.
    if (theme) document.documentElement.classList.toggle('dark', theme === 'dark')
  }, [theme])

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
          <main className="min-w-0 flex-1 overflow-y-auto">
            <CurrentPage page={page} />
          </main>
        </div>
      </div>
      <SendToNotices />
      <RentalDialogs />
      <Toaster theme={theme ?? 'dark'} position="bottom-right" richColors />
    </TooltipProvider>
  )
}
