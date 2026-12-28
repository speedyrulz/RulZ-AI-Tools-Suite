import { App as CapacitorApp } from '@capacitor/app'
import { Clapperboard, Images, ListOrdered, Wand2, type LucideIcon } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Toaster } from 'sonner'
import { ItemSheet } from './components/ItemSheet'
import { LinkBanner } from './components/LinkStatus'
import { previews, thumbs } from './components/Pictures'
import { Button, Sheet } from './components/ui'
import { parsePairingLink, type Computer } from './lib/computers'
import { clearDownloads } from './lib/files'
import { cn } from './lib/format'
import { activeCount } from './lib/jobs'
import { isNative, onBackButton, onPairingLink, onResume } from './lib/native'
import { link } from './lib/remote'
import { Computers, Connecting } from './pages/Computers'
import { Create } from './pages/Create'
import { Gallery } from './pages/Gallery'
import { Queue } from './pages/Queue'
import { Settings } from './pages/Settings'
import { Video } from './pages/Video'
import { useAlerts } from './stores/alerts'
import { useApp } from './stores/app'
import { useCatalog } from './stores/catalog'
import { useCreate } from './stores/create'
import { useGallery, usePicker } from './stores/gallery'
import { useJobs } from './stores/jobs'
import { useLink } from './stores/link'
import { useUi, type Tab } from './stores/ui'
import { useVideo } from './stores/video'

let started = false

/** Wires up the connection, the computer's events and the phone's buttons once. */
function start(askToPair: (c: Omit<Computer, 'id'>) => void): void {
  if (started) return
  started = true
  void useApp.getState().init()
  void useLink.getState().load()
  void useAlerts.getState().init()
  void clearDownloads()

  // What the computer pushes.
  link.on('jobs', (jobs) => useJobs.getState().set(jobs))
  link.on('servers', (statuses) => useCatalog.getState().setStatuses(statuses))
  link.on('libraryAdded', (items) => {
    useGallery.getState().added(items)
    usePicker.getState().added(items)
  })

  // After every (re)connection: read what the computer offers and its queue again, then make the forms ready. The
  // forms are kept as they are (the recipes may have changed, which init checks).
  link.onState((s) => {
    if (s.kind !== 'connected') return
    useApp.setState({ connectedOnce: true })
    // Pictures the computer was said to lack (or that failed) are asked for again.
    thumbs.forgetMissing()
    previews.forgetMissing()
    void (async () => {
      void useJobs.getState().refresh()
      await useCatalog.getState().load()
      await Promise.all([useCreate.getState().init(), useVideo.getState().init()])
      // A list that failed to load is asked for again too; one that was never opened loads when it is.
      const gallery = useGallery.getState()
      if (gallery.items.length > 0 || gallery.error) void gallery.refresh()
      if (usePicker.getState().error) void usePicker.getState().refresh()
    })()
  })

  let active = true
  const updateBackoff = (): void => {
    link.backgroundIdle = !active && activeCount(useJobs.getState().jobs) === 0
  }
  useJobs.subscribe(updateBackoff)
  if (isNative) void CapacitorApp.addListener('appStateChange', ({ isActive }) => { active = isActive; updateBackoff() })
  else document.addEventListener('visibilitychange', () => { active = document.visibilityState === 'visible'; updateBackoff() })
  onResume(() => {
    active = true
    updateBackoff()
    void link.check()
  })
  onPairingLink((url) => {
    // A tapped notification (rulzstudio://open/queue): show the queue.
    if (/^rulzstudio:\/\/open\b/i.test(url)) return void useUi.getState().setTab('queue')
    const parsed = parsePairingLink(url)
    if (parsed) askToPair(parsed)
  })
  onBackButton(() => {
    if (document.querySelector('[role="dialog"]')) {
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
      return true
    }
    const ui = useUi.getState()
    if (ui.view === 'settings') {
      ui.go('main')
      return true
    }
    if (ui.tab !== 'create') {
      ui.setTab('create')
      return true
    }
    return false
  })
}

const TABS: { id: Tab; label: string; icon: LucideIcon }[] = [
  { id: 'create', label: 'Create', icon: Wand2 },
  { id: 'video', label: 'Video', icon: Clapperboard },
  { id: 'queue', label: 'Queue', icon: ListOrdered },
  { id: 'gallery', label: 'Gallery', icon: Images }
]

function NavBar() {
  const tab = useUi((s) => s.tab)
  const setTab = useUi((s) => s.setTab)
  const active = useJobs((s) => activeCount(s.jobs))
  return (
    <nav className="pb-safe px-safe shrink-0 border-t border-border bg-panel">
      <div className="grid grid-cols-4">
        {TABS.map((t) => (
          <button key={t.id} className={cn('relative flex h-14 flex-col items-center justify-center gap-0.5 text-[11.5px]', tab === t.id ? 'text-accent-text' : 'text-muted active:bg-hover')} onClick={() => setTab(t.id)} aria-current={tab === t.id ? 'page' : undefined}>
            <t.icon size={20} />
            {t.label}
            {t.id === 'queue' && active > 0 && <span className="absolute top-1.5 left-[calc(50%+8px)] min-w-4 rounded-full bg-accent px-1 text-center text-[10px] leading-4 font-medium text-accent-fg tabular-nums">{active}</span>}
          </button>
        ))}
      </div>
    </nav>
  )
}

function Main() {
  const tab = useUi((s) => s.tab)
  // Every tab stays mounted (hidden when not shown), so a form, the queue and the Gallery's scroll position stay as they were.
  const pane = (id: Tab): string => (tab === id ? 'h-full' : 'hidden')
  return (
    <div className="flex h-full flex-col">
      <div className="min-h-0 flex-1">
        <div className={pane('create')}>
          <Create />
        </div>
        <div className={pane('video')}>
          <Video />
        </div>
        <div className={pane('queue')}>
          <Queue />
        </div>
        <div className={pane('gallery')}>
          <Gallery />
        </div>
      </div>
      <NavBar />
    </div>
  )
}

export function App() {
  const loaded = useLink((s) => s.loaded)
  const currentId = useLink((s) => s.currentId)
  const ready = useApp((s) => s.connectedOnce)
  const theme = useApp((s) => s.theme)
  const view = useUi((s) => s.view)
  const [pairing, setPairing] = useState<Omit<Computer, 'id'> | null>(null)
  const add = useLink((s) => s.add)

  useEffect(() => start(setPairing), [])

  // A different computer starts from a clean slate (its recipes, queue and Gallery are its own).
  useEffect(() => {
    useApp.setState({ connectedOnce: false })
    useCatalog.getState().clear()
    useCreate.getState().reset()
    useVideo.getState().reset()
    useJobs.getState().clear()
    useGallery.getState().clear()
    usePicker.getState().clear()
    // Picture ids are only unique per computer.
    thumbs.clear()
    previews.clear()
    useUi.setState({ view: 'main', detailId: null })
  }, [currentId])

  let page
  if (!loaded) page = <div className="flex h-full items-center justify-center text-sm text-faint">Starting…</div>
  else if (!currentId) page = <Computers />
  else if (!ready) page = <Connecting />
  else
    page = (
      <>
        <div className={view === 'main' ? 'h-full' : 'hidden'}>
          <Main />
        </div>
        {view === 'settings' && <Settings />}
      </>
    )

  return (
    <>
      {page}
      {ready && currentId && <LinkBanner />}
      {ready && currentId && <ItemSheet />}
      <Sheet
        open={!!pairing}
        onOpenChange={(o) => !o && setPairing(null)}
        title={`Connect to ${pairing?.name}?`}
        footer={
          <>
            <Button onClick={() => setPairing(null)}>Cancel</Button>
            <Button
              variant="primary"
              onClick={() => {
                if (pairing) void add(pairing)
                setPairing(null)
              }}
            >
              Connect
            </Button>
          </>
        }
      >
        <p className="px-4 pb-4 text-[15px] text-muted">
          This phone will be able to start renders in RulZ Render on <b className="text-text">{pairing?.name}</b> ({pairing?.host}:{pairing?.port}), cancel its jobs, and look through its Gallery. Only continue if you just scanned the QR code on your own computer.
        </p>
      </Sheet>
      <Toaster theme={theme} position="top-center" richColors closeButton offset={{ top: 'calc(var(--safe-area-inset-top, 0px) + 12px)' }} toastOptions={{ style: { whiteSpace: 'pre-wrap' } }} />
    </>
  )
}
