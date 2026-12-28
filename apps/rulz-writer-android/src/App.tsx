import { useEffect, useState } from 'react'
import { App as CapacitorApp } from '@capacitor/app'
import { Toaster } from 'sonner'
import { LinkBanner } from './components/LinkStatus'
import { Button, Sheet } from './components/ui'
import { knownAs, parsePairingLink, sameComputer, type Computer } from './lib/computers'
import { link } from './lib/remote'
import { isNative, onBackButton, onPairingLink, onResume } from './lib/native'
import { CaptureOverlay, requestCaptureBack } from './pages/Capture'
import { Computers, Connecting } from './pages/Computers'
import { Projects } from './pages/Projects'
import { Adventures, AdventureNew } from './pages/Adventures'
import { AdventurePlay } from './pages/AdventurePlay'
import { listenForAdventureChanges, useAdventure } from './stores/adventure'
import { Settings } from './pages/Settings'
import { leaveProject, Workspace } from './pages/Workspace'
import { useAlerts } from './stores/alerts'
import { keepUnaddedNow, openCapture, useCapture } from './stores/capture'
import { isDarkTheme, useApp } from './stores/app'
import { afterConnect, initDraftSync } from './stores/draftSync'
import { keepDraftsNow, listenForFileChanges, useEntry, useScene } from './stores/editor'
import { listenForGuidedChanges, useGuided } from './stores/guided'
import { flushGuided, guidedReady } from './stores/guidedKeep'
import { useGoals } from './stores/goals'
import { useChapterCheck } from './stores/chapterCheck'
import { useInterview } from './stores/interview'
import { useJobs } from './stores/jobs'
import { useJobWatch, watchBusy } from './stores/jobWatch'
import { useLink } from './stores/link'
import { useOffline } from './stores/offline'
import { listenForProjectChanges, useProject } from './stores/project'
import { useResultPicks } from './stores/resultPicks'
import { useResume } from './stores/resume'
import { listenForLeaving } from './lib/speech'
import { useSavedNotes } from './stores/savedNotes'
import { useUi } from './stores/ui'

let started = false

/** Wires up the connection and the phone's buttons once. */
function start(askToPair: (c: Omit<Computer, 'id'>) => void): void {
  if (started) return
  started = true
  void useApp.getState().init()
  void useLink.getState().load()
  void useAlerts.getState().init()
  void useJobs.getState().init()
  void useInterview.getState().init()
  void useCapture.getState().init()
  void useGoals.getState().init()
  void useChapterCheck.getState().init()
  void useOffline.getState().init()
  void useResume.getState().ready()
  void useResultPicks.getState().ready()
  void useSavedNotes.getState().ready()
  void guidedReady()
  initDraftSync()
  // Switching apps or locking the phone pauses reading aloud.
  listenForLeaving()
  listenForProjectChanges()
  listenForFileChanges()
  listenForAdventureChanges()
  listenForGuidedChanges()

  // After every (re)connection: the computer let go of the project with the old connection, so open it again,
  // then send what was typed while away (also in other projects) and pick up what happened on the computer.
  link.onState((s) => {
    if (s.kind !== 'connected') return
    useApp.setState({ connectedOnce: true, offline: false })
    void useAdventure.getState().load()
    void useAdventure.getState().refresh()
    void afterConnect(async () => {
      // First: the screens below forget the finished jobs they are shown.
      void useJobWatch.getState().catchUpProject()
      const project = useProject.getState().state
      if (!project) return
      if (useUi.getState().tab === 'guided') void useGuided.getState().refresh()
      await useJobs.getState().refresh(project.folder)
    })
  })
  let active = true
  const updateBackoff = (): void => {
    link.backgroundIdle = !active && !watchBusy()
  }
  useJobWatch.subscribe(updateBackoff)
  const setActive = (now: boolean): void => {
    active = now
    updateBackoff()
    // The phone may close the app in the background: what was typed is written before that.
    if (now) return
    void keepDraftsNow()
    void keepUnaddedNow()
    void useResume.getState().flush()
    void useResultPicks.getState().flush()
    void useSavedNotes.getState().flush()
    void flushGuided()
    void useOffline.getState().flush()
  }
  if (isNative) void CapacitorApp.addListener('appStateChange', ({ isActive }) => setActive(isActive))
  else document.addEventListener('visibilitychange', () => setActive(document.visibilityState === 'visible'))
  onResume(() => {
    active = true
    updateBackoff()
    void link.check()
  })
  onPairingLink((url) => {
    // A tapped notification (rulzwriter://open/...): the app is already where the job is.
    if (/^rulzwriter:\/\/open\b/i.test(url)) return
    // The "Quick note" shortcut: the capture layer, over whatever is on screen.
    if (/^rulzwriter:\/\/capture\b/i.test(url)) {
      openCapture()
      return
    }
    const parsed = parsePairingLink(url)
    if (parsed) askToPair(parsed)
  })
  onBackButton(() => {
    // The quick note layer is on top of everything (sheets included): Back closes it first, asking when text would be lost.
    if (useUi.getState().captureOpen) {
      requestCaptureBack()
      return true
    }
    if (document.querySelector('[role="dialog"]')) {
      // The conflict sheet needs an answer; the back button must not skip it.
      if (useScene.getState().buffer?.conflict || useEntry.getState().buffer?.conflict) return true
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
      return true
    }
    const ui = useUi.getState()
    // Focus mode ends first; the back button does nothing else this time.
    if (ui.focus) {
      ui.setFocus(false)
      return true
    }
    if (ui.view === 'projects') return false
    if (ui.view === 'adventure-play') useAdventure.getState().close()
    if (ui.view === 'workspace') {
      if (ui.tab !== 'write') {
        ui.setTab('write')
        return true
      }
      void leaveProject().then((left) => left && useUi.getState().go('projects'))
      return true
    }
    // A field that saves when it is left (this phone's name) still has the focus, and going away does not count as leaving it.
    ;(document.activeElement as HTMLElement | null)?.blur?.()
    ui.back()
    return true
  })
}

export function App() {
  const loaded = useLink((s) => s.loaded)
  const currentId = useLink((s) => s.currentId)
  // "Work offline": the same pages without the computer, from the copies on this phone.
  const ready = useApp((s) => s.connectedOnce || s.offline)
  const theme = useApp((s) => s.theme)
  const view = useUi((s) => s.view)
  const project = useProject((s) => s.state)
  const [pairing, setPairing] = useState<Omit<Computer, 'id'> | null>(null)
  const add = useLink((s) => s.add)
  const replaces = useLink((s) => (pairing ? knownAs(s.computers, pairing) : undefined))

  useEffect(() => start(setPairing), [])

  // A different computer starts from a clean slate.
  useEffect(() => {
    useApp.setState({ connectedOnce: false, offline: false })
    useScene.getState().drop()
    useEntry.getState().drop()
    useProject.getState().reset()
    useJobs.getState().clear()
    useAdventure.getState().reset()
    useGuided.getState().reset(true)
    // The quick note layer stays open: a shared note may arrive before the computer has been found.
    useUi.setState({ view: 'projects', sceneId: null, focus: false })
  }, [currentId])

  let page
  if (!loaded) page = <div className="flex h-full items-center justify-center text-sm text-faint">Starting…</div>
  else if (!currentId) page = <Computers />
  else if (!ready) page = <Connecting />
  else if (view === 'settings') page = <Settings />
  else if (view === 'adventures') page = <Adventures />
  else if (view === 'adventure-new') page = <AdventureNew />
  else if (view === 'adventure-play') page = <AdventurePlay />
  else if (view === 'workspace' && project) page = <Workspace />
  else page = <Projects />

  return (
    <>
      {page}
      {/* Over the page (and any open sheet): works without the computer, the note waits on the phone. */}
      {loaded && <CaptureOverlay />}
      {ready && currentId && <LinkBanner />}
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
          This phone will be able to read and change the writing projects in RulZ LLM Suite on <b className="text-text">{pairing?.name}</b> ({pairing?.host}:{pairing?.port}). Only
          continue if you just scanned the QR code on your own computer.
        </p>
        {replaces && pairing && (
          <p className="px-4 pb-4 text-[15px] text-muted">
            {sameComputer(replaces, pairing)
              ? `This phone already knows this address as “${replaces.name}”. Connecting replaces its saved pairing code.`
              : `This phone already knows this computer as “${replaces.name}”, at ${replaces.host}:${replaces.port}. Connecting replaces that address.`}
          </p>
        )}
      </Sheet>
      <Toaster theme={isDarkTheme(theme) ? 'dark' : 'light'} position="top-center" richColors closeButton offset={{ top: 'calc(var(--safe-area-inset-top, 0px) + 12px)' }} toastOptions={{ style: { whiteSpace: 'pre-wrap' } }} />
    </>
  )
}
