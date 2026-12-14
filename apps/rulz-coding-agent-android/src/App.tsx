import { useEffect, useState } from 'react'
import { App as CapacitorApp } from '@capacitor/app'
import { Toaster } from 'sonner'
import { ApprovalSheet } from './components/ApprovalSheet'
import { LinkBanner } from './components/LinkStatus'
import { ShareHost } from './components/ShareHost'
import { Button, Sheet } from './components/ui'
import { parsePairingLink, type Computer } from './lib/computers'
import { link } from './lib/remote'
import { isNative, loadPref, onBackButton, onPairingLink, onResume, savePref } from './lib/native'
import { Computers, Connecting } from './pages/Computers'
import { Projects } from './pages/Projects'
import { Settings } from './pages/Settings'
import { Workspace } from './pages/Workspace'
import { useAlerts } from './stores/alerts'
import { browseBack } from './stores/browse'
import { isDarkTheme, useApp } from './stores/app'
import { useLink } from './stores/link'
import { useModes } from './stores/modes'
import { useUi } from './stores/ui'
import { allLinks, setAppActive } from './stores/watchers'
import { useWorkspace } from './stores/workspace'

let started = false

/** Runs the blur handlers of the focused field first: Settings saves on blur, and a removed element may never fire one. */
function blurActive(): void {
  ;(document.activeElement as HTMLElement | null)?.blur?.()
}

/** Asks again for the modes of the model in use (a reconnect, or the app back in the front): the model may have been reloaded meanwhile. */
function refreshModes(reconnected: boolean): void {
  const modes = useModes.getState()
  modes.forComputer(useLink.getState().currentId)
  void (reconnected ? modes.reconnected() : modes.refreshWanted())
}

/** A value of a tapped notification's link (rulzagent://open/project?c=<computer id>&tap=<mark>), if it has it. */
function linkParam(url: string, name: string): string | null {
  const m = new RegExp(`[?&]${name}=([^&#]*)`).exec(url)
  if (!m) return null
  try {
    return decodeURIComponent(m[1]) || null
  } catch {
    return null
  }
}

/** Taps already handled (their one-time marks), kept across restarts: Android hands the same link over again when it restores the app. */
let handledTaps: Promise<string[]> | null = null

/**
 * Whether a tapped link is new: true the first time its one-time mark is seen, false after (the activity restored
 * from Recents, or the link delivered twice at start), and null when it has no mark (the status: ongoing
 * notification, tile, widget; or a link from before 0.23.0), which opens the app but never tries a refused computer.
 */
async function firstTap(url: string): Promise<boolean | null> {
  const mark = linkParam(url, 'tap')
  if (!mark) return null
  handledTaps ??= loadPref<string[]>('handledTaps', []).catch(() => [])
  const list = await handledTaps
  if (list.includes(mark)) return false
  // Marked before the save: a second delivery of the same link meanwhile sees it.
  list.push(mark)
  if (list.length > 50) list.splice(0, list.length - 50)
  await savePref('handledTaps', list).catch(() => undefined)
  return true
}

/** Goes to the open project, once the workspace has it. */
function showProject(): void {
  if (!useWorkspace.getState().project) return
  useUi.getState().go('workspace')
  useUi.getState().setTab('chat')
}

/**
 * A tapped notification: chooses its computer (if another one is on screen) and goes to its project once that
 * computer's state has loaded. The tap can come before the saved computers have loaded (the app was started by it).
 */
function openFromNotification(computerId: string | null, retry: boolean): void {
  const links = useLink.getState()
  if (!links.loaded) {
    const off = useLink.subscribe((s) => {
      if (!s.loaded) return
      off()
      openFromNotification(computerId, retry)
    })
    return
  }
  const syncedAt = useWorkspace.getState().synced
  const target = computerId && links.computers.some((c) => c.id === computerId) ? computerId : links.currentId
  if (!target) return
  if (target !== links.currentId) {
    // Choosing a refused computer tries it: only on a tap that is about it, not on the status.
    if (!retry && links.computers.find((c) => c.id === target)?.denied) return
    links.select(target)
  } else if (retry && computerId === target && link.state.kind === 'denied' && link.target?.id === target) {
    // The tapped computer turned the phone away before: the tap is the owner's own try, like choosing it.
    link.retryNow()
  } else if (useWorkspace.getState().project) {
    showProject()
    return
  }
  // Once the computer's state has loaded (it may still be connecting, e.g. when the tap started the app). Given up after a while.
  const off = useWorkspace.subscribe((s) => {
    if (useLink.getState().currentId !== target) return stop()
    if (s.synced <= syncedAt) return
    stop()
    showProject()
  })
  const timer = setTimeout(() => off(), 60_000)
  const stop = (): void => {
    clearTimeout(timer)
    off()
  }
}

/** Wires up the connection and the phone's buttons once. */
function start(askToPair: (c: Omit<Computer, 'id'>) => void): void {
  if (started) return
  started = true
  void useApp.getState().init()
  void useLink.getState().load()
  void useAlerts.getState().init()

  // After every (re)connection, load everything again: things may have changed while away.
  link.onState((s) => {
    if (s.kind !== 'connected') return
    void useApp.getState().resync()
    void useWorkspace.getState().resync()
    refreshModes(true)
  })
  let active = true
  // The computer on screen's connection; the watchers of the other computers follow setAppActive (stores/watchers.ts).
  const updateBackoff = (): void => { link.backgroundIdle = !active && !useWorkspace.getState().running }
  const setActive = (isActive: boolean): void => {
    active = isActive
    updateBackoff()
    setAppActive(isActive)
  }
  useWorkspace.subscribe(updateBackoff)
  if (isNative) void CapacitorApp.addListener('appStateChange', ({ isActive }) => setActive(isActive))
  else document.addEventListener('visibilitychange', () => setActive(document.visibilityState === 'visible'))
  onResume(() => {
    setActive(true)
    // Every connection: a refused one (wrong code, locked) stays as it is, the others reconnect or check they still work.
    for (const l of allLinks()) void l.check()
    refreshModes(false)
  })
  onPairingLink((url) => {
    // A tapped notification (rulzagent://open/project?c=<computer>): choose that computer and go to its project; a pending approval shows itself.
    // Only a new tap counts as the owner's own try of a refused computer; one handled before (the app restored from
    // Recents hands the same link over again) does nothing. The status (open/status, no mark) only opens the app.
    if (/^rulzagent:\/\/open\b/i.test(url)) {
      void firstTap(url).then((fresh) => {
        if (fresh === false) return
        openFromNotification(linkParam(url, 'c'), fresh === true && !/^rulzagent:\/\/open\/status\b/i.test(url))
      })
      return
    }
    const parsed = parsePairingLink(url)
    if (parsed) askToPair(parsed)
  })
  onBackButton(() => {
    // An unanswered approval stays up; the back button leaves the app instead of refusing by accident.
    if (document.querySelector('[role="dialog"]')) {
      if (useWorkspace.getState().prompt?.kind === 'approval') return false
      blurActive()
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true }))
      return true
    }
    // In the Browse tab, back closes the open file or goes up a folder first.
    if (browseBack()) return true
    const ui = useUi.getState()
    if (ui.view === 'projects') return false
    blurActive()
    ui.back()
    return true
  })
}

export function App() {
  const loaded = useLink((s) => s.loaded)
  const currentId = useLink((s) => s.currentId)
  const ready = useApp((s) => !!s.settings)
  const theme = useApp((s) => s.theme)
  const view = useUi((s) => s.view)
  const project = useWorkspace((s) => s.project)
  const [pairing, setPairing] = useState<Omit<Computer, 'id'> | null>(null)
  const add = useLink((s) => s.add)

  useEffect(() => start(setPairing), [])

  // A different computer starts from a clean slate.
  useEffect(() => {
    useApp.setState({ settings: null, info: null })
    useWorkspace.setState({ project: null, timeline: [], tasks: [], running: false, prompt: null, run: null })
    useUi.setState({ view: 'projects' })
  }, [currentId])

  let page
  if (!loaded) page = <div className="flex h-full items-center justify-center text-sm text-faint">Starting…</div>
  else if (!currentId) page = <Computers />
  else if (!ready) page = <Connecting />
  else if (view === 'settings') page = <Settings />
  else if (view === 'workspace' && project) page = <Workspace />
  else page = <Projects />

  return (
    <>
      {page}
      {ready && currentId && <LinkBanner />}
      {ready && currentId && <ApprovalSheet />}
      {loaded && <ShareHost />}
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
          This phone will be able to see and control RulZ Coding Agent on <b className="text-text">{pairing?.name}</b> ({pairing?.host}:{pairing?.port}). Only
          continue if you just scanned the QR code on your own computer.
        </p>
      </Sheet>
      <Toaster theme={isDarkTheme(theme) ? 'dark' : 'light'} position="top-center" richColors closeButton offset={{ top: 'calc(var(--safe-area-inset-top, 0px) + 12px)' }} toastOptions={{ style: { whiteSpace: 'pre-wrap' } }} />
    </>
  )
}
