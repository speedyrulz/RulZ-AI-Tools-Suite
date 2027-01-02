import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { Toaster, toast } from 'sonner'
import { TooltipProvider } from './components/ui'
import { PageBoundary } from './components/PageBoundary'
import { NavRail } from './components/shell/NavRail'
import { TopBar } from './components/shell/TopBar'
import { ThemeChooser } from './components/shell/ThemeChooser'
import { ModelPicker } from './components/models/ModelPicker'
import { LogDialog } from './components/models/LogDialog'
import { ToolApprovalDialog } from './components/chat/ToolCalls'
import { ChatPage } from './pages/ChatPage'
import { AdventurePage } from './pages/AdventurePage'
import { ModelsPage } from './pages/ModelsPage'
import { ReversePage } from './pages/ReversePage'
import { McpPage } from './pages/McpPage'
import { DeveloperPage } from './pages/DeveloperPage'
import { useMcp } from './stores/mcp'
import { useServer } from './stores/server'
import { SettingsPage } from './pages/SettingsPage'
import { VastPage } from './pages/VastPage'
import { useRemote } from './stores/remote'
import { DatasetPage } from './pages/DatasetPage'
import { OpenRouterPage } from './pages/OpenRouterPage'
import { useCloud } from './stores/cloud'
import { useBench } from './stores/bench'
import { useJudge } from './stores/judge'
import { useRag } from './stores/rag'
import { DiscoverPage } from './pages/DiscoverPage'
import { openTarget } from './hooks/usePageTarget'
import { useShortcuts } from './hooks/useShortcuts'
import { on } from './lib/api'
import { watchDamagedFiles } from './lib/damagedFiles'
import { useApp, type Page } from './stores/app'
import { useChat } from './stores/chat'
import { useModels } from './stores/models'
import { useAdventure } from './stores/adventure'
import { useNovel } from './stores/novel'

// Its text editor is about a third of the window's code, so it is loaded at the first visit and not at start.
const WritingPage = lazy(() => import('./pages/WritingPage').then((m) => ({ default: m.WritingPage })))

/** How an error message names each page. */
const PAGE_NAMES: Record<Page, string> = {
  chat: 'Chat',
  writing: 'Writing',
  adventure: 'Adventure',
  re: 'Reverse Engineering',
  models: 'My Models',
  mcp: 'MCP Tools',
  settings: 'Settings',
  discover: 'Discover',
  developer: 'Developer',
  vast: 'vast.ai',
  openrouter: 'OpenRouter',
  datasets: 'Datasets'
}

export function App() {
  const page = useApp((s) => s.page)
  const theme = useApp((s) => s.settings?.theme)
  const [ready, setReady] = useState(false)
  const startFailures = useRef<string[]>([])
  useShortcuts()
  // A notification was clicked.
  useEffect(() => on('notify:open', openTarget), [])

  useEffect(() => {
    // Each init runs once even though StrictMode runs this effect twice in development.
    let cancelled = false
    // A failing init must not leave the window on "Starting..." for good: report it and go on.
    const step = async (name: string, init: () => Promise<void>): Promise<void> => {
      try {
        await init()
      } catch (e) {
        console.error(`Start-up: ${name} failed`, e)
        // The Toaster mounts only once the window is ready, so the message waits until then.
        startFailures.current.push(`Could not start ${name}: ${e instanceof Error ? e.message : String(e)}`)
      }
    }
    void (async () => {
      try {
        await step('settings', () => useApp.getState().init())
        await step('models', () => useModels.getState().init())
        await step('tools', () => useMcp.getState().init())
        await step('server', () => useServer.getState().init())
        await step('chats', () => useChat.getState().init())
        await step('Writing', () => useNovel.getState().init())
        await step('Adventure', () => useAdventure.getState().init())
        // Not awaited: a slow or failing vast.ai read must not hold up the start (it reports its own error).
        void useRemote.getState().init()
        void useCloud.getState().init()
        void useJudge.getState().init()
        // A benchmark can be running already (the window was reloaded): chats and jobs here wait for it.
        void useBench.getState().init()
        void useRag.getState().init().catch(() => undefined)
      } finally {
        if (!cancelled) setReady(true)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  // A parent's effect runs after its children's, so the Toaster is listening by now.
  useEffect(() => {
    if (!ready) return
    for (const msg of startFailures.current.splice(0)) toast.error(msg)
    return watchDamagedFiles()
  }, [ready])

  if (!ready) {
    return <div className="flex h-full items-center justify-center text-sm text-faint">Starting RulZ LLM Suite…</div>
  }

  return (
    <TooltipProvider>
      <div className="flex h-full">
        <NavRail />
        <div className="flex min-w-0 flex-1 flex-col">
          <TopBar />
          <main className="min-h-0 flex-1">
            {/* One per page: an error in one page leaves the menu and the other pages usable. */}
            <PageBoundary key={page} name={PAGE_NAMES[page]}>
              {page === 'chat' && <ChatPage />}
              {page === 'writing' && (
                <Suspense fallback={null}>
                  <WritingPage />
                </Suspense>
              )}
              {page === 'adventure' && <AdventurePage />}
              {page === 're' && <ReversePage />}
              {page === 'models' && <ModelsPage />}
              {page === 'mcp' && <McpPage />}
              {page === 'settings' && <SettingsPage />}
              {page === 'discover' && <DiscoverPage />}
              {page === 'developer' && <DeveloperPage />}
              {page === 'vast' && <VastPage />}
              {page === 'openrouter' && <OpenRouterPage />}
              {page === 'datasets' && <DatasetPage />}
            </PageBoundary>
          </main>
        </div>
      </div>
      <ModelPicker />
      <LogDialog />
      {/* Here rather than in the chat, so a tool waiting for approval is seen on every page. */}
      <ToolApprovalDialog />
      <ThemeChooser />
      <Toaster
        theme={theme === 'light' ? 'light' : theme === 'system' ? 'system' : 'dark'}
        position="bottom-right"
        offset={{ bottom: 'calc(var(--composer-height, 0px) + 24px)' }}
        richColors
        closeButton
        toastOptions={{ style: { whiteSpace: 'pre-wrap' } }}
      />
    </TooltipProvider>
  )
}
