import { useEffect } from 'react'
import { errorMessage, invoke } from '../lib/api'
import { createBrowseStore } from '../lib/browseLogic'
import { isUnknownChannel } from '../lib/modeLogic'
import { useLink } from './link'
import { useUi } from './ui'
import { useWorkspace } from './workspace'

export const useBrowse = createBrowseStore({
  list: (project, dir) => invoke('files:list', project, dir),
  read: (project, path) => invoke('files:read', project, path),
  isUnknown: isUnknownChannel,
  // Without the quoted parts: the computer's own errors name the file ("src/connection.ts" doesn't exist.).
  isConnection: (e) => /connection|Not connected|took too long/i.test(errorMessage(e).replace(/"[^"]*"/g, '')),
  message: errorMessage
})

/** Keeps the scope (computer and project) current whatever tab is showing: a switch drops the folder, the file and late answers. */
const syncScope = (): void => {
  const computer = useLink.getState().currentId
  const project = useWorkspace.getState().project?.path ?? null
  useBrowse.getState().setScope(computer && project ? { computer, project } : null)
}
useLink.subscribe(syncScope)
useWorkspace.subscribe(syncScope)
syncScope()

/**
 * Finds out whether the connected computer knows `files:list` (an older one answers "Unknown request"), so the
 * Browse tab is shown only when it works. Asked again after a reconnect or a project switch while the answer is
 * no (the computer's app may have been updated). Returns true when the tab should show.
 */
export function useBrowseSupported(): boolean {
  const computer = useLink((s) => s.currentId)
  const project = useWorkspace((s) => s.project?.path ?? null)
  const linked = useLink((s) => s.state.kind === 'connected')
  const supported = useBrowse((s) => (computer ? s.supported[computer] === true : false))
  useEffect(() => {
    if (!computer || !project || !linked) return
    void useBrowse.getState().probe({ computer, project })
  }, [computer, project, linked])
  // The tab is open when the computer turns out not to support it (a reconnect to an older one): back to Chat.
  useEffect(() => {
    if (!supported && useUi.getState().tab === 'browse') useUi.getState().setTab('chat')
  }, [supported])
  return supported
}

/** For the Android back button: goes up a folder (or closes the file) while the Browse tab is showing. */
export function browseBack(): boolean {
  const ui = useUi.getState()
  return ui.view === 'workspace' && ui.tab === 'browse' && useBrowse.getState().back()
}
