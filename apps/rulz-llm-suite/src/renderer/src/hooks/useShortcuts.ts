import { useEffect } from 'react'
import { useApp, type Page } from '../stores/app'
import { useChat } from '../stores/chat'
import { useFind } from '../stores/find'
import { useModels } from '../stores/models'
import { isRunning } from '../lib/adventure'
import { useAdventure } from '../stores/adventure'
import { useNovel } from '../stores/novel'

export const SHORTCUTS: [string, string][] = [
  ['Ctrl+L', 'Open the model picker'],
  ['Ctrl+N', 'New chat'],
  ['Ctrl+1 … 9', 'Chat / My Models / MCP Tools / Developer / Settings / Reverse Engineering / Writing / Adventure / vast.ai (each page button shows its key)'],
  ['Ctrl+0', 'OpenRouter'],
  ['Ctrl+E', 'Eject all models'],
  ['Ctrl+B', 'Toggle the chat settings panel, or the side panel on the Writing page'],
  ['Ctrl+F', 'Find in the open chat, or search in the Writing editor'],
  ['Enter / Shift+Enter', 'Send / new line'],
  ['Esc', 'Stop generating (a chat reply, a Writing action or an adventure passage)'],
  ['1 … 4', 'Pick a choice in an adventure; Shift writes a visited one again'],
  ['F12', 'Developer tools']
]

export const PAGE_KEYS: Record<string, Page> = { '1': 'chat', '2': 'models', '3': 'mcp', '4': 'developer', '5': 'settings', '6': 're', '7': 'writing', '8': 'adventure', '9': 'vast', '0': 'openrouter' }

/**
 * Esc stops the reply only when nothing else used the key: closing a dialog or menu, or
 * cancelling an edit, must not also end the reply (or, on the approval dialog, the tool turn).
 */
function escapeStopsReply(e: KeyboardEvent): boolean {
  // Radix dialogs and menus call preventDefault when Esc closes them. Tooltips do too, but
  // closing a hover tooltip shouldn't keep the reply running.
  if (e.defaultPrevented && !document.querySelector('[role="tooltip"]')) return false
  if (document.querySelector('[role="dialog"], [role="alertdialog"], [role="menu"]')) return false
  // Fields use Esc to cancel their edit; only the message box stops the reply.
  const el = e.target instanceof Element ? e.target : null
  if (el?.closest('input, textarea, select, [contenteditable="true"]') && !el.closest('[data-composer]')) return false
  return true
}

/** What Esc does when no field, dialog or menu takes it. */
export function onEscape(e: KeyboardEvent): void {
  const app = useApp.getState()
  const chat = useChat.getState()
  // Only the reply of the chat on screen, where its Stop button is; one in the background stays.
  const shown = chat.generation && chat.generation.conversationId === chat.current?.id
  if (app.pickerOpen) return
  // The Writing editor is read-only while it writes, so Esc there stops the writing too (CodeMirror's own
  // panels, such as search, take Esc first and mark it handled).
  if (app.page === 'writing' && useNovel.getState().gen) {
    const inEditor = !e.defaultPrevented && !!(e.target instanceof Element && e.target.closest('.cm-editor'))
    if (inEditor || escapeStopsReply(e)) useNovel.getState().stop()
  } else if (app.page === 'adventure' && isRunning(useAdventure.getState().job)) {
    if (escapeStopsReply(e)) useAdventure.getState().abort()
  } else if (app.page === 'chat' && useFind.getState().open && document.querySelector('[role="search"]')) {
    // An open find bar goes first, wherever the focus is; the next Esc stops the reply.
    if (escapeStopsReply(e)) useFind.getState().closeBar()
  } else if (shown && escapeStopsReply(e)) chat.stop()
}

/** Goes to another page. The field with the cursor loses it first, as with a click: many fields save when they lose it. */
export function goTo(page: Page): void {
  const app = useApp.getState()
  if (app.page !== page && document.activeElement instanceof HTMLElement) document.activeElement.blur()
  app.setPage(page)
}

export function useShortcuts(): void {
  useEffect(() => {
    const onKey = (e: KeyboardEvent): void => {
      const app = useApp.getState()
      if (e.key === 'Escape') {
        onEscape(e)
        return
      }
      if (!e.ctrlKey || e.altKey) return
      const key = e.key.toLowerCase()
      // Behind an open dialog they would change the page under it, which drops what was typed in it. Ctrl+L still closes the
      // model picker, a dialog itself.
      if (document.querySelector('[role="dialog"], [role="alertdialog"]') && !(key === 'l' && app.pickerOpen)) {
        if (['l', 'n', 'e', 'b'].includes(key) || key in PAGE_KEYS) e.preventDefault()
        return
      }
      if (key === 'l') {
        e.preventDefault()
        if (app.pickerOpen) app.closePicker()
        else app.openPicker()
      } else if (key === 'n' && !e.shiftKey) {
        e.preventDefault()
        goTo('chat')
        void useChat.getState().newChat()
      } else if (key === 'e') {
        e.preventDefault()
        void useModels.getState().unloadAll()
      } else if (key === 'b') {
        e.preventDefault()
        if (app.page === 'writing') {
          useNovel.getState().togglePanel()
          return
        }
        const open = app.settings?.rightPanelOpen ?? true
        void app.updateSettings({ rightPanelOpen: !open })
      } else if (key in PAGE_KEYS) {
        e.preventDefault()
        goTo(PAGE_KEYS[key])
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
}
