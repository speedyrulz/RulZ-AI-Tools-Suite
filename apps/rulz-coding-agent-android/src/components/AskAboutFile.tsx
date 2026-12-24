import { MessageCircleQuestion } from 'lucide-react'
import { useComposer } from '../stores/composer'
import { useUi } from '../stores/ui'
import { useWorkspace } from '../stores/workspace'
import { IconButton } from './ui'

/** Puts the file's path into the message box and goes to the chat. Never sends, and leaves the keyboard closed. */
export function AskAboutFile({ path, onDone }: { path: string; onDone?: () => void }) {
  const ask = (): void => {
    const { project, prompt } = useWorkspace.getState()
    if (!project) return
    // While the agent is asking, the path is part of the answer.
    useComposer.getState().addPath(project.path, path, prompt?.kind === 'question' ? prompt.id : undefined)
    onDone?.()
    useUi.getState().setTab('chat')
  }
  return (
    <IconButton label="Ask about this file" onClick={ask}>
      <MessageCircleQuestion size={20} />
    </IconButton>
  )
}
