import { Columns2, MessageSquare } from 'lucide-react'
import { ChatView } from '../components/chat/ChatView'
import { ConversationList } from '../components/chat/ConversationList'
import { InferencePanel } from '../components/chat/InferencePanel'
import { CompareView } from '../components/compare/CompareView'
import { Button } from '../components/ui'
import { usePageTarget } from '../hooks/usePageTarget'
import { useApp } from '../stores/app'
import { useCompare } from '../stores/compare'

export function ChatPage() {
  const panelOpen = useApp((s) => s.settings?.rightPanelOpen ?? true)
  const compare = useCompare((s) => s.active)
  const setCompare = useCompare((s) => s.setActive)
  usePageTarget('chat', (t) => {
    if (t.view !== 'compare') return
    setCompare(true)
    if (t.id) useCompare.getState().open(t.id)
  })
  return (
    <div className="flex h-full">
      {!compare && <ConversationList />}
      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex shrink-0 items-center gap-1 border-b border-border px-3 py-1" role="tablist" aria-label="Chat mode">
          <Button size="sm" variant={compare ? 'ghost' : 'secondary'} role="tab" aria-selected={!compare} onClick={() => setCompare(false)}>
            <MessageSquare size={14} aria-hidden /> Chat
          </Button>
          <Button size="sm" variant={compare ? 'secondary' : 'ghost'} role="tab" aria-selected={compare} onClick={() => setCompare(true)}>
            <Columns2 size={14} aria-hidden /> Compare
          </Button>
        </div>
        <div className="min-h-0 flex-1">{compare ? <CompareView onBack={() => setCompare(false)} /> : <ChatView />}</div>
      </div>
      {!compare && panelOpen && <InferencePanel />}
    </div>
  )
}
