import { Copy, TriangleAlert, X } from 'lucide-react'
import { toast } from 'sonner'
import { type TypedKind } from '../../../lib/guidedSceneView'
import { useGuided } from '../../../stores/guided'
import { useGuidedScene } from '../../../stores/guidedScene'
import { Button, IconButton, Textarea } from '../../ui'

/** "Changed on another screen" with Keep mine (sends the typed text again, on the fresh ids) and Use theirs (drops it). */
export function TypedNotice({ kind, id, mineLabel = 'Keep mine', theirsLabel = 'Use theirs' }: { kind: TypedKind; id: string; mineLabel?: string; theirsLabel?: string }) {
  useGuidedScene((s) => s.tick)
  const st = useGuidedScene.getState().typedState(kind, id)
  if (!st.conflict) return null
  return (
    <div role="alert" className="flex flex-wrap items-center gap-2 text-xs text-warn-text">
      <span>Changed on another screen. What you typed is kept.</span>
      <Button size="sm" onClick={() => useGuidedScene.getState().keepMine(kind, id)}>
        {mineLabel}
      </Button>
      <Button size="sm" variant="ghost" onClick={() => useGuidedScene.getState().useTheirs(kind, id)}>
        {theirsLabel}
      </Button>
    </div>
  )
}

/** A text box whose text is kept in the scene store (never lost on a conflict, an error or a late answer). */
export function TypedArea({
  kind,
  id,
  rows = 3,
  placeholder,
  label,
  disabled
}: {
  kind: TypedKind
  id: string
  rows?: number
  placeholder?: string
  label: string
  disabled?: boolean
}) {
  useGuidedScene((s) => s.tick)
  const text = useGuidedScene.getState().typed(kind, id)
  return (
    <div className="space-y-1">
      <Textarea aria-label={label} rows={rows} value={text} disabled={disabled} placeholder={placeholder} onChange={(e) => useGuidedScene.getState().setTyped(kind, id, e.target.value)} />
      <TypedNotice kind={kind} id={id} />
    </div>
  )
}

const TONE = {
  danger: 'border-danger-border bg-danger-bg text-danger-text',
  warn: 'border-warn/30 bg-warn/10 text-warn-text',
  info: 'border-border bg-panel-2 text-body'
} as const

/** The sentence a call that did not go through left (stale, busy, an error). */
export function SceneBanner() {
  const banner = useGuidedScene((s) => s.banner)
  const open = useGuidedScene((s) => s.open)
  if (!banner) return null
  return (
    <div role={banner.tone === 'danger' ? 'alert' : 'status'} className={`flex items-start gap-2 rounded-xl border px-3 py-2 text-[13px] ${TONE[banner.tone]}`}>
      <TriangleAlert size={16} className="mt-0.5 shrink-0" aria-hidden />
      <span className="min-w-0 flex-1">{banner.text}</span>
      {banner.action === 'openInEditor' && open && (
        <Button size="sm" onClick={() => void useGuided.getState().openInEditor(open.sceneId)}>
          Open in the Editor
        </Button>
      )}
      <IconButton size="sm" label="Dismiss" className="-my-1 size-7" onClick={() => useGuidedScene.getState().dismissBanner()}>
        <X size={14} />
      </IconButton>
    </div>
  )
}

/** Text that was typed for something that is gone: shown once, with Copy. */
export function Orphans() {
  const orphans = useGuidedScene((s) => s.orphans)
  if (orphans.length === 0) return null
  return (
    <div className="space-y-2">
      {orphans.map((o) => (
        <div key={o.id} role="status" className="space-y-1.5 rounded-xl border border-warn/30 bg-warn/10 p-3 text-[13px] text-warn-text">
          <p className="font-medium">Not sent: {o.label}</p>
          <p className="text-xs">What it was typed for is gone, so it was not sent. It is shown here once.</p>
          <pre className="max-h-40 overflow-auto rounded-lg bg-panel-2 p-2 text-xs break-words whitespace-pre-wrap text-body">{o.text}</pre>
          <div className="flex gap-2">
            <Button
              size="sm"
              onClick={() => {
                void navigator.clipboard.writeText(o.text).then(
                  () => toast.message('Copied.'),
                  () => toast.error('Could not copy. Select the text and copy it yourself.')
                )
              }}
            >
              <Copy size={14} aria-hidden /> Copy
            </Button>
            <Button size="sm" variant="ghost" onClick={() => useGuidedScene.getState().dismissOrphan(o.id)}>
              Dismiss
            </Button>
          </div>
        </div>
      ))}
    </div>
  )
}

export function Section({ title, children, hint }: { title: string; children: React.ReactNode; hint?: string }) {
  return (
    <section className="space-y-2 rounded-xl border border-border bg-panel p-3">
      <div>
        <h3 className="text-[13px] font-semibold">{title}</h3>
        {hint && <p className="text-xs text-faint">{hint}</p>}
      </div>
      {children}
    </section>
  )
}
