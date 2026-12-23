import { memo, useEffect, useMemo, useRef } from 'react'
import { Square } from 'lucide-react'
import { sceneJobTitle } from '../../lib/guidedScene'
import { ownText } from '../../lib/ownText'
import { useGuidedScene } from '../../stores/guidedScene'
import { Button, Spinner } from '../ui'
import { Card, Line, useScene } from './SceneSheet'

/** One line of the draft with its line break: only the last one changes as the text grows, so only that one is laid out again. */
const DraftLine = memo(({ text }: { text: string }) => <div>{text}</div>)

/** The drafting step: the scene streams in, read only, with "Beat 2 of 5" and Stop. */
export function DraftSection() {
  const ctx = useScene()!
  const { job, actions, live: running } = ctx
  const live = useGuidedScene((s) => s.live)
  const stop = useGuidedScene((s) => s.stop)
  const text = live?.text ?? ''
  // (A finished line stays as it was first drawn. Each in memory of its own, or it would keep the whole draft of then.)
  const lines = useMemo(() => text.split(/(?<=\n)/).map(ownText), [text])
  const end = useRef<HTMLDivElement>(null)
  // Follow the text as it grows, unless the author scrolled up to read.
  useEffect(() => {
    const el = end.current
    if (!el) return
    const parent = el.closest('.overflow-y-auto') as HTMLElement | null
    if (!parent) return
    const nearBottom = parent.scrollHeight - parent.scrollTop - parent.clientHeight < 160
    if (nearBottom) el.scrollIntoView({ block: 'end' })
  }, [text.length])

  return (
    <div className="space-y-3">
      <Card>
        <div className="flex items-center gap-2">
          {running && <Spinner className="text-accent" />}
          <p className="min-w-0 flex-1 text-[15px] font-medium">{job && running ? sceneJobTitle(job) : 'Writing the scene'}</p>
          {actions.includes('stop') && (
            <Button size="sm" onClick={() => void stop()}>
              <Square size={13} /> Stop
            </Button>
          )}
        </div>
        {!running && <Line>Nothing is running for this scene. Reloading it…</Line>}
        <Line tone="faint">Stop keeps the text written so far as a version you can review.</Line>
      </Card>
      <article className="space-y-3 rounded-2xl border border-border bg-panel p-3 text-[15.5px] leading-relaxed whitespace-pre-wrap" aria-live="off">
        {text === '' ? (
          <span className="text-faint">The first words arrive soon…</span>
        ) : (
          <div>
            {lines.map((line, i) => (
              <DraftLine key={i} text={line} />
            ))}
          </div>
        )}
      </article>
      <div ref={end} />
    </div>
  )
}
