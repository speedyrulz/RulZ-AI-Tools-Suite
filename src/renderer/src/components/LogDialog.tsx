import { Copy } from 'lucide-react'
import { memo, useEffect, useLayoutEffect, useRef } from 'react'
import { toast } from 'sonner'
import { invoke } from '../lib/api'
import { logBlocks } from '../lib/logBlocks'
import { useApps } from '../stores/apps'
import { Button, Dialog } from './ui'

/** One block of the log: drawn again only when its own text changes. */
const LogBlock = memo(function LogBlock({ text }: { text: string }) {
  return <div>{text}</div>
})

/** Pixels from the end that still count as the end: about two lines and the padding. */
const NEAR_END = 60

/**
 * The text of the log. It opens at the end and follows new lines while the end is on the screen; a user who scrolled up
 * stays there. A part of its own, because the dialog puts its content in the page one render after itself: an effect of
 * the dialog's owner would find nothing to scroll.
 */
function LogText({ lines }: { lines: string[] | undefined }) {
  const text = useRef<HTMLPreElement>(null)
  /** How high the text was when it was last scrolled: whoever was at that height has seen its end. */
  const height = useRef(0)

  // Before the new lines are drawn, so nothing jumps. (A new job empties the log: then the end is where the text ends now.)
  useLayoutEffect(() => {
    // The dialog's body, right around the text, is what scrolls.
    const box = text.current?.parentElement
    if (!box) return
    const end = Math.min(height.current, box.scrollHeight)
    if (box.scrollTop + box.clientHeight >= end - NEAR_END) box.scrollTop = box.scrollHeight
    height.current = box.scrollHeight
  }, [lines])

  return (
    <pre
      ref={text}
      className="min-h-[200px] rounded-lg border border-border bg-code p-3 font-mono text-[12px] leading-relaxed whitespace-pre-wrap text-body"
    >
      {lines?.length ? logBlocks(lines).map((block, i) => <LogBlock key={i} text={block} />) : 'Nothing logged yet.'}
    </pre>
  )
}

export function LogDialog({ appId, title, onClose }: { appId: string; title: string; onClose: () => void }) {
  const lines = useApps((s) => s.logs[appId])

  // After a restart the renderer has no log; the main process keeps the last one.
  useEffect(() => {
    if (useApps.getState().logs[appId]?.length) return
    void invoke('apps:log', appId).then((log) => {
      if (!useApps.getState().logs[appId]?.length) {
        useApps.setState((s) => ({ logs: { ...s.logs, [appId]: log } }))
      }
    }).catch(() => {})
  }, [appId])

  return (
    <Dialog
      open
      onOpenChange={(o) => !o && onClose()}
      title={title}
      className="w-[860px]"
      footer={
        <>
          <Button
            variant="ghost"
            onClick={() => {
              navigator.clipboard.writeText((lines ?? []).join('\n')).then(
                () => toast.success('Log copied'),
                () => toast.error("The log couldn't be copied. Try again.")
              )
            }}
          >
            <Copy className="size-4" /> Copy
          </Button>
          <Button onClick={onClose}>Close</Button>
        </>
      }
    >
      <LogText lines={lines} />
    </Dialog>
  )
}
