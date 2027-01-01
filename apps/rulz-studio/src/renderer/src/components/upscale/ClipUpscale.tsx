import { ALREADY_UPSCALED, DEFAULT_HOW, type ClipUpscale } from '@shared/clipUpscale'
import type { WindowItem } from '@shared/ipc'
import type { ClipUpscaleHow } from '@shared/types'
import { AlertTriangle, Film, Maximize2, X } from 'lucide-react'
import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { api } from '../../lib/api'
import {
  SIZE_LABELS,
  SPEED_LABELS,
  UPSCALE_STATE_LABELS,
  UPSCALE_STATE_TONES,
  clipCount,
  clipsToUpscale,
  entryOf,
  howText,
  madeSize,
  upscaleActive,
  upscaleLeft
} from '../../lib/clipUpscale'
import { useHadFocus } from '../../lib/hadFocus'
import { errorMessage, notifyInfo } from '../../lib/notify'
import { focusLost } from '../../lib/pageKeys'
import { useClipUpscale } from '../../stores/clipUpscale'
import { Badge, Button, Dialog, Field, ProgressBar, Segmented, Spinner } from '../ui'

const SIZES = ['fullhd', '2k'] as const
const SPEEDS = ['fast', 'full'] as const

/** Size and Speed. `sizeHint` says what the chosen size means for the clip or clips. */
export function HowFields({ how, onChange, sizeHint }: { how: ClipUpscaleHow; onChange: (how: ClipUpscaleHow) => void; sizeHint: string }) {
  return (
    <>
      <Field label="Size" hint={<span className="tabular-nums">{sizeHint}</span>}>
        <Segmented label="Size" value={how.size} options={SIZES.map((v) => ({ value: v, label: SIZE_LABELS[v] }))} onChange={(size) => onChange({ ...how, size })} />
      </Field>
      <Field label="Speed" hint={how.speed === 'fast' ? 'Starts from your clip and stays closest to it.' : 'Redraws more, 2 to 3 times slower.'}>
        <Segmented label="Speed" value={how.speed} options={SPEEDS.map((v) => ({ value: v, label: SPEED_LABELS[v] }))} onChange={(speed) => onChange({ ...how, speed })} />
      </Field>
    </>
  )
}

export function sizeHintFor(size: ClipUpscaleHow['size']): string {
  return `As many pixels as ${size === 'fullhd' ? '1920 x 1080' : '2048 x 1152'}, in the shape of each clip.`
}

function oneSizeHint(item: WindowItem, size: ClipUpscaleHow['size']): string {
  if (!(item.width > 0 && item.height > 0)) return sizeHintFor(size)
  const made = madeSize(item, size)
  const grows = made.width * made.height > item.width * item.height
  return `This clip is ${item.width} x ${item.height} and becomes ${made.width} x ${made.height}.${grows ? '' : ' That is not larger than it is now.'}`
}

/** Looks whether the upscaler can be used: now, and when the window comes back (it may have been installed meanwhile). */
export function useUpscalerCheck(): void {
  const refresh = useClipUpscale((s) => s.refreshUpscaler)
  useEffect(() => {
    void refresh()
    const again = (): void => void refresh()
    window.addEventListener('focus', again)
    return () => window.removeEventListener('focus', again)
  }, [refresh])
}

/** Why the upscaler cannot be used; nothing when it can. */
export function UpscalerReason() {
  const upscaler = useClipUpscale((s) => s.upscaler)
  return (
    <div role="status">
      {upscaler && !upscaler.ok && (
        <p className="flex items-start gap-1.5 text-xs text-warn-text">
          <AlertTriangle size={14} className="mt-px shrink-0" />
          {upscaler.reason}
        </p>
      )}
    </div>
  )
}

/** Asks for size and speed, then adds the clips. Mounted only while open, so every opening starts fresh. */
export function ClipUpscaleDialog({ items, onClose }: { items: WindowItem[]; onClose: (added: boolean) => void }) {
  const list = useClipUpscale((s) => s.list)
  const upscaler = useClipUpscale((s) => s.upscaler)
  const settings = useClipUpscale((s) => s.settings)
  const add = useClipUpscale((s) => s.add)
  // The selection is taken when the window opens.
  const [wanted] = useState(items)
  const [how, setHow] = useState<ClipUpscaleHow>(() => (settings ? { size: settings.size, speed: settings.speed } : DEFAULT_HOW))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const sending = useRef(false)
  useUpscalerCheck()
  const { ready, leftOut } = clipsToUpscale(wanted, list)
  const one = wanted.length === 1

  const send = async (): Promise<void> => {
    if (sending.current || ready.length === 0) return
    sending.current = true
    setBusy(true)
    setError(null)
    try {
      const added = await add(ready.map((i) => i.id), how)
      notifyInfo(added === 0 ? 'Nothing was added: waiting or running already.' : `${clipCount(added)} added. The Queue page shows the progress.`)
      onClose(true)
    } catch (e) {
      setError(errorMessage(e))
      setBusy(false)
    } finally {
      sending.current = false
    }
  }

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open && !sending.current) onClose(false)
      }}
      title={one ? 'Upscale clip' : 'Upscale clips'}
      footer={
        <>
          <Button disabled={busy} onClick={() => onClose(false)}>
            Cancel
          </Button>
          <Button variant="primary" disabled={busy || ready.length === 0 || !upscaler?.ok} onClick={() => void send()}>
            {busy ? <Spinner /> : <Maximize2 size={16} />}
            {one ? 'Upscale' : `Upscale ${clipCount(ready.length)}`}
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <fieldset disabled={busy} className="min-w-0 space-y-4 border-0 p-0">
          <HowFields how={how} onChange={setHow} sizeHint={one ? oneSizeHint(wanted[0], how.size) : sizeHintFor(how.size)} />
        </fieldset>
        <div className="space-y-2 text-[13px] text-muted">
          <p>RulZ Video Upscaler does this on this PC&apos;s graphics card. {one ? 'It' : 'Each clip'} can take minutes to hours.</p>
          <p>
            {one ? 'It starts' : 'They go one at a time, and start'} when ComfyUI on this PC has nothing to do. ComfyUI is then asked to unload its models, and jobs for this PC wait until the clip is done.
          </p>
        </div>
        {leftOut.length > 0 && (
          <ul className="space-y-1 text-xs text-warn-text">
            {leftOut.map((line) => (
              <li key={line} className="flex items-start gap-1.5">
                <AlertTriangle size={14} className="mt-px shrink-0" />
                {one && wanted[0].upscaled ? ALREADY_UPSCALED : line}
              </li>
            ))}
          </ul>
        )}
        <UpscalerReason />
        {error && (
          <p role="alert" className="text-[13px] text-danger-text">
            {error}
          </p>
        )}
      </div>
    </Dialog>
  )
}

/** The state of an upscale: a word, what it is doing, and its progress. */
export function UpscaleProgress({ entry }: { entry: ClipUpscale }) {
  const running = entry.state === 'running'
  return (
    <div className="min-w-0 space-y-1.5">
      <div className="flex flex-wrap items-center gap-2">
        <span role="status" className="flex min-w-0 flex-wrap items-center gap-2">
          <Badge tone={UPSCALE_STATE_TONES[entry.state]}>{UPSCALE_STATE_LABELS[entry.state]}</Badge>
          {upscaleActive(entry) && entry.doing && <span className="min-w-0 text-xs break-words text-muted">{entry.doing}</span>}
        </span>
        {running && entry.left !== undefined && <span className="text-xs text-muted tabular-nums">{upscaleLeft(entry.left)}</span>}
      </div>
      {running && <ProgressBar value={entry.progress ?? 0} label="Upscale progress" />}
    </div>
  )
}

/** The upscaled clip made from this one, while it is still in the library. */
function useUpscaledClip(item: WindowItem): string | null {
  const results = useClipUpscale((s) => s.list.flatMap((u) => (u.itemId === item.id && u.resultId ? [u.resultId] : [])).join('\n'))
  const [found, setFound] = useState<{ of: string; id: string | null } | null>(null)
  useEffect(() => {
    let current = true
    const look = async (): Promise<string | null> => {
      for (const id of results ? results.split('\n') : []) if (await api().library.get(id)) return id
      // The list may have been cleared: an upscaled clip keeps the batch of its original.
      const batch = await api().library.query({ batchId: item.batchId, kind: 'video', sort: 'newest' })
      return batch.items.find((i) => i.upscaled && i.sourceItemId === item.id)?.id ?? null
    }
    // A lookup that fails counts as gone: there is then no button.
    void look()
      .catch(() => null)
      .then((id) => {
        if (current) setFound({ of: item.id, id })
      })
    return () => {
      current = false
    }
  }, [item.id, item.batchId, results])
  return found?.of === item.id ? found.id : null
}

/** What a finished clip offers: Upscale, its state instead while it waits or runs, and the way to the upscaled clip. Goes
 *  into a wrapping row of buttons. An upscaled clip gets nothing. */
export function ClipUpscaleControl({ item, size = 'md', onShow }: { item: WindowItem; size?: 'sm' | 'md'; onShow: (id: string) => void }) {
  if (item.kind !== 'video' || item.upscaled) return null
  return <Control key={item.id} item={item} size={size} onShow={onShow} />
}

function Control({ item, size, onShow }: { item: WindowItem; size: 'sm' | 'md'; onShow: (id: string) => void }) {
  const entry = useClipUpscale((s) => entryOf(s.list, item.id))
  const cancel = useClipUpscale((s) => s.cancel)
  const [open, setOpen] = useState(false)
  const upscaled = useUpscaledClip(item)
  const active = entry !== undefined && upscaleActive(entry)
  const box = useRef<HTMLDivElement>(null)
  // Upscale and Cancel take each other's place: the focus goes on to the one that is there. Before paint, because the
  // window around it would take the focus itself.
  const pressed = useRef<'upscale' | 'cancel' | null>(null)
  // An upscale also ends by itself.
  const { ref: cancelRef, had } = useHadFocus()
  useLayoutEffect(() => {
    if (!(pressed.current || had.current) || open) return
    had.current = false
    if (focusLost()) box.current?.querySelectorAll('button')[0]?.focus()
    if (active === (pressed.current === 'upscale')) pressed.current = null
  }, [active, open, had])
  const icon = size === 'sm' ? 14 : 16
  return (
    <div ref={box} className="contents">
      {active ? (
        <div className="flex basis-full items-center gap-3 rounded-lg border border-border bg-panel-2 p-2.5">
          <div className="min-w-0 flex-1 space-y-1.5">
            <div className="text-xs text-faint">Upscale to {howText(entry.how)}</div>
            <UpscaleProgress entry={entry} />
          </div>
          <Button
            ref={cancelRef}
            size="sm"
            variant="ghost"
            aria-label="Cancel the upscale"
            onClick={() => {
              pressed.current = 'cancel'
              void cancel(entry.id)
            }}
          >
            <X size={14} />
            Cancel
          </Button>
        </div>
      ) : (
        <Button size={size} onClick={() => setOpen(true)}>
          <Maximize2 size={icon} />
          Upscale
        </Button>
      )}
      {upscaled && (
        <Button size={size} onClick={() => onShow(upscaled)}>
          <Film size={icon} />
          Show upscaled clip
        </Button>
      )}
      {entry?.state === 'failed' && (
        <p className="flex basis-full items-start gap-1.5 text-xs text-danger-text">
          <AlertTriangle size={14} className="mt-px shrink-0" />
          <span className="min-w-0 break-words">The upscale failed: {entry.error ?? 'No reason was given.'}</span>
        </p>
      )}
      {open && (
        <ClipUpscaleDialog
          items={[item]}
          onClose={(added) => {
            if (added) pressed.current = 'upscale'
            setOpen(false)
          }}
        />
      )}
    </div>
  )
}
