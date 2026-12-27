import { AlertTriangle, CheckCircle2, CircleDashed, ExternalLink, Loader2, Trash2, XCircle } from 'lucide-react'
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { VAST_INSTANCES_URL, type DestroyAsk } from '@shared/rentals'
import { errorMessage, invoke } from '../lib/api'
import { openLink } from '../stores/apps'
import { cn } from '../lib/format'
import {
  askExpired,
  canDestroy,
  costText,
  DESTROY_LOST,
  destroyTexts,
  gpuLabel,
  labelText,
  outcomeInfo,
  priceText,
  statusInfo,
  stoppedText,
  TICK_LABEL,
  type DestroyShown,
  type Tone
} from '../lib/rentals'
import { Button, Checkbox, Dialog } from './ui'

const TONE_ICON = { ok: CheckCircle2, warn: AlertTriangle, danger: XCircle, neutral: CircleDashed } as const
const TONE_COLOR: Record<Tone | 'danger', string> = {
  ok: 'text-ok-text',
  warn: 'text-warn-text',
  danger: 'text-danger-text',
  neutral: 'text-muted'
}

/** A status as an icon and a word: colour alone never says it. */
export function ToneStatus({ tone, word, className }: { tone: Tone | 'danger'; word: string; className?: string }) {
  const Icon = TONE_ICON[tone]
  return (
    <span className={cn('inline-flex shrink-0 items-center gap-1.5 text-[12.5px] font-medium whitespace-nowrap', TONE_COLOR[tone], className)}>
      <Icon className="size-4" aria-hidden /> {word}
    </span>
  )
}

type Phase = 'preparing' | 'ready' | 'failed' | 'destroying' | 'done'

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline gap-3 py-1">
      <dt className="w-[92px] shrink-0 text-[12px] text-faint">{label}</dt>
      <dd className="min-w-0 flex-1 break-words text-[13px] text-text">{children}</dd>
    </div>
  )
}

/**
 * The question before a Destroy. It reads the instance again from the main process (what it shows is what came back,
 * not the row the click came from) and asks for one confirm that works once. A Destroy is sent once: after any answer
 * the dialog only closes, and another try needs the dialog opened again. Enter never destroys: Cancel has the focus
 * and Destroy is never the default button.
 */
export function DestroyRentalDialog({
  id,
  onSend,
  onClose
}: {
  id: number
  /** The Destroy is sent: from now on this dialog shows how it goes and ends. */
  onSend: () => void
  onClose: (shown: DestroyShown | null) => void
}) {
  const [phase, setPhase] = useState<Phase>('preparing')
  const [ask, setAsk] = useState<DestroyAsk | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const [ticked, setTicked] = useState(false)
  const [now, setNow] = useState(() => Date.now())
  const [shown, setShown] = useState<DestroyShown | null>(null)
  /** Counts the questions asked: only the answer of the latest one counts. */
  const request = useRef(0)
  /** Set at once (the phase only shows after a render): a double click sends one Destroy. */
  const sent = useRef(false)
  const cancel = useRef<HTMLButtonElement>(null)

  const prepare = useCallback((): void => {
    const mine = ++request.current
    setPhase('preparing')
    setAsk(null)
    setMessage(null)
    setTicked(false)
    invoke('rentals:prepareDestroy', id).then(
      (a) => {
        if (request.current !== mine) return
        if (a.ok) {
          setAsk(a.value)
          setNow(Date.now())
          setPhase('ready')
        } else {
          setMessage(a.message)
          setPhase('failed')
        }
      },
      (e: unknown) => {
        if (request.current !== mine) return
        setMessage(errorMessage(e))
        setPhase('failed')
      }
    )
  }, [id])

  useEffect(() => {
    prepare()
    return () => {
      request.current++
    }
  }, [prepare])

  // The confirm runs out: at that moment Destroy goes off and "Check again" appears.
  useEffect(() => {
    if (!ask || phase !== 'ready') return
    const wait = ask.expiresAt - Date.now()
    if (wait <= 0) {
      setNow(Date.now())
      return
    }
    const t = window.setTimeout(() => setNow(Date.now()), wait + 50)
    return () => window.clearTimeout(t)
  }, [ask, phase])

  const expired = !!ask && phase === 'ready' && askExpired(ask, now)
  const texts = ask ? destroyTexts(ask.rental) : null

  const go = (): void => {
    if (sent.current || !ask || !canDestroy({ ask, now: Date.now(), ticked, busy: phase === 'destroying' })) return
    sent.current = true
    setPhase('destroying')
    onSend()
    invoke('rentals:destroy', ask.confirmId)
      .then(
        (r) => (r && typeof r.message === 'string' && ['destroyed', 'refused', 'unclear'].includes(r.outcome) ? r : DESTROY_LOST),
        () => DESTROY_LOST
      )
      .then((r) => {
        setShown(r)
        setPhase('done')
      })
  }

  const locked = phase === 'destroying'
  let footer
  if (phase === 'done') {
    footer = (
      <>
        {shown?.outcome === 'unclear' && (
          <Button onClick={() => openLink(VAST_INSTANCES_URL)}>
            <ExternalLink className="size-4" /> Open vast.ai
          </Button>
        )}
        <Button ref={cancel} onClick={() => onClose(shown)}>
          Close
        </Button>
      </>
    )
  } else {
    footer = (
      <>
        <Button ref={cancel} variant="secondary" disabled={locked} onClick={() => onClose(null)}>
          Cancel
        </Button>
        {(expired || phase === 'failed') && (
          <Button variant="secondary" onClick={prepare}>
            Check again
          </Button>
        )}
        <Button
          variant="danger"
          disabled={!ask || !canDestroy({ ask, now, ticked, busy: locked }) || expired}
          onClick={go}
        >
          {locked ? <Loader2 className="size-4 animate-spin" /> : <Trash2 className="size-4" />}
          Destroy
        </Button>
      </>
    )
  }

  const r = ask?.rental
  const st = r ? statusInfo(r.status) : null
  const outcome = shown ? outcomeInfo(shown.outcome) : null

  return (
    <Dialog
      open
      // Once the request is sent the dialog stays until the answer is in: closing it would hide the outcome.
      onOpenChange={(o) => !o && !locked && onClose(phase === 'done' ? shown : null)}
      title={`Destroy instance ${id}?`}
      footer={footer}
      onOpenAutoFocus={(e) => {
        e.preventDefault()
        cancel.current?.focus()
      }}
    >
      <div className="space-y-3 text-[13px] text-muted">
        {phase === 'preparing' && (
          <p className="flex items-center gap-2">
            <Loader2 className="size-4 animate-spin text-accent" /> Reading the instance from vast.ai…
          </p>
        )}
        {phase === 'failed' && <p className="text-danger-text">{message ?? 'The instance could not be read.'}</p>}

        {r && st && texts && phase !== 'done' && (
          <>
            <dl className="rounded-lg border border-border bg-panel-2 px-3 py-2">
              <Row label="Instance">{r.id}</Row>
              <Row label="Label">{r.label ? <span className="font-mono text-[12px]">{r.label}</span> : 'none'}</Row>
              <Row label="App">{labelText(r)}</Row>
              <Row label="GPU">{gpuLabel(r)}</Row>
              <Row label="Status">
                <ToneStatus tone={st.tone} word={st.word} />
              </Row>
              <Row label="Price">{r.billing ? priceText(r) : stoppedText(r)}</Row>
              <Row label="Cost so far">{costText(r) ?? 'not reported'}</Row>
            </dl>

            {texts.strong && (
              <p className="flex items-start gap-2 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-danger-text">
                <AlertTriangle className="mt-px size-4 shrink-0" aria-hidden />
                <span>{texts.strong}</span>
              </p>
            )}
            {texts.lead.map((t) => (
              <p key={t}>{t}</p>
            ))}
            {texts.needsTick && <Checkbox checked={ticked} onChange={setTicked} label={TICK_LABEL} disabled={locked || expired} />}
            {expired && (
              <p className="flex items-start gap-2 text-warn-text" aria-live="polite">
                <AlertTriangle className="mt-px size-4 shrink-0" aria-hidden />
                <span>This question has run out. Check again to read the instance once more.</span>
              </p>
            )}
          </>
        )}

        {phase === 'destroying' && (
          <p className="flex items-center gap-2" aria-live="polite">
            <Loader2 className="size-4 animate-spin text-accent" /> Destroying… this can take a minute
          </p>
        )}

        {phase === 'done' && shown && outcome && (
          <div className="space-y-2" aria-live="polite">
            <ToneStatus tone={outcome.tone} word={outcome.word} className="text-[14px]" />
            <p>{shown.message}</p>
          </div>
        )}
      </div>
    </Dialog>
  )
}
