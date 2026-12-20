// The readouts and shortcuts beside Train settings (parity release 4.105.0, slice K; docs/new-ui-contract.md, "Parity
// release: Train readouts"), what the classic Train tab prints under or beside them: the steps-to-epochs readout, the
// alpha note, the clean-end presets and readout, the sample size, and the photo-training layer shortcuts. The texts and
// numbers come from the server (`GET /api/v1/train/extras`, the classic functions); a shortcut writes through the
// draft's store like a typed value. A server that does not have the route (404, 503) shows nothing.
import { useEffect, useRef, useState, type ReactElement } from 'react'
import './settingExtras.css'
import { ApiError, getJson } from './api'
import { toast } from './toast'
import { useTrain, valueOf } from './trainCtx'
import {
  EXTRAS_URL, EXTRAS_WAIT_MS, cleanIsProblem, extrasAfter, likenessWrites, stillClear, stillFeedForward, writeAll,
  type ExtraKind, type ExtraPart, type Extras
} from './settingExtrasModel'

interface Got {
  data: Extras | null
  gone: boolean
}

/**
 * The server's answer for one readout, kept current: asked at once the first time, and again a moment after the draft
 * changes (`watch`; the shortcuts' presets do not change with it). What is shown stays until the new answer is in.
 */
function useExtras(part: ExtraPart, watch = true): Got {
  const { draft } = useTrain()
  const [got, setGot] = useState<Got>({ data: null, gone: false })
  const have = useRef(false)
  const key = watch ? `${draft.id}:${draft.rev}` : 'once'
  useEffect(() => {
    let live = true
    const ask = () => {
      getJson<Extras>(`${EXTRAS_URL}?parts=${part}`).then(
        (data) => {
          if (!live) return
          have.current = true
          setGot({ data, gone: false })
        },
        (e: unknown) => {
          if (live && e instanceof ApiError && (e.status === 404 || e.status === 503)) setGot({ data: null, gone: true })
        }
      )
    }
    if (!have.current) {
      ask()
      return () => { live = false }
    }
    const t = setTimeout(ask, EXTRAS_WAIT_MS)
    return () => {
      live = false
      clearTimeout(t)
    }
  }, [key, part])
  return got
}

/** A line of text under a setting: a readout of what the settings come to. */
function Note({ kind, text, bad, lead }: { kind: string; text: string; bad?: boolean; lead?: string }) {
  if (!text) return null
  return (
    <p className={`tf__hint tf__hint--open se__note${bad ? ' tf__hint--bad' : ''}`} data-extra={kind} role="status" aria-live="polite">
      {lead && <span className="se__lead">{lead} </span>}
      {text}
    </p>
  )
}

/** "About 6.5 epochs: 124 photos per epoch (repeats counted), 8 per step." under Steps (the summary panel says it too). */
export function StepsReadout() {
  const { data } = useExtras('steps')
  return data?.steps ? <div className="tf tf--wide se"><Note kind="steps" text={data.steps} /></div> : null
}

/** The alpha note: what alpha at this rank does to the learning rate; a warning when it is far from the recommendation. */
export function AlphaNote() {
  const { data } = useExtras('alpha')
  const note = data?.alpha
  return note ? <div className="tf tf--wide se"><Note kind="alpha" text={note.text} bad={note.warn} /></div> : null
}

/** Under the datasets: what a ticked dataset's control folder means for this model (a warning when it cannot train edits). */
export function EditNote() {
  const { data } = useExtras('edit')
  const note = data?.edit
  if (!note) return null
  if ('error' in note) return <div className="tf tf--wide se"><Note kind="edit" text={note.error} bad /></div>
  return <div className="tf tf--wide se"><Note kind="edit" text={note.text} bad={note.warn} /></div>
}

/** Preset buttons for the clean-end schedule, and what the schedule typed means. */
export function CleanEnd() {
  const ctx = useTrain()
  const { data } = useExtras('clean')
  if (!data) return null
  const enabled = ctx.draft.fields.clean_share?.enabled !== false
  const now = String(valueOf(ctx, 'clean_share') ?? '')
  const like = data.presets.h3_likeness
  const family = ctx.draft.guide?.family ?? data.family
  const text = data.clean ?? ''
  return (
    <div className="tf tf--wide se" data-extra="clean">
      {(data.presets.clean.length > 0 || (like && family === like.family)) && (
        <div className="se__bar" role="group" aria-label="Clean-end presets">
          {data.presets.clean.map((p) => (
            <button key={p.id} type="button" className="rz-btn rz-btn--secondary rz-btn--sm" data-preset={p.id} title={p.tip} aria-pressed={now === p.value} disabled={!enabled} onClick={() => writeAll([['clean_share', p.value]])}>
              {p.label}
            </button>
          ))}
          {like && family === like.family && (
            <button
              type="button"
              className="rz-btn rz-btn--secondary rz-btn--sm"
              data-preset="h3_likeness"
              title={like.tip}
              disabled={!enabled}
              onClick={() => {
                writeAll(likenessWrites(like.set))
                toast(like.note, 'info')
              }}
            >
              {like.label}
            </button>
          )}
        </div>
      )}
      <Note kind="clean" text={text} bad={cleanIsProblem(text)} />
    </div>
  )
}

/** "= 1024 x 1024, saved at 512 x 512": the render size the aspect ratio and resolution come to, and the saved one. */
export function SampleSize() {
  const { data } = useExtras('sample')
  return data?.sample ? <div className="tf tf--wide se"><Note kind="sample" text={data.sample} lead="Sample size" /></div> : null
}

/** "Feed-forward only" and "Clear" for the layers and blocks photos train in a video dataset. */
export function StillShortcuts() {
  const ctx = useTrain()
  const { data } = useExtras('sample', false)
  if (!data) return null
  const enabled = ctx.draft.fields.still_lora_targets?.enabled !== false
  const now = valueOf(ctx, 'still_lora_targets')
  const ffn = data.presets.still.targets
  const same = Array.isArray(now) && now.length === ffn.length && ffn.every((t) => now.includes(t))
  return (
    <div className="tf tf--wide se" data-extra="still">
      <div className="se__bar" role="group" aria-label="Layers photos train: shortcuts">
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" data-preset="still_ffn" title={data.presets.still.tip} aria-pressed={same} disabled={!enabled} onClick={() => writeAll(stillFeedForward(data.presets))}>
          Feed-forward only
        </button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" data-preset="still_clear" title="Photos train what clips train: no layer or block of their own." disabled={!enabled} onClick={() => writeAll(stillClear())}>
          Clear
        </button>
      </div>
    </div>
  )
}

const VIEWS: Record<ExtraKind, () => ReactElement | null> = {
  steps: StepsReadout, alpha: AlphaNote, clean: CleanEnd, sample: SampleSize, still: StillShortcuts, edit: EditNote
}

/** Drawn after a setting in a card (HelpersAfter calls it): the extras whose anchor the setting is. */
export function SettingExtras({ itemId, shown }: { itemId: string; shown: string[] }) {
  const kinds = extrasAfter(itemId, shown)
  if (!kinds.length) return null
  return (
    <>
      {kinds.map((k) => {
        const View = VIEWS[k]
        return <View key={k} />
      })}
    </>
  )
}
