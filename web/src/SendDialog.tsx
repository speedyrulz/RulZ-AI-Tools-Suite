// Send to vast.ai from the Train page: pick a target (an instance you have, or rent one that fits), read the preview
// (uploads, model sources, datasets, notes, blockers, cost, after-run), confirm, send, watch the steps.
// A dialog on a desktop, a full-width sheet on a phone. docs/new-ui-contract-p6-send.md.
import { useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { ApiError } from './api'
import { draftStore } from './trainData'
import { holdText } from './trainModel'
import { Dialog } from './ui'
import { fitBadge, orderOffers, offerFacts, offerTitle, perHour, usd, rentLockAfter, RENT_SENDING, type Offer } from './gpusModel'
import { getRentLock, searchOffers, setRentLock, useRentLock } from './useGpus'
import {
  chooseOfferGate, clampIdle, isRentTarget, timerLine, initialChoice, instanceGate, instanceNote, instanceTitle, isFinalResult, postSend, rentGateForSend, sendBlocked, sendLabel,
  sendCalls, sendResult, sendRoute, type InstancePreviewTarget, type SendChoice, type SendPreview, type SendResult, type SendTarget, type SendTargets
} from './sendModel'
import { PlanHead, PlanParts } from './SendPlan'
import { SendCard } from './SendProgress'
import { useSends } from './useSends'

const errText = (e: unknown): string => (e instanceof Error && e.message ? e.message : 'The request failed')

type Stage = 'target' | 'preview' | 'sent'

/** The draft the server holds, once every edit of the page is in it. Throws the words to show when one is not. */
export async function draftRef(): Promise<{ id: string; rev: number } | null> {
  const hold = holdText(draftStore.getSnapshot().unsent)
  if (hold) throw new Error(`${hold}: an edit on the Train page is not saved yet.`)
  // what was typed on the page goes first; when a change could not be sent the saved rows are older than the page
  if (!(await draftStore.settle())) throw new Error('A change of yours could not be sent, so nothing was previewed. Look at the setting on the Train page, then try again.')
  const hold2 = holdText(draftStore.getSnapshot().unsent)
  if (hold2) throw new Error(`${hold2}: an edit on the Train page is not saved yet.`)
  if (!draftStore.current()) await draftStore.load()
  const d = draftStore.current()
  return d ? { id: d.id, rev: d.rev } : null
}

export function SendDialog({ onClose }: { onClose: () => void }) {
  const [stage, setStage] = useState<Stage>('target')
  const [targets, setTargets] = useState<SendTargets | null>(null)
  const [error, setError] = useState('')
  const [offers, setOffers] = useState<{ list: Offer[]; loading: boolean; error: string; shown: boolean }>({ list: [], loading: false, error: '', shown: false })
  const [pick, setPick] = useState<SendTarget | null>(null)
  const [preview, setPreview] = useState<SendPreview | null>(null)
  const [choice, setChoice] = useState<SendChoice | null>(null)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<SendResult | null>(null)
  /** A call is out: its button stays where the focus is, so this is what stops a second press. */
  const going = useRef(false)
  const lock = useRentLock()
  const local = targets?.local ?? false

  useEffect(() => {
    let dead = false
    sendCalls.targets().then((t) => { if (!dead) setTargets(t) }, (e: unknown) => { if (!dead) setError(errText(e)) })
    return () => { dead = true }
  }, [])


  /** `told`: why the plan is read again (the send was refused because it changed): it stays shown over the new plan. */
  const loadPreview = async (t: SendTarget, told = '') => {
    if (going.current) return
    going.current = true
    setBusy(true)
    setError(told)
    setResult(null)
    try {
      const d = await draftRef()
      if (!d) throw new Error('The settings are not loaded yet. Open the Train page once, then try again.')
      const p = await sendCalls.preview(d.id, d.rev, t)
      setPick(t)
      setPreview(p)
      setChoice(initialChoice(p))
      setStage('preview')
    } catch (e) {
      // 409 seeds / changed / search_again, 400 invalid, 404 instance: the server's text says what to fix
      setError(errText(e))
    } finally {
      going.current = false
      setBusy(false)
    }
  }

  const findOffers = async () => {
    if (offers.loading) return
    setOffers((o) => ({ ...o, loading: true, error: '', shown: true }))
    try {
      const a = await searchOffers({ mode: 'fit', limit: 20 })
      setOffers({ list: orderOffers(a.offers), loading: false, error: '', shown: true })
    } catch (e) {
      setOffers({ list: [], loading: false, error: errText(e), shown: true })
    }
  }

  const send = async () => {
    if (!preview || !choice || going.current) return
    going.current = true
    const kind = sendRoute(preview).kind
    setBusy(true)
    setError('')
    if (kind === 'rent') setRentLock(RENT_SENDING)
    const r = await postSend(preview, choice)
    const res = sendResult(r)
    if (kind === 'rent') setRentLock(res.kind === 'sent' ? null : rentLockAfter(r.outcome, (r.error as ApiError | null)?.code ?? ''))
    going.current = false
    setBusy(false)
    setResult(res)
    if (isFinalResult(res)) setStage('sent')
    else if (res.kind === 'changed' && pick) void loadPreview(pick, res.text)
  }

  const blocked = preview && choice ? sendBlocked(preview, choice, local, getRentLock()) : ''
  const title = stage === 'target' ? 'Send to vast.ai' : stage === 'preview' ? `Send ${preview?.job ?? ''} to vast.ai` : 'Send started'
  const say = preview ? sendLabel(preview) : 'Send'
  return (
    <Dialog
      title={title}
      step={`${stage} ${preview?.preview ?? ''}`}
      desc={stage === 'target' ? 'Run the settings on this Train page on a vast.ai instance.' : stage === 'preview' ? `Nothing is sent, rented or started until you press "${say}".` : undefined}
      onClose={onClose}
      foot={stage === 'preview' ? (
        <>
          {blocked && <p className="sd-why sd-foot__why" role="status">{blocked}</p>}
          <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => { setStage('target'); setResult(null); setError('') }}>Back</button>
          <button type="button" className="rz-btn rz-btn--primary" data-autofocus disabled={!!blocked} aria-disabled={busy || undefined} title={blocked || undefined} onClick={send}><I.Send className="rz-icon" aria-hidden />{say}</button>
        </>
      ) : (
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={onClose}>{stage === 'sent' ? 'Close' : 'Cancel'}</button>
      )}
    >
      <div className="sd sd-dlg">
        {error && <p className="sd-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        {stage === 'target' && (
          <TargetStage targets={targets} offers={offers} lock={lock} busy={busy} onInstance={(id) => loadPreview({ kind: 'instance', id })} onFind={findOffers} onOffer={(o) => loadPreview({ kind: 'rent', offer_id: o.id, ...(o.type === 'bid' && o.min_bid != null ? { bid: o.min_bid } : {}) })} />
        )}
        {stage === 'preview' && preview && choice && (
          <PreviewStage p={preview} c={choice} onChange={setChoice} result={result} local={local} />
        )}
        {stage === 'sent' && result && <SentStage result={result} local={local} />}
      </div>
    </Dialog>
  )
}

function TargetStage(props: {
  targets: SendTargets | null; offers: { list: Offer[]; loading: boolean; error: string; shown: boolean }; lock: string | null; busy: boolean
  onInstance: (id: number) => void; onFind: () => void; onOffer: (o: Offer) => void
}) {
  const t = props.targets
  if (!t) return <p className="rz-faint" role="status">Looking at your instances.</p>
  const rg = rentGateForSend(t, t.local, props.lock)
  return (
    <div className="sd-targets">
      <h3 className="sd-h">Your instances</h3>
      {t.instances.length === 0 && <p className="rz-faint">You have no instance right now.</p>}
      <ul className="sd-list">
        {t.instances.map((i) => {
          const g = instanceGate(i, t.local)
          return (
            <li key={i.id} className="sd-inst" data-instance={i.id}>
              <span className="sd-inst__main">
                <b>{instanceTitle(i)}</b>
                <span className="rz-faint sd-small">{instanceNote(i)}{i.dph_total != null ? ` · ${perHour(i.dph_total)}` : ''}</span>
                {g.disabled && <span className="sd-why">{g.reason}</span>}
              </span>
              <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={g.disabled} aria-disabled={props.busy || undefined} aria-label={`${i.needs_start ? 'Start and send' : 'Send here'}: ${instanceTitle(i)}, instance ${i.id}${i.dph_total != null ? `, ${perHour(i.dph_total)}` : ''}`} title={g.reason || undefined} onClick={() => props.onInstance(i.id)}>{i.needs_start ? 'Start and send' : 'Send here'}</button>
            </li>
          )
        })}
      </ul>
      <h3 className="sd-h">Rent one that fits</h3>
      <div className="sd-rent">
        <button type="button" className="rz-btn rz-btn--secondary" disabled={rg.disabled} aria-disabled={props.offers.loading || undefined} title={rg.reason || undefined} onClick={props.onFind}>
          <I.Search className="rz-icon" aria-hidden />{props.offers.shown ? 'Search again' : 'Find offers that fit this run'}
        </button>
        {rg.disabled && <span className="sd-why">{rg.reason}</span>}
      </div>
      {props.offers.loading && <p className="rz-faint" role="status">Searching vast.ai ...</p>}
      {props.offers.error && <p className="sd-err" role="alert"><I.Error className="rz-icon" aria-hidden />{props.offers.error}</p>}
      {props.offers.shown && !props.offers.loading && !props.offers.error && props.offers.list.length === 0 && <p className="rz-faint">No offer fits this run with your saved search.</p>}
      <ul className="sd-list">
        {props.offers.list.map((o) => {
          const g = chooseOfferGate(o, t.local, props.lock)
          const fit = fitBadge(o)
          return (
            <li key={o.id} className="sd-inst" data-offer={o.id}>
              <span className="sd-inst__main">
                <span className="sd-inst__name">
                  <b>{offerTitle(o)}</b>
                  {fit && <span className={`rz-badge rz-badge--sm${fit.tone === 'ok' ? ' rz-badge--ok' : fit.tone === 'warn' ? ' rz-badge--warn' : ''}`}>{fit.label}</span>}
                  {o.recommended && <span className="rz-badge rz-badge--sm rz-badge--accent">Recommended</span>}
                  {o.favorite && <span className="rz-badge rz-badge--sm">Favorite</span>}
                </span>
                <span className="rz-faint sd-small">{offerFacts(o).join(' · ')}</span>
                {g.disabled && <span className="sd-why">{g.reason}</span>}
              </span>
              <span className="sd-inst__side"><b>{perHour(o.dph_total)}</b>
                <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={g.disabled} aria-disabled={props.busy || undefined} aria-label={`Choose: ${offerTitle(o)}, ${perHour(o.dph_total)}`} title={g.reason || undefined} onClick={() => props.onOffer(o)}>Choose</button>
              </span>
            </li>
          )
        })}
      </ul>
    </div>
  )
}

function PreviewStage({ p, c, onChange, result, local }: { p: SendPreview; c: SendChoice; onChange: (c: SendChoice) => void; result: SendResult | null; local: boolean }) {
  const set = (patch: Partial<SendChoice>) => onChange({ ...c, ...patch })
  const t = p.target
  const rentTarget = isRentTarget(t) ? t : null
  const timer = timerLine(p, c)
  return (
    <div className="sd-prev">
      {result && result.kind !== 'changed' && <p className={`sd-note${result.kind === 'refused' || result.kind === 'local_only' ? ' sd-note--err' : ''}`} role="alert">{result.text}</p>}
      <PlanHead p={p} more={rentTarget?.warnings} />
      <p className="sd-line"><b>Target</b> {rentTarget ? `Rent a new instance${rentTarget.price_per_hour != null ? ` at ${perHour(rentTarget.price_per_hour)}` : ''}${rentTarget.disk_gb ? `, ${rentTarget.disk_gb} GB disk` : ''}` : instanceTitle(t as InstancePreviewTarget)}</p>

      <PlanParts p={p} c={c} set={set} local={local} place="the instance" assumed={p.assumed_mbps} />

      <section aria-label="After the run">
        <h3 className="sd-h">After the run</h3>
        <div className="sd-after">
          <select className="rz-select" aria-label="After the run" value={c.after} onChange={(e) => set({ after: e.target.value })}>
            {p.after.options.map((o) => <option key={o.key} value={o.key} disabled={!o.available}>{o.label}{o.available ? '' : ` (${o.why || 'not available'})`}</option>)}
          </select>
          {c.after !== 'leave' && (
            <label className="tc-dlg__f"><span>After this many idle minutes</span>
              <input className="rz-input" inputMode="numeric" value={String(c.idleMinutes)} onChange={(e) => set({ idleMinutes: Number(e.target.value.replace(/[^0-9]/g, '')) || 0 })} onBlur={() => set({ idleMinutes: clampIdle(c.idleMinutes) })} />
            </label>
          )}
        </div>
        {p.after.note && <p className="rz-faint sd-small">{p.after.note}</p>}
        {timer && (timer.warn
          ? <ul className="sd-warn" role="status" data-timer="warn"><li><I.Warn className="rz-icon" aria-hidden /><span><b>No start-up timer.</b> {timer.text}</span></li></ul>
          : <p className="rz-faint sd-small" data-timer="info">{timer.text}</p>)}
        {p.after.options.filter((o) => !o.available && o.why).map((o) => <p key={o.key} className="rz-faint sd-small">{o.label}: {o.why}</p>)}
      </section>

      <section aria-label="Cost">
        <h3 className="sd-h">Cost</h3>
        <p className="sd-small">
          {p.cost.per_hour != null ? `${perHour(p.cost.per_hour)}` : ''}{p.cost.adds_per_hour != null ? ` (adds ${perHour(p.cost.adds_per_hour)} to what you spend now)` : ''}
          {p.cost.credit != null ? ` · credit ${usd(p.cost.credit)}` : ''}{p.cost.hours_after != null ? ` · about ${p.cost.hours_after.toFixed(1)} h of credit left after` : ''}
        </p>
        {p.cost.note && <p className="rz-faint sd-small">{p.cost.note}</p>}
      </section>
    </div>
  )
}

function SentStage({ result, local }: { result: SendResult; local: boolean }) {
  const sent = 'send' in result ? result.send : null
  const list = useSends(true, true)
  const live = list.data?.sends.find((x) => x.id === sent?.id) ?? sent
  return (
    <div className="sd-sent" role="status">
      <p className={`sd-note${result.kind === 'unknown' || result.kind === 'uncertain' ? ' sd-note--err' : ''}`}>{result.text}</p>
      {live && <SendCard send={live} local={list.data?.local ?? local} onChanged={() => list.reload()} />}
      {!live && <p className="rz-faint sd-small">Look at "Sending to vast.ai" on the Runs page for its steps.</p>}
    </div>
  )
}
