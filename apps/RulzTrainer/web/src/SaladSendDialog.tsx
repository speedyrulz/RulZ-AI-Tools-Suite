// Send to SaladCloud from the Train page: what is different there, the machine to order with its price and spending limit, and what
// goes up. Nothing is ordered before Send, and one press orders one machine. docs/saladcloud-plan.md, "Phase 3 in detail", part 3.
import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { AppLink } from './components'
import { errorText, perHour, usd } from './gpusModel'
import * as I from './icons'
import { SETTINGS_HREF } from './route'
import { SaladSendCard } from './SaladCards'
import {
  firstChoice, firstForm, goOnLabel, goOnText, gpuRows, limitsOf, money, orderOf, orderPrice, orderProblem, paysFor, postSaladSend, PRIORITIES, saladBlocked, saladCalls, saladResult, tooSmall, truths,
  type OrderForm, type Priority, type SaladPreview, type SaladResult, type SaladSend
} from './saladModel'
import { draftRef } from './SendDialog'
import type { FileChoice } from './sendModel'
import { PlanHead, PlanParts } from './SendPlan'
import { CheckBox, Dialog } from './ui'
import { useSaladSends } from './useSalad'

/** The dialog is long: a message that appears is scrolled to. */
const toView = (e: HTMLElement | null) => e?.scrollIntoView?.({ block: 'nearest' })

export function SaladSendDialog({ onClose }: { onClose: () => void }) {
  const [p, setP] = useState<SaladPreview | null>(null)
  const [form, setForm] = useState<OrderForm | null>(null)
  const [choice, setChoice] = useState<FileChoice | null>(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<SaladResult | null>(null)
  const [end, setEnd] = useState<SaladResult | null>(null)

  /** `told`: why the plan is read again: it stays shown over the new plan. The form keeps what was typed. */
  const load = useCallback(async (told = '') => {
    setBusy(true)
    setError(told)
    setNote(null)
    try {
      const d = await draftRef()
      if (!d) throw new Error('The settings are not loaded yet. Open the Train page once, then try again.')
      const now = await saladCalls.preview(d.id, d.rev)
      setP(now)
      setChoice(firstChoice(now))
      setForm((f) => f ?? firstForm(now))
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }, [])
  useEffect(() => { void load() }, [load])

  const send = async () => {
    if (!p || !form || !choice) return
    setBusy(true)
    setError('')
    const r = saladResult(await postSaladSend(p, choice, form))
    setBusy(false)
    if (r.kind === 'sent' || r.kind === 'uncertain' || r.kind === 'unknown') setEnd(r)
    else if (r.kind === 'changed') void load(r.text)
    else setNote(r)
  }

  const blocked = p && form && choice ? saladBlocked(p, choice, form, p.local) : ''
  const price = p && form ? orderPrice(form, p.gpus) : null
  const small = p && form ? tooSmall(form, p.gpus) : ''
  // a button that goes off while it works loses the focus: give it back, or the next Tab begins far from the answer
  const sendBtn = useRef<HTMLButtonElement>(null)
  const closeBtn = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    if (busy || document.activeElement !== document.body) return
    const to = sendBtn.current && !sendBtn.current.disabled ? sendBtn.current : closeBtn.current
    to?.focus({ preventScroll: true })
  }, [busy])
  return (
    <Dialog
      title={end ? 'Send to SaladCloud' : `Send ${p?.job ?? 'this run'} to SaladCloud`}
      desc={end ? undefined : 'Nothing is ordered or copied until you press Send.'}
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus ref={closeBtn} onClick={onClose}>{end ? 'Close' : 'Cancel'}</button>
        {!end && p && <button type="button" className="rz-btn rz-btn--primary" ref={sendBtn} disabled={busy || !!blocked} title={blocked || undefined} onClick={() => void send()}><I.Send className="rz-icon" aria-hidden />Send</button>}
      </>}
    >
      <div className="sd sd-dlg">
        {error && <p className="sd-err" role="alert" ref={toView}><I.Error className="rz-icon" aria-hidden />{error}</p>}
        {!p && !error && <p className="rz-faint" role="status">Reading the settings and SaladCloud's prices.</p>}
        {!p && error && !busy && <div className="sd-acts"><button type="button" className="rz-btn rz-btn--secondary" onClick={() => void load()}>Try again</button></div>}
        {end && <Sent result={end} />}
        {!end && p && form && choice && (
          <div className="sd-prev">
            <PlanHead p={p} />
            <section aria-label="Before you send">
              <h3 className="sd-h">Before you send</h3>
              <ul className="sl-truths">{truths(form, p.goes_on).map((x) => <li key={x}>{x}</li>)}</ul>
            </section>
            <Order p={p} form={form} set={(patch) => setForm({ ...form, ...patch })} />
            <PlanParts p={p} c={choice} set={(patch) => setChoice({ ...choice, ...patch })} local={p.local} place="the machine" />
            {blocked
              ? <p className="sd-why" role="status" data-blocked>{blocked}</p>
              : <p className="sd-line" role="status"><b>Send orders one machine</b> at {perHour(price)} at most. This app ends it when {usd(money(form.dollars))} is spent.</p>}
            {!blocked && small && <p className="sd-err" role="status" data-small><I.Warn className="rz-icon" aria-hidden />{small}</p>}
            {note && <p className={`sd-note${note.kind === 'no_answer' ? '' : ' sd-note--err'}`} role="alert" ref={toView}>{note.text}</p>}
          </div>
        )}
      </div>
    </Dialog>
  )
}

/** The machine to order: GPUs, priority, spending limit, and the rest below a line. */
function Order({ p, form, set }: { p: SaladPreview; form: OrderForm; set: (patch: Partial<OrderForm>) => void }) {
  const [free, setFree] = useState<{ about: string; text: string } | null>(null)
  const [asking, setAsking] = useState(false)
  const price = orderPrice(form, p.gpus)
  const limits = limitsOf(form.gpus, p.gpus)
  // what the count was asked for: another choice makes it old
  const about = JSON.stringify([form.gpus, form.priority, form.countries, form.cpu, form.ram, form.disk])
  const count = async () => {
    setAsking(true)
    try {
      const { price: _p, dollars: _d, window_hours: _w, moves: _m, ...order } = orderOf(form, p.gpus)
      const n = (await saladCalls.free(order)).free[form.priority]
      setFree({ about, text: n == null ? 'SaladCloud gave no number.' : n === 0 ? 'None is free right now. One may still come: the order waits for it, and waiting costs nothing.' : `${n} ${n === 1 ? 'is' : 'are'} free right now.` })
    } catch (e) {
      setFree({ about, text: errorText(e) })
    } finally {
      setAsking(false)
    }
  }
  const pick = (id: string) => set({ gpus: form.gpus.includes(id) ? form.gpus.filter((x) => x !== id) : [...form.gpus, id] })
  const range = (r: [number, number] | undefined, unit: string) => (r ? `${r[0]} to ${r[1]}${unit}` : '')
  const box = (label: string, value: string, key: 'cpu' | 'ram' | 'disk' | 'hours' | 'dollars' | 'moves', hint: ReactNode, aria = label) => (
    <label className="gp-f"><span>{label}</span>
      <input className="rz-input gp-num" inputMode="decimal" aria-label={aria} value={value} onChange={(e) => set({ [key]: e.target.value })} />
      {hint && <small>{hint}</small>}
    </label>
  )
  const orderBad = orderProblem({ ...form, dollars: '1000' }, p.gpus) // (the count does not need a limit)
  return (
    <section className="sl-order" aria-label="The machine">
      <h3 className="sd-h">The machine</h3>
      {p.gpus_message && <p className="sd-err sd-small" role="alert"><I.Error className="rz-icon" aria-hidden /><span>{p.gpus_message} See <AppLink className="rz-link" href={SETTINGS_HREF}>Settings, SaladCloud</AppLink>.</span></p>}
      {p.needs.vram_gb != null && <p className="sd-small">This run needs about {Math.ceil(p.needs.vram_gb)} GB of video memory.</p>}
      <label className="gp-f"><span>Priority</span>
        <select className="rz-select" aria-label="Priority" value={form.priority} onChange={(e) => set({ priority: e.target.value as Priority })}>
          {PRIORITIES.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}
        </select>
        <small>{PRIORITIES.find((x) => x.id === form.priority)?.note}</small>
      </label>
      {p.gpus.length > 0 && (
        <ul className="sd-list sl-gpus" aria-label="GPUs">
          {gpuRows(p.gpus, form.priority).map(({ gpu: g, price: each, why }) => (
            <li key={g.id} className="sd-inst" data-gpu={g.id}>
              <CheckBox checked={form.gpus.includes(g.id)} onChange={() => pick(g.id)} label={g.name} />
              <span className="sd-inst__main">
                <span><b>{g.name}</b>{g.fit && g.fit.level !== 'unknown' && <> <span className={`rz-badge rz-badge--sm ${g.fit.level === 'ok' ? 'rz-badge--ok' : 'rz-badge--warn'}`}>{g.fit.level === 'ok' ? 'Fits' : 'Too small'}</span></>}{g.high_demand && <> <span className="rz-badge rz-badge--sm">High demand</span></>}</span>
                {(why || g.fit) && <span className="rz-faint sd-small">{why || g.fit?.text}</span>}
              </span>
              <span className="sd-inst__side rz-tnum">{perHour(each)}</span>
            </li>
          ))}
        </ul>
      )}
      <p className="sd-small rz-faint">You get one machine. With several GPUs ticked, SaladCloud picks one of them, and the highest price counts for the limit.</p>
      <div className="sd-acts">
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={asking || !!orderBad} title={orderBad || undefined} onClick={() => void count()}>How many are free?</button>
        {free?.about === about && <span className="sd-small" role="status" data-free>{free.text}</span>}
      </div>
      {box('Spending limit in dollars', form.dollars, 'dollars', paysFor(form.dollars, price) || 'For the whole run. This app ends the machine when it is spent.')}
      <div className="sl-go">
        <label className="rz-check"><CheckBox checked={form.go} onChange={() => set({ go: !form.go })} label={goOnLabel(p.goes_on)} /><span className="rz-check__label">{goOnLabel(p.goes_on)}</span></label>
        <p className="sd-small rz-muted" data-go-on>{form.go ? goOnText(p.goes_on) : 'The run is over then. What came to this PC stays here.'}</p>
        {form.go && p.goes_on.states && box('Other machines at most', form.moves, 'moves', '1 to 20. The run has one machine at a time.')}
      </div>
      <details className="sd-det"><summary>Size, country and time without this PC</summary>
        <div className="gp-row sl-size">
          {box('CPUs', form.cpu, 'cpu', range(limits?.cpu, ''))}
          {box('RAM in GB', form.ram, 'ram', range(limits?.ram_gb, ' GB'))}
          {box('Disk in GB', form.disk, 'disk', range(limits?.disk_gb, ' GB'))}
        </div>
        <label className="gp-f"><span>Countries</span>
          <input className="rz-input" aria-label="Countries" spellCheck={false} placeholder="Any" value={form.countries} onChange={(e) => set({ countries: e.target.value })} />
          <small>Two letters each, such as us, de. Empty: any country.</small>
        </label>
        {box('Hours the machine may go on without this PC', form.hours, 'hours', 'If this PC goes off, SaladCloud ends the machine this long after the app last looked, or earlier when the limit is spent.', 'Hours without this PC')}
      </details>
    </section>
  )
}

function Sent({ result }: { result: SaladResult }) {
  const list = useSaladSends()
  const made: SaladSend | null = 'send' in result ? result.send : null
  const now = list.data?.sends.find((x) => x.id === made?.id) ?? made
  return (
    <div className="sd-sent sl-sent" role="status">
      <p className={`sd-note${result.kind === 'sent' ? '' : ' sd-note--err'}`}>{result.text}</p>
      {now && <SaladSendCard send={now} onChanged={list.reload} />}
    </div>
  )
}
