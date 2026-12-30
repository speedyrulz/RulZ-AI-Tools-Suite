// Rent: first the offers that fit the run being set up (favorites first, ignored machines left out, the 15% rule marked,
// "fit unknown" said as it is), then all offers with the schema-driven filters in a side panel (a sheet on a phone); the
// rent confirm shows price, disk, credit hours, warnings and the ssh key before anything is sent.
import { useCallback, useEffect, useRef, useState } from 'react'
import type { RefObject } from 'react'
import * as I from './icons'
import { ApiError } from './api'
import { CheckBox, Dialog, useModal } from './ui'
import { useMedia, PHONE_QUERY } from './useMedia'
import { toast } from './toast'
import { useKept } from './kept'
import {
  changedCount, errorText, fitBadge, groupFilters, hoursText, intentText, isChanged, localGate, marginMark, needsText, offerFacts, offerTitle, orderOffers, parseBound,
  isRentOpen, perHour, pressNote, previewLines, RENT_OPEN_TEXT, RENT_SENDING, RENTALS_UNREADABLE_TEXT, SEARCH_AGAIN_TEXT, rentGate, rentLockAfter, setFilter, sshText, toggleIn, usd
} from './gpusModel'
import type { FilterDef, FilterValues, FiltersAnswer, Intent, Offer, OffersAnswer, RentPreview } from './gpusModel'
import { addSshKey, checkIntent, dismissIntent, markStarting, rent, rentPreview, savePrefs, searchOffers, setRentLock, useFilters, useRentLock } from './useGpus'

const PAGE = 50

// ---------------------------------------------------------------- rents whose answer was lost

export function IntentsBar({ intents, onChanged }: { intents: Intent[]; onChanged: () => void }) {
  const [busy, setBusy] = useState<string | null>(null)
  if (!intents.length) return null
  const call = async (label: string, what: 'check' | 'dismiss') => {
    setBusy(label)
    try {
      if (what === 'check') {
        const r = await checkIntent(label)
        toast(r.message, r.found ? 'ok' : 'info')
      } else {
        await dismissIntent(label)
        toast('Dismissed.')
      }
      onChanged()
    } catch (e) {
      toast(errorText(e), 'error')
    }
    setBusy(null)
  }
  return (
    <section className="gp-intents" aria-label="Rents still open">
      <p className="gp-note"><I.Warn className="rz-icon" aria-hidden /><span>A rent has no clear answer yet. It may exist. No other rent is possible until it is found or dismissed.</span></p>
      <ul className="gp-list">
        {intents.map((i) => (
          <li key={i.label} className="gp-intent">
            <span>{intentText(i)}{i.message ? <span className="rz-muted"> {i.message}</span> : null}</span>
            <span className="gp-intent__b">
              <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy === i.label} onClick={() => call(i.label, 'check')}>Look for it</button>
              <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy === i.label} onClick={() => call(i.label, 'dismiss')}>Dismiss</button>
            </span>
          </li>
        ))}
      </ul>
    </section>
  )
}

// ---------------------------------------------------------------- filters (drawn from the server's schema)

function NumBox({ value, onChange, def, label }: { value: unknown; onChange: (n: number | null) => void; def: FilterDef; label: string }) {
  const text = typeof value === 'number' ? String(value) : ''
  const [t, setT] = useState(text)
  // text typed that already means this number stays as typed: "0." on the way to "0.6" is not made "0"
  useEffect(() => setT((cur) => (parseBound(cur) === parseBound(text) ? cur : text)), [text])
  return (
    <input className="rz-input gp-num" inputMode="decimal" aria-label={label} placeholder={def.lo != null && label.startsWith('Lowest') ? String(def.lo) : def.hi != null && label.startsWith('Highest') ? String(def.hi) : ''} value={t}
      onChange={(e) => { setT(e.target.value); onChange(parseBound(e.target.value)) }} />
  )
}

function Control({ def, value, onChange, cat }: { def: FilterDef; value: unknown; onChange: (v: unknown) => void; cat: FiltersAnswer['catalog'] }) {
  const unit = def.unit ? <span className="rz-faint gp-small">{def.unit}</span> : null
  if (def.kind === 'range') {
    const [lo, hi] = Array.isArray(value) ? (value as (number | null)[]) : [null, null]
    return (
      <div className="gp-f"><span>{def.label}</span>
        <div className="gp-pair">
          <NumBox def={def} label={`Lowest ${def.label}`} value={lo} onChange={(n) => onChange([n, hi ?? null])} />
          <span className="rz-faint">to</span>
          <NumBox def={def} label={`Highest ${def.label}`} value={hi} onChange={(n) => onChange([lo ?? null, n])} />
          {unit}
        </div>
        {def.hint && <small className="rz-faint">{def.hint}</small>}
      </div>
    )
  }
  if (def.kind === 'min') {
    return (
      <div className="gp-f"><span>{def.label}</span>
        <div className="gp-pair"><NumBox def={def} label={`${def.label} at least`} value={value} onChange={onChange} />{unit}</div>
        {def.hint && <small className="rz-faint">{def.hint}</small>}
      </div>
    )
  }
  if (def.kind === 'switch') {
    return (
      <label className="gp-tick">
        <CheckBox checked={value === true} onChange={() => onChange(value !== true)} label={def.label} />
        <span>{def.label}{def.hint && <small className="rz-faint"> {def.hint}</small>}</span>
      </label>
    )
  }
  if (def.kind === 'choice') {
    return (
      <label className="gp-f"><span>{def.label}</span>
        <select className="rz-select" value={String(value ?? '')} onChange={(e) => onChange(e.target.value)}>
          {def.options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}
        </select>
        {def.hint && <small className="rz-faint">{def.hint}</small>}
      </label>
    )
  }
  if (def.kind === 'multi') {
    const picked = Array.isArray(value) ? (value as string[]) : []
    if (def.key === 'countries') {
      return (
        <div className="gp-f"><span>{def.label}</span>
          <select className="rz-select" value="" aria-label="Add a country" onChange={(e) => { if (e.target.value) onChange(toggleIn(picked, e.target.value)) }}>
            <option value="">Add a country</option>
            {cat.countries.filter((c) => !picked.includes(c.code)).map((c) => <option key={c.code} value={c.code}>{c.name} ({c.code})</option>)}
          </select>
          <div className="gp-chips">{picked.map((c) => <button key={c} type="button" className="rz-chip" aria-pressed="true" aria-label={`Remove ${c}`} onClick={() => onChange(toggleIn(picked, c))}>{c}<I.X className="rz-icon" aria-hidden /></button>)}</div>
          {def.hint && <small className="rz-faint">{def.hint}</small>}
        </div>
      )
    }
    const opts = def.options.length ? def.options.map(([v]) => v) : cat.gpus
    return (
      <div className="gp-f"><span>{def.label}</span>
        <div className="gp-chips gp-chips--scroll">
          {opts.map((o) => <button key={o} type="button" className="rz-chip" aria-pressed={picked.includes(o)} onClick={() => onChange(toggleIn(picked, o))}>{o}</button>)}
          {!opts.length && <span className="rz-faint gp-small">No list yet.</span>}
        </div>
        {def.hint && <small className="rz-faint">{def.hint}</small>}
      </div>
    )
  }
  return (
    <label className="gp-f"><span>{def.label}</span>
      <input className="rz-input" value={String(value ?? '')} onChange={(e) => onChange(e.target.value)} />
      {def.hint && <small className="rz-faint">{def.hint}</small>}
    </label>
  )
}

/** While it is there, the filters are a modal (see useModal): a part of its own, because a hook cannot be switched on and off. */
function SheetModal({ box, onClose }: { box: RefObject<HTMLElement | null>; onClose: () => void }) {
  useModal(box, onClose)
  return null
}

/** Beside the offers on a wide page; on a phone a sheet over the page, which behaves as a dialog. */
export function FiltersPanel(props: { schema: FiltersAnswer; values: FilterValues; onChange: (v: FilterValues) => void; onSearch: () => void; onSave: () => void; disabled: boolean; open: boolean; onClose: () => void }) {
  const { schema, values } = props
  const groups = groupFilters(schema.filters, schema.groups)
  const n = changedCount(schema.filters, values, schema.defaults)
  const box = useRef<HTMLElement>(null)
  const sheet = useMedia(PHONE_QUERY) && props.open
  return (
    <aside className="gp-filters" data-open={props.open || undefined} aria-label="Filters" ref={box} role={sheet ? 'dialog' : undefined} aria-modal={sheet || undefined}>
      {sheet && <SheetModal box={box} onClose={props.onClose} />}
      <div className="gp-filters__h">
        <b>Filters</b>{n > 0 && <span className="rz-badge rz-badge--sm">{n} changed</span>}
        <span className="grow" />
        <button type="button" className="rz-iconbtn gp-filters__x" aria-label="Close the filters" title="Close the filters" onClick={props.onClose}><I.X className="rz-icon" aria-hidden /></button>
      </div>
      {props.disabled && <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>With Fits this run, the run's needs and your saved search decide. Change the saved search here under All offers.</span></p>}
      <div className="gp-filters__body">
        {groups.map((g, k) => (
          <details key={g.group} open={k === 0 || g.items.some((d) => isChanged(d, values, schema.defaults))}>
            <summary>{g.group}</summary>
            <div className="gp-filters__g">
              {g.items.map((d) => <Control key={d.key} def={d} value={values[d.key]} cat={schema.catalog} onChange={(v) => props.onChange(setFilter(values, d.key, v))} />)}
            </div>
          </details>
        ))}
      </div>
      <div className="gp-filters__f">
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => props.onChange({ ...schema.defaults })}>Reset</button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={props.onSave} title="Keep these filters as your search">Save as my search</button>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={props.disabled} onClick={() => { props.onSearch(); props.onClose() }}>Search</button>
      </div>
    </aside>
  )
}

// ---------------------------------------------------------------- offers

export function OfferRow({ o, margin, local, intentsOpen, lock = null, onRent }: { o: Offer; margin: number; local: boolean; intentsOpen: boolean; lock?: string | null; onRent: (o: Offer) => void }) {
  const fit = fitBadge(o)
  const mark = marginMark(o, margin)
  const gate = rentGate(o, local, intentsOpen, lock)
  return (
    <li className={`gp-offer${o.recommended ? ' gp-offer--rec' : ''}`} data-testid={`offer-${o.id}`}>
      <div className="gp-offer__main">
        <div className="gp-offer__t">
          <b>{offerTitle(o)}</b>
          {fit && <span className={`rz-badge rz-badge--sm${fit.tone === 'ok' ? ' rz-badge--ok' : fit.tone === 'warn' ? ' rz-badge--warn' : ''}`} title={fit.title}>{fit.label}</span>}
          {o.recommended && <span className="rz-badge rz-badge--sm rz-badge--accent"><I.Check className="rz-icon" aria-hidden />Recommended</span>}
          {o.favorite && <span className="rz-badge rz-badge--sm"><I.Sparkles className="rz-icon" aria-hidden />Favorite</span>}
        </div>
        <p className="gp-small rz-muted">{offerFacts(o).join(' · ')}</p>
        {mark && <p className="gp-small rz-faint">{mark}</p>}
        {o.fit && o.fit.level !== 'ok' && <p className="gp-small rz-faint">{o.fit.text}</p>}
      </div>
      <div className="gp-offer__side">
        <div className="gp-offer__price">{perHour(o.dph_total)}<small>with {o.disk_gb} GB</small></div>
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={gate.disabled} title={gate.reason || undefined} onClick={() => onRent(o)}>Rent</button>
        {gate.disabled && <small className="rz-faint gp-gate">{gate.reason}</small>}
      </div>
    </li>
  )
}

interface Result { ans: OffersAnswer | null; error: string | null; loading: boolean }

export function RentPanel({ local, intents, onChanged, onRented }: { local: boolean; intents: Intent[]; onChanged: () => void; onRented: (message: string) => void }) {
  const schema = useFilters(true)
  // the search the person set up (which offers, the filters) is kept for the page's next visit; the offers themselves are not (they go stale)
  const [mode, setMode] = useKept<'fit' | 'all'>('gpus:rent:mode', 'fit')
  const [values, setValues] = useKept<FilterValues | null>('gpus:rent:values', null)
  const [res, setRes] = useState<Result>({ ans: null, error: null, loading: false })
  const [sheet, setSheet] = useState(false)
  const [rentFor, setRentFor] = useState<Offer | null>(null)
  const seq = useRef(0)
  /** The filters of the search on the page: Show more goes on with these, whatever was changed since. */
  const searched = useRef<FilterValues | null>(null)
  const lock = useRentLock()
  const sdata = schema.data
  useEffect(() => {
    if (sdata && !values) setValues({ ...sdata.defaults, ...(sdata.saved ?? {}) })
  }, [sdata, values])

  const run = useCallback((m: 'fit' | 'all', now: FilterValues | null, more = false) => {
    const n = ++seq.current
    const vals = more ? searched.current : now
    searched.current = vals
    const offset = more ? res.ans?.offers.length ?? 0 : 0
    setRes((r) => ({ ans: more ? r.ans : null, error: null, loading: true }))
    searchOffers({ mode: m, ...(m === 'all' && vals ? { filters: vals } : {}), offset, limit: PAGE }).then(
      (a) => {
        if (n !== seq.current) return
        setRes((r) => ({ ans: more && r.ans ? { ...a, offers: [...r.ans.offers, ...a.offers], offset: 0 } : a, error: null, loading: false }))
      },
      (e: unknown) => {
        if (n !== seq.current) return
        const text = e instanceof ApiError && e.code === 'invalid' ? `${e.message} Fix it in Train, then search again.` : errorText(e, 'The search did not work.')
        setRes({ ans: null, error: text, loading: false })
      }
    )
  }, [res.ans])

  // the first search is the offers that fit the run being set up
  const first = useRef(true)
  useEffect(() => {
    if (!first.current) return
    first.current = false
    run(mode, mode === 'all' ? values : null)
  }, [run])
  const pickMode = (m: 'fit' | 'all') => {
    if (m === mode) return
    setMode(m)
    run(m, values)
  }
  const save = () => {
    if (!values) return
    savePrefs(values).then(() => toast('Saved as your search.'), (e: unknown) => toast(errorText(e), 'error'))
  }
  const ans = res.ans
  const list = ans ? orderOffers(ans.offers) : []
  const needs = ans?.needs ? needsText(ans.needs) : ''
  return (
    <div className="gp-rent">
      <div className="gp-rent__main">
        <div className="gp-modebar">
          <div className="rp-seg" role="group" aria-label="Which offers">
            <button type="button" className="rz-chip" aria-pressed={mode === 'fit'} onClick={() => pickMode('fit')}>Fits this run</button>
            <button type="button" className="rz-chip" aria-pressed={mode === 'all'} onClick={() => pickMode('all')}>All offers</button>
          </div>
          <span className="grow" />
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm gp-filters__open" onClick={() => setSheet(true)}><I.SlidersHorizontal className="rz-icon" aria-hidden />Filters{sdata && values ? (changedCount(sdata.filters, values, sdata.defaults) ? ` (${changedCount(sdata.filters, values, sdata.defaults)})` : '') : ''}</button>
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={res.loading} onClick={() => run(mode, values)}><I.RotateCcw className="rz-icon" aria-hidden />Search again</button>
        </div>
        <IntentsBar intents={intents} onChanged={onChanged} />
        {lock && intents.length === 0 && (
          <p className="gp-note gp-note--warn" role="status"><I.Warn className="rz-icon" aria-hidden /><span>{lock}</span>
            {lock !== RENT_SENDING && <>
              <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={onChanged}>Look again</button>
              <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => setRentLock(null)}>I have checked: clear this</button>
            </>}
          </p>
        )}
        {!local && <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>You can look at offers here. Renting is only from a browser on this PC.</span></p>}
        {mode === 'fit' && needs && <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>{needs}</span></p>}
        {res.loading && <p className="gp-note" role="status">Searching vast.ai ...</p>}
        {res.error && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{res.error}</p>}
        {ans && !res.loading && (
          <p className="gp-small rz-faint" role="status">
            {ans.total} {ans.total === 1 ? 'offer' : 'offers'}
            {ans.hidden ? `, ${ans.hidden} on ignored machines left out` : ''}
            {mode === 'fit' && ans.not_fitting ? `, ${ans.not_fitting} that do not fit left out` : ''}
            {ans.machines_error ? `. The machine list could not be read, so ignored machines may show: ${ans.machines_error}` : ''}
          </p>
        )}
        {ans && list.length === 0 && !res.loading && <div className="rp-empty">{mode === 'fit' ? 'No offer fits this run with your saved search. Try All offers, or widen the search.' : 'No offer matches these filters.'}</div>}
        <ul className="gp-offers">
          {list.map((o) => <OfferRow key={o.id} o={o} margin={ans?.margin ?? 0.15} local={local} intentsOpen={intents.length > 0} lock={lock} onRent={setRentFor} />)}
        </ul>
        {ans && ans.offers.length < ans.total && (
          <button type="button" className="rz-btn rz-btn--secondary" disabled={res.loading} onClick={() => run(mode, values, true)}>Show more ({ans.total - ans.offers.length} left)</button>
        )}
      </div>
      {sdata && values && (
        <FiltersPanel schema={sdata} values={values} onChange={setValues} onSearch={() => run('all', values)} onSave={save} disabled={mode === 'fit'} open={sheet} onClose={() => setSheet(false)} />
      )}
      {schema.error && !sdata && <p className="gp-err" role="alert">{`The filters could not be read: ${schema.error}`}</p>}
      {rentFor && <RentDialog offer={rentFor} onChanged={onChanged} onClose={() => setRentFor(null)} onRented={(m) => { setRentFor(null); onRented(m) }} onSearchAgain={() => { setRentFor(null); run(mode, values) }} />}
    </div>
  )
}

// ---------------------------------------------------------------- the rent confirm

type Done = { tone: 'ok' | 'warn' | 'error'; text: string; final: boolean; stale?: boolean }

export function RentDialog({ offer, onClose, onRented, onSearchAgain, onChanged }: { offer: Offer; onChanged: () => void; onClose: () => void; onRented: (message: string) => void; onSearchAgain: () => void }) {
  const [p, setP] = useState<RentPreview | null>(null)
  const [error, setError] = useState('')
  const [bid, setBid] = useState<string>(offer.min_bid != null ? String(offer.min_bid) : '')
  const [template, setTemplate] = useState('')
  const [busy, setBusy] = useState(false)
  const [note, setNote] = useState<Done | null>(null)
  const isBid = offer.type === 'bid'
  const bidNum = isBid ? parseBound(bid) : null
  const load = useCallback((b: number | null) => {
    setError('')
    rentPreview(offer.id, b).then(
      (r) => { setP(r); setTemplate((t) => t || r.template) },
      (e: unknown) => setError(e instanceof ApiError && e.code === 'search_again' ? 'This offer is not from a recent search. Search again.' : errorText(e, 'The offer could not be looked at.'))
    )
  }, [offer.id])
  useEffect(() => load(isBid ? parseBound(offer.min_bid != null ? String(offer.min_bid) : '') : null), [load, isBid, offer.min_bid])

  const addKey = async () => {
    setBusy(true)
    const r = await addSshKey()
    if (r.outcome === 'done') {
      toast(r.answer?.message ?? 'Done.')
      load(bidNum)
    } else setError(pressNote(r.outcome, errorText(r.error, '')))
    setBusy(false)
  }
  const go = async () => {
    if (!p || p.price_per_hour == null) return
    setBusy(true)
    setNote(null)
    setRentLock(rentLockAfter('sending'))
    const r = await rent(offer, p.price_per_hour, template || p.template, bidNum, p.disk_gb)
    setBusy(false)
    const text = r.error instanceof ApiError ? r.error.message : ''
    const code = r.error instanceof ApiError ? r.error.code : ''
    setRentLock(rentLockAfter(r.outcome, code))
    onChanged() // the account and the open rents, whatever the answer was
    if (r.outcome === 'done') {
      const id = r.answer?.rental?.id
      if (typeof id === 'number') markStarting(id, offer.gpu_name)
      onRented(r.answer?.message ?? 'Rented. It shows under Your instances.')
      return
    }
    if (r.outcome === 'pending') setNote({ tone: 'warn', text: pressNote('pending', r.answer?.message), final: true })
    else if (r.outcome === 'unknown') setNote({ tone: 'warn', text: pressNote('unknown', text), final: true })
    else if (r.outcome === 'refused') {
      setNote({ tone: 'error', text: isRentOpen(r.error) ? RENT_OPEN_TEXT : code === 'rentals_unreadable' ? RENTALS_UNREADABLE_TEXT : code === 'search_again' ? SEARCH_AGAIN_TEXT : pressNote('refused', text), final: false, stale: code === 'price_changed' || code === 'search_again' || code === 'gone' })
    } else setNote({ tone: 'warn', text: pressNote(r.outcome, text), final: false })
  }
  const lines = p ? previewLines(p) : []
  const ssh = p ? sshText(p.ssh) : null
  const localOk = !localGate(p?.local ?? false).disabled
  const blocked = p?.blocked ?? []
  const final = note?.final === true
  const canGo = !!p && p.can_rent && p.price_per_hour != null && !busy && !final && localOk
  return (
    <Dialog
      title={`Rent ${offerTitle(offer)}?`}
      desc="It starts billing at once and keeps billing until you stop or destroy it."
      onClose={() => { if (!busy) onClose() }}
      foot={<>
        {note?.stale && <button type="button" className="rz-btn rz-btn--secondary" onClick={onSearchAgain}>Search again</button>}
        <button type="button" className="rz-btn rz-btn--secondary" data-autofocus disabled={busy} onClick={onClose}>{final ? 'Close' : 'Cancel'}</button>
        {!final && <button type="button" className="rz-btn rz-btn--primary" disabled={!canGo} title={!localOk ? 'Only from a browser on this PC.' : undefined} onClick={go}>
          {note && !note.stale && note.tone === 'warn' ? 'Press again (the same press)' : `Rent for ${perHour(p?.price_per_hour)}`}
        </button>}
      </>}
    >
      <div className="gp-dlg">
        {!p && !error && <p className="gp-note" role="status">Reading the offer ...</p>}
        {error && <p className="gp-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
        {p && (
          <>
            <ul className="gp-list">{lines.map((l) => <li key={l}>{l}</li>)}</ul>
            {p.hours_after != null && <p className="gp-small rz-muted">With it, your credit lasts about {hoursText(p.hours_after)}. Credit {usd(p.credit)}.</p>}
            {p.no_timer_note && <p className="gp-small rz-muted" data-timer="info">{p.no_timer_note}</p>}
            {isBid && (
              <label className="gp-f"><span>Your bid ($ per hour for the GPU; at least {perHour(p.min_bid)})</span>
                <div className="gp-pair"><input className="rz-input gp-num" inputMode="decimal" value={bid} onChange={(e) => setBid(e.target.value)} />
                  <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => load(bidNum)}>Check the price</button></div>
              </label>
            )}
            {p.templates.length > 1 && (
              <label className="gp-f"><span>Template</span>
                <select className="rz-select" value={template || p.template} onChange={(e) => setTemplate(e.target.value)}>
                  {p.templates.map((t) => <option key={t.key} value={t.key}>{t.name}{t.current ? '' : ' (not current)'}</option>)}
                </select>
              </label>
            )}
            {p.templates_error && <p className="gp-small gp-bad">{p.templates_error}</p>}
            {ssh && (
              <p className={`gp-note${ssh.ok ? '' : ' gp-note--warn'}`}>{ssh.ok ? <I.Check className="rz-icon" aria-hidden /> : <I.Warn className="rz-icon" aria-hidden />}<span>{ssh.text}</span>
                {!ssh.ok && p.ssh === 'not_on_account' && <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy || !localOk} title={!localOk ? 'Only from a browser on this PC.' : undefined} onClick={addKey}>Add it to my account</button>}
              </p>
            )}
            {blocked.map((b) => <p key={b} className="gp-note gp-note--warn"><I.Warn className="rz-icon" aria-hidden /><span>{b}</span></p>)}
          </>
        )}
        {note && <p className={note.tone === 'error' ? 'gp-err' : 'gp-note gp-note--warn'} role="alert">{note.tone === 'error' ? <I.Error className="rz-icon" aria-hidden /> : <I.Warn className="rz-icon" aria-hidden />}<span>{note.text}</span></p>}
      </div>
    </Dialog>
  )
}
