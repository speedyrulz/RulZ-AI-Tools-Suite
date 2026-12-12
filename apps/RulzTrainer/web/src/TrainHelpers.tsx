// The Train page's helper buttons, beside the settings they check (parity release 4.105.0, slices E and F; docs/new-ui-
// contract.md, "Parity release: Train helpers"): Scan dataset, the four previews, Download / verify model, Download now,
// and the probe prompt presets. Each button starts a job on the settings the draft holds at the click; the result (text,
// pictures) stays under the button, and is found again after a reload. Starting is for a browser on this PC.
import { useEffect, useId, useState, useSyncExternalStore } from 'react'
import * as I from './icons'
import './trainHelpers.css'
import { ApiError, getJson, sendJson } from './api'
import { draftStore } from './trainData'
import { readyToDownload } from './trainActions'
import { toast } from './toast'
import { Dialog } from './ui'
import { useTrain } from './trainCtx'
import { SettingExtras } from './SettingExtras'
import {
  HELPERS_BASE, LOCAL_REASON, helperStore, helpersAfter, isRunning, jobLine, jobPercent, pictureUrl, presetsAfter,
  type HelperDef, type JobView
} from './trainHelpersModel'

const ICONS = { Image: I.Image, Layers: I.Layers, ScanFace: I.ScanFace, PersonStanding: I.PersonStanding, Search: I.Search, Download: I.Download }

function useHelpers() {
  const st = useSyncExternalStore(helperStore.subscribe, helperStore.getSnapshot)
  useEffect(() => {
    void helperStore.ensureLoaded()
  }, [])
  return st
}

function Result({ job }: { job: JobView }) {
  const pics = job.state === 'done' ? job.result?.pictures ?? [] : []
  return (
    <>
      {job.state === 'done' && job.result?.note && <p className="th__about">{job.result.note}</p>}
      {pics.length > 0 && (
        <ul className="th__pics" aria-label="Pictures">
          {pics.map((p) => (
            <li key={p.n} className="th__pic">
              {p.has ? <img src={pictureUrl(job.id, p.n)} alt={p.caption} loading="lazy" /> : <span className="th__none" aria-hidden>No picture</span>}
              <span className="th__cap" title={p.caption}>{p.caption}</span>
            </li>
          ))}
        </ul>
      )}
    </>
  )
}

/** One helper button with its status line and result. */
export function HelperButton({ def }: { def: HelperDef }) {
  const st = useHelpers()
  const job = st.jobs[def.id]
  const running = isRunning(job)
  const starting = !!st.starting[def.id]
  const remote = st.local === false
  const Icon = ICONS[def.icon]
  const err = st.errors[def.id]
  const pct = job ? jobPercent(job) : null
  const id = useId()
  return (
    <div className="tf tf--wide th" data-helper={def.id} data-state={job?.state}>
      <div className="th__bar">
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={remote || running || starting} title={remote ? LOCAL_REASON : def.about} aria-describedby={`${id}-a`} onClick={() => void helperStore.start(def.id)}>
          <Icon className="rz-icon" aria-hidden />{def.label}
        </button>
        <span className="th__about" id={`${id}-a`}>{remote ? LOCAL_REASON : def.about}</span>
      </div>
      {(running || starting) && (
        <div className="th__run" role="status" aria-live="polite">
          {pct != null ? <progress className="th__bar2" max={100} value={pct} aria-label={`${def.label}: ${pct} percent`} /> : <span className="th__busy" aria-hidden />}
          <span className="th__text">{job && running ? job.text || def.working : def.working}{pct != null ? ` ${pct}%` : ''}</span>
        </div>
      )}
      {err && <p className="th__err" role="alert"><I.Warn className="rz-icon" aria-hidden />{err}</p>}
      {job && !running && (
        <div className="th__res" role="status" aria-live="polite">
          {job.state === 'failed' ? (
            <p className="th__err"><I.Warn className="rz-icon" aria-hidden />{jobLine(job)}</p>
          ) : (
            <p className={`th__line${job.result && !job.result.ok ? ' th__line--warn' : ''}`}>{jobLine(job)}</p>
          )}
          <Result job={job} />
          <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm th__clear" onClick={() => helperStore.dismiss(def.id)}>Clear</button>
        </div>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- the probe prompt presets

interface PresetRow {
  key: string
  label: string
  mine: boolean
}
interface PresetList {
  presets: { face: PresetRow[]; body: PresetRow[] }
}

const KIND_NAME = { face: 'Face', body: 'Body' } as const
const errText = (e: unknown): string => (e instanceof ApiError || e instanceof Error ? e.message : 'The request failed.')

/** The preset select under a probe prompt: pick one to fill the prompt and what it should show; save yours; delete yours. */
export function PresetBar({ kind }: { kind: 'face' | 'body' }) {
  const st = useHelpers()
  const remote = st.local === false
  const [list, setList] = useState<PresetRow[] | null>(null)
  const [picked, setPicked] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [naming, setNaming] = useState(false)
  const [name, setName] = useState('')
  const label = `${KIND_NAME[kind]} probe preset`
  useEffect(() => {
    let live = true
    getJson<PresetList>(`${HELPERS_BASE}/probe-presets`).then(
      (r) => { if (live) setList(r.presets[kind]) },
      (e) => { if (live) setError(errText(e)) }
    )
    return () => { live = false }
  }, [kind])
  const mine = picked.startsWith('my:')
  const pick = async (key: string) => {
    setPicked(key)
    if (!key) return
    setBusy(true)
    setError('')
    try {
      const why = await readyToDownload()
      if (why) throw new Error(why)
      const r = await sendJson<{ prompt: string; expect: string }>('POST', `${HELPERS_BASE}/probe-presets/apply`, { kind, key })
      draftStore.set(`probe_${kind}_prompt`, r.prompt)
      draftStore.set(`probe_${kind}_expect`, r.expect)
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const save = async () => {
    const n = name.trim()
    if (!n) return
    setBusy(true)
    setError('')
    try {
      const why = await readyToDownload()
      if (why) throw new Error(why)
      const r = await sendJson<PresetList & { key: string; message: string }>('POST', `${HELPERS_BASE}/probe-presets`, { kind, name: n })
      setList(r.presets[kind])
      setPicked(r.key)
      setNaming(false)
      setName('')
      toast(r.message)
    } catch (e) {
      setError(errText(e))
      setNaming(false)
    } finally {
      setBusy(false)
    }
  }
  const remove = async () => {
    setBusy(true)
    setError('')
    try {
      const r = await sendJson<PresetList & { message: string }>('POST', `${HELPERS_BASE}/probe-presets/delete`, { kind, key: picked })
      setList(r.presets[kind])
      setPicked('')
      toast(r.message)
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const builtIn = (list ?? []).filter((r) => !r.mine)
  const own = (list ?? []).filter((r) => r.mine)
  return (
    <div className="tf tf--wide th th--preset" data-preset={kind}>
      <div className="th__bar">
        <select className="rz-select th__sel" aria-label={label} value={picked} disabled={busy || list == null} onChange={(e) => void pick(e.target.value)}>
          <option value="">{label}: choose one</option>
          <optgroup label="Built in">{builtIn.map((r) => <option key={r.key} value={r.key}>{r.label}</option>)}</optgroup>
          {own.length > 0 && <optgroup label="Yours">{own.map((r) => <option key={r.key} value={r.key}>{r.label}</option>)}</optgroup>}
        </select>
        <button type="button" className="rz-iconbtn" aria-label={`Save the ${kind} probe prompt as a preset of your own`} title={remote ? LOCAL_REASON : `Save the ${kind} probe prompt as a preset of your own`} disabled={remote || busy} onClick={() => { setName(''); setNaming(true) }}>
          <I.BookmarkPlus className="rz-icon" aria-hidden />
        </button>
        {mine && (
          <button type="button" className="rz-iconbtn" aria-label="Delete the picked preset of your own" title={remote ? LOCAL_REASON : 'Delete the picked preset of your own'} disabled={remote || busy} onClick={() => void remove()}>
            <I.Trash className="rz-icon" aria-hidden />
          </button>
        )}
      </div>
      <p className="th__about">Writes a ready-made prompt, with your trigger word and subject, into the {kind} probe prompt above and sets what it should show. Edit it freely afterwards.</p>
      {error && <p className="th__err" role="alert"><I.Warn className="rz-icon" aria-hidden />{error}</p>}
      {naming && (
        <Dialog
          title={`Save the ${kind} probe prompt as a preset`}
          desc="Your trigger word and subject are kept as placeholders, so the preset fills in each run's own. A name you used before is replaced."
          onClose={() => setNaming(false)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setNaming(false)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={!name.trim() || busy} onClick={() => void save()}>Save</button>
          </>}
        >
          <input className="rz-input" aria-label="Preset name" autoFocus value={name} maxLength={80} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); if (name.trim() && !busy) void save() } }} />
        </Dialog>
      )}
    </div>
  )
}

// ---------------------------------------------------------------- where the card draws them

/** Drawn after a setting in a card: the helpers whose anchor it is, and the preset select under a probe prompt. */
export function HelpersAfter({ itemId, shown }: { itemId: string; shown: string[] }) {
  const { draft } = useTrain()
  const defs = helpersAfter(itemId, shown, draft)
  const presets = presetsAfter(itemId, shown)
  return (
    <>
      {presets.map((k) => <PresetBar key={k} kind={k} />)}
      {defs.map((d) => <HelperButton key={d.id} def={d} />)}
      <SettingExtras itemId={itemId} shown={shown} />
    </>
  )
}
