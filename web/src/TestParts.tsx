// Small parts of the Test LoRAs pages (phase 4, release 4c): the state badge and Pick this file of a test's column.
import { RefObject, useEffect, useRef, useState } from 'react'
import { ApiError, getJson, sendJson } from './api'
import { toast } from './toast'
import { PICK_REMEMBERS, PickPanel } from './ComparePick'
import { slotLook } from './compareModel'
import { sizeText } from './FilesView'
import * as I from './icons'
import { PickInfo, downloadPct, downloading, pickPlan, stateLook, testPath } from './testsModel'
import { useDownload } from './useTests'
import { useComfyCopy } from './useComfyCopy'
import { useModal } from './ui'

export function StateBadge({ state, text }: { state: string; text: string }) {
  const look = stateLook(state, text)
  return <span className={`rz-badge ${look.cls}`}>{look.label}</span>
}

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

/** The side panel of an instance test's file: Download from instance N, or from Google Drive for a LoRA from there (with
 *  progress), then Download and Copy to ComfyUI. */
function InstancePick({ where, id, cid, info, label, slot, note, onUse, onClose }: { where: string; id: string; cid: string; info: PickInfo; label: string; slot: number; note: string; onUse: () => Promise<void>; onClose: () => void }) {
  const box = useRef<HTMLElement>(null)
  useModal(box, onClose)
  const plan = pickPlan(info)
  const dl = useDownload(`${where}/${id}/${cid}`, where, id, cid)
  const done = dl.state?.state === 'done' ? dl.state.fetched : null
  const fetched = plan.mode === 'fetched' ? { download: plan.download, comfyui: plan.comfyui } : done
  const drive = info.source === 'drive' // the copy comes from Google Drive, not from the instance
  const comfy = useComfyCopy('', fetched?.comfyui)
  const [saving, setSaving] = useState(false)
  const copy = async () => {
    setSaving(true)
    try {
      await onUse() // the card written by the copy reads what this remembers
      await comfy.copy([info.file])
    } finally {
      setSaving(false)
    }
  }
  const look = slotLook(slot)
  const pct = dl.state ? downloadPct(dl.state) : null
  const failed = dl.state?.state === 'failed' ? dl.state.error ?? 'The copy failed.' : null
  return (
    <div className="rz-overlay cp-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <section className="cp-panel" role="dialog" aria-modal="true" aria-label={`Pick a file of ${label}`} ref={box}>
        <div className="cp-panel__head">
          <div>
            <h2 className="cp-panel__title">Pick this file</h2>
            <p className="cp-panel__sub"><span className="cp-swatch" style={{ background: look.token }} aria-hidden />{label}</p>
          </div>
          <button type="button" className="rz-iconbtn" aria-label="Close" title="Close" onClick={onClose}><I.X className="rz-icon" aria-hidden /></button>
        </div>
        <div className="cp-panel__body">
          <p className="cp-hint">{note}. The file the test used: {info.file}{info.step != null ? ` (step ${info.step.toLocaleString('en-US')})` : ''}.{info.run_id != null ? ' The run is not renamed.' : ''}</p>
          {!fetched && (
            <>
              <p className="cp-note"><I.Info className="rz-icon" aria-hidden />{drive ? 'The file is in Google Drive. Copy it here first.' : `The file is on instance ${String(info.instance)}. Copy it here first.`}</p>
              <div className="cp-actions">
                <button type="button" className="rz-btn rz-btn--primary" disabled={dl.busy || downloading(dl.state)} onClick={dl.start}>
                  <I.Download className="rz-icon" aria-hidden />{failed || dl.error ? 'Try again' : drive ? 'Download from Google Drive' : `Download from instance ${String(info.instance)}`}
                </button>
              </div>
              {dl.state && dl.state.state === 'running' && (
                <div className="tl-dl" role="status">
                  <div className="rz-progress" role="progressbar" aria-label="Download progress" aria-valuenow={pct ?? undefined} aria-valuemin={0} aria-valuemax={100}>
                    <div className={`rz-progress__fill${pct == null ? ' rz-progress__fill--busy' : ''}`} style={{ width: `${pct ?? 100}%` }} />
                  </div>
                  <span className="rz-faint rp-small rz-tnum">{sizeText(dl.state.bytes)}{dl.state.size ? ` of ${sizeText(dl.state.size)}` : ''}</span>
                </div>
              )}
              {(failed || dl.error) && <p className="cp-err" role="alert">{failed ?? dl.error}</p>}
            </>
          )}
          {fetched && (
            <>
              <p className="cp-note"><I.Check className="rz-icon" aria-hidden />The file is here.</p>
              <div className="cp-actions">
                <a className="rz-btn rz-btn--primary" href={fetched.download} download onClick={() => { void onUse() }}><I.Download className="rz-icon" aria-hidden />Download</a>
                <button type="button" className="rz-btn rz-btn--secondary" disabled={comfy.busy || saving} onClick={() => { void copy() }}>
                  <I.Copy className="rz-icon" aria-hidden />Copy to ComfyUI
                </button>
              </div>
              <p className="cp-hint">{PICK_REMEMBERS}</p>
            </>
          )}
        </div>
      </section>
      {comfy.dialogs}
    </div>
  )
}

/** Pick this file on a test's column: asks the server which file that LoRA was, then opens the run's own Pick this file with it ticked (This PC) or the instance download. */
export function TestPick({ where, id, cid, label, slot, strength, note, onClose }: { where: string; id: string; cid: string; label: string; slot: number; strength: number; note: string; onClose: () => void }) {
  // the strength of the picked column, saved for the file's info card when it is taken (strength 0 is no LoRA's)
  const onUse = async () => {
    if (!(strength > 0)) return
    try {
      await sendJson('POST', testPath(where, id, `/pick/${encodeURIComponent(cid)}`), { strength })
    } catch (e) {
      toast(`The strength was not remembered for the info card: ${msg(e)}`, 'error')
    }
  }
  const [st, setSt] = useState<{ info: PickInfo | null; error: string | null; again: boolean }>({ info: null, error: null, again: false })
  const [again, setAgain] = useState(0)
  useEffect(() => {
    let dead = false
    setSt({ info: null, error: null, again: false })
    getJson<PickInfo>(testPath(where, id, `/pick/${encodeURIComponent(cid)}`))
      .then((info) => { if (!dead) setSt({ info, error: null, again: false }) })
      // a 409 cannot_pick (a soup, a loose file, an instance test without its notes) and a 404 are answers that asking again does not change
      .catch((e: unknown) => { if (!dead) setSt({ info: null, error: msg(e), again: !(e instanceof ApiError && (e.status === 404 || (e.status === 409 && e.code === 'cannot_pick'))) }) })
    return () => { dead = true }
  }, [where, id, cid, again])
  const box = useRef<HTMLElement>(null)
  const plan = st.info ? pickPlan(st.info) : null
  if (st.info && plan?.mode === 'run') {
    return <PickPanel id={plan.runId} name={label} look={slotLook(slot)} answer={null} step={0} exact={{ file: plan.file, note, onUse }} onClose={onClose} />
  }
  if (st.info) return <InstancePick where={where} id={id} cid={cid} info={st.info} label={label} slot={slot} note={note} onUse={onUse} onClose={onClose} />
  return <PickWaiting box={box} label={label} error={st.error} onClose={onClose} onRetry={st.again ? () => setAgain((n) => n + 1) : null} />
}

function PickWaiting({ box, label, error, onClose, onRetry }: { box: RefObject<HTMLElement | null>; label: string; error: string | null; onClose: () => void; onRetry: (() => void) | null }) {
  useModal(box, onClose)
  return (
    <div className="rz-overlay cp-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose() }}>
      <section className="cp-panel" role="dialog" aria-modal="true" aria-label={`Pick a file of ${label}`} ref={box}>
        <div className="cp-panel__head">
          <div>
            <h2 className="cp-panel__title">Pick this file</h2>
            <p className="cp-panel__sub">{label}</p>
          </div>
          <button type="button" className="rz-iconbtn" aria-label="Close" title="Close" onClick={onClose}><I.X className="rz-icon" aria-hidden /></button>
        </div>
        <div className="cp-panel__body">
          {!error && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Looking for the file.</p>}
          {error && (
            <>
              <p className="cp-note" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>
              {onRetry && <div className="cp-actions"><button type="button" className="rz-btn rz-btn--secondary" onClick={onRetry}>Try again</button></div>}
            </>
          )}
        </div>
      </section>
    </div>
  )
}
