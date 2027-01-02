// The Test LoRAs panel of the Compare page (phase 4, release 4c): a side panel (a full-screen sheet on a phone) to set up
// a test of the compared runs' files, check it live, and start it. Defaults fill everything, so Test LoRAs, Start is the
// whole path. Earlier tests are listed at the bottom. docs/new-ui-contract.md, "Phase 4, release 4c: Test LoRAs".
import { useEffect, useId, useMemo, useRef, useState, useSyncExternalStore } from 'react'
import { ApiError, getJson } from './api'
import { DASH_SVG, slotLook } from './compareModel'
import { driveSnap, pickUpDriveStarts, pressDriveStart, startRunning, subscribeDrive, watchDriveStarts } from './driveTestStore'
import { DriveStartCards } from './DriveTestStarts'
import * as I from './icons'
import { BrowseButton } from './PathBrowse'
import { HandNote, IntruderPanel } from './IntruderPanel'
import { FILLED, HAND_READ_FAILED, HAND_TARGET_CHANGED, Handoff, PC_FIRST, applyHandoff } from './intruderModel'
import { navigate } from './nav'
import { StateBadge } from './TestParts'
import { formFits, pressStart, saveForm, savedForm, startSnap, subscribeStart } from './testStore'
import {
  Group, KINDS, Kind, MAX_COMPANIONS, addCompanion, removeCompanion, setCompanion, OptFile, OptOther, PanelState, PC, TestOptions, TargetRow,
  addExtra, addFile, addPrompt, addSoup, carryTyped, draftOf, draftSig, driverLines, fileText, groupsOf, initialState, restoreState,
  DRIVE_GROUP, driveOptionText, driveReason, hasDrivePick, isDriveKey,
  removePrompt, removeRow, removeSoup, setExtraFiles, setField, setFile, setPrompt, testHref, toggleBase, toggleDevice, toggleTick, whenText, whereLabel
} from './testsModel'
import { useCheck, useTestOptions, useTestsList } from './useTests'
import { useModal } from './ui'

export interface PanelRun {
  id: string
  name: string
  slot: number
}

const msg = (e: unknown): string => (e instanceof ApiError ? e.message : e instanceof Error ? e.message : 'The request failed')

export function Swatch({ slot }: { slot: number | null }) {
  if (slot == null) return <span className="tl-swatch" aria-hidden />
  const look = slotLook(slot)
  return (
    <svg className="cp-line" width="28" height="8" aria-hidden>
      <line x1="0" y1="4" x2="28" y2="4" stroke={look.token} strokeWidth="2" strokeDasharray={DASH_SVG[look.index]} />
    </svg>
  )
}

function pickLabel(groups: Group[], group: string, key: string): string {
  const g = groups.find((x) => x.id === group)
  const f = g?.files.find((x) => x.key === key)
  return `${g?.label ?? group}${f ? ` · ${f.label}` : ''}`
}

export function TestLorasPanel({ runs, step, search, onClose }: { runs: PanelRun[]; step: number; search: string; onClose: () => void }) {
  // the runs and the slider step the panel was opened for: the files are asked for at this step, and the form kept from an earlier opening is used only for the same ones
  const ids = useMemo(() => runs.map((r) => r.id), [runs])
  const [openStep] = useState(step)
  const [target, setTarget] = useState<string>(() => { const f = savedForm(); return formFits(f, ids, openStep) ? f.target : PC })
  const [targets, setTargets] = useState<TargetRow[]>([{ id: PC, label: 'This PC' }])
  const steps = useMemo(() => Object.fromEntries(runs.map((r) => [r.id, openStep])), [runs, openStep])
  const slots = useMemo(() => Object.fromEntries(runs.map((r) => [r.id, r.slot])), [runs])
  const opts = useTestOptions(ids, steps, target)
  const data: TestOptions | null = opts.data
  const [st, setSt] = useState<PanelState | null>(null)
  const startNow = useSyncExternalStore(subscribeStart, startSnap)
  const fetches = useSyncExternalStore(subscribeDrive, driveSnap)
  // closing is refused while a Start is on its way: its answer decides where the page goes next. A start that fetches
  // from Google Drive is a job then, followed outside the panel, which can be closed
  const onItsWay = () => startSnap().inflight || driveSnap().pressing
  const box = useRef<HTMLElement>(null)
  const closeGuard = () => { if (!onItsWay()) onClose() }
  useModal(box, closeGuard)
  const go = useRef({ search, onClose })
  go.current = { search, onClose }
  useEffect(() => {
    const unwatch = watchDriveStarts((j) => {
      navigate(testHref(j.instance, j.test_id ?? '', go.current.search))
      go.current.onClose()
    })
    void pickUpDriveStarts()
    return unwatch
  }, [])

  // an intruder reduction's hand-off is applied once, to the answer of the options read it asked for (so its new files are
  // listed): it is marked when that read starts (opts.reload() returns nothing; `loading` turns true), applied to the
  // first answer after it, and dropped with a note when that read fails or Run on changed meanwhile. Never applied later.
  const handoff = useRef<{ h: Handoff; target: string; asked: boolean } | null>(null)
  const [handNote, setHandNote] = useState<HandNote | null>(null)
  const onHandoff = (h: Handoff) => {
    if (target !== PC) { setHandNote({ text: PC_FIRST, tone: 'warn' }); return }
    handoff.current = { h, target, asked: false }
    setHandNote(null)
    opts.reload()
  }
  useEffect(() => {
    if (opts.loading && handoff.current) handoff.current.asked = true
  }, [opts.loading])
  useEffect(() => {
    const p = handoff.current
    if (!opts.error || !p?.asked) return
    handoff.current = null
    setHandNote({ text: `${HAND_READ_FAILED} ${opts.error}`, tone: 'warn' })
  }, [opts.error])

  // the options the kept form was filled in from: they tell what was typed from what was only offered
  const filledFrom = useRef<TestOptions | null>(null)
  useEffect(() => {
    if (!data) { setSt(null); return }
    const f = savedForm()
    let next = initialState(data)
    if (formFits(f, ids, openStep)) next = f.state.target === data.target ? restoreState(f.state, data) : carryTyped(f.state, filledFrom.current, next)
    filledFrom.current = data
    const p = handoff.current
    if (p?.asked) {
      handoff.current = null
      const r = p.target === data.target ? applyHandoff(next, data, p.h) : { refusal: HAND_TARGET_CHANGED }
      if ('state' in r) next = r.state
      setHandNote('state' in r ? { text: FILLED, tone: 'ok' } : { text: r.refusal, tone: 'warn' })
    }
    setSt(next)
    if (data.targets.length) setTargets(data.targets)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [data])

  const ready = !!data && !!st && st.target === data.target
  useEffect(() => {
    if (ready && st) saveForm({ ids: ids.join(','), step: openStep, target: st.target, state: st })
  }, [ready, st, ids, openStep])
  const groups = useMemo(() => (data && st ? groupsOf(data, st, slots) : []), [data, st, slots])
  const built = useMemo(() => (ready && st ? draftOf(st) : null), [ready, st])
  const check = useCheck(built && !built.problems.length ? built.draft : null)
  const sig = built ? draftSig(built.draft) : null
  const pressing = useRef(false)
  const earlier = useTestsList(40)
  const uid = useId()
  const [presetPick, setPresetPick] = useState('')

  const update = (f: (s: PanelState) => PanelState) => setSt((s) => (s ? f(s) : s))
  const answer = check.answer && check.sig === sig ? check.answer : null
  const starting = startNow.inflight || fetches.pressing
  const note = [fetches.note, startNow.note].find((n) => !!n && n.sig === sig) ?? null
  const fromDrive = !!built && hasDrivePick(built.draft)
  // one start at a time fetches from Google Drive onto an instance
  const driveBusy = fromDrive && fetches.starts.some((s) => !s.gone && s.job.instance === target && startRunning(s.job))
  const whyOff = built?.problems[0] ?? (check.error ? `The check failed: ${check.error}` : answer?.refusal)
  const canStart = ready && !!built && !built.problems.length && !!answer?.ok && !check.busy && !starting && !driveBusy

  const start = async () => {
    if (!built || !canStart || pressing.current) return
    pressing.current = true
    try {
      if (fromDrive) {
        await pressDriveStart(built.draft, sig ?? '')
        return
      }
      const r = await pressStart(built.draft, sig ?? '', search)
      if (r.moved) onClose()
    } finally {
      pressing.current = false
    }
  }

  const addOther = (key: string) => {
    if (!data || !st) return
    const o: OptOther | undefined = data.others.find((x) => x.key === key)
    if (!o) return
    const base: Group = { id: o.key, label: o.label, slot: null, ok: !o.reason, reason: o.reason, files: o.files ?? [], extra: true, job: o.job }
    if (o.files) {
      update((s) => addExtra(s, base))
      return
    }
    // an instance's job: its files are asked for now. The answer belongs to the target it was asked for: after a switch it is dropped.
    const asked = data.target
    const own = (f: (s: PanelState) => PanelState) => update((s) => (s.target === asked ? f(s) : s))
    own((s) => ({ ...s, extras: s.extras.some((e) => e.id === o.key) ? s.extras : [...s.extras, { ...base, loading: true }] }))
    getJson<{ files: OptFile[]; reason: string | null }>(`/api/v1/tests/options/files?target=${encodeURIComponent(asked)}&job=${encodeURIComponent(o.job ?? '')}`)
      .then((r) => own((s) => setExtraFiles(s, o.key, r.files, r.reason)))
      .catch((e: unknown) => own((s) => setExtraFiles(s, o.key, [], msg(e))))
  }

  const pickReasons = new Map((answer?.picks ?? []).map((p) => [p.key, p.reason]))
  const pickNotes = new Map((answer?.picks ?? []).map((p) => [p.key, p.note]))
  const drive = data?.drive
  const firstKey = st?.rows[0]?.key
  const usedOthers = new Set((st?.extras ?? []).map((e) => e.id))
  const otherChoices = (data?.others ?? []).filter((o) => !usedOthers.has(o.key))
  const onInstance = target !== PC

  return (
    <div className="rz-overlay cp-overlay" onMouseDown={(e) => { if (e.target === e.currentTarget) closeGuard() }}>
      <section className="cp-panel tl-panel" role="dialog" aria-modal="true" aria-label="Test LoRAs" ref={box}>
        <div className="cp-panel__head">
          <div>
            <h2 className="cp-panel__title">Test LoRAs</h2>
            <p className="cp-panel__sub">Render the same prompts and seeds with each file at several strengths, and score them.</p>
          </div>
          <button type="button" className="rz-iconbtn" aria-label="Close" disabled={starting} title={starting ? 'Starting the test' : undefined} onClick={closeGuard}><I.X className="rz-icon" aria-hidden /></button>
        </div>

        <div className="cp-panel__body tl-body">
          <label className="bc-field">
            <span>Run on</span>
            <select className="rz-select" aria-label="Run on" value={target} disabled={starting} onChange={(e) => setTarget(e.target.value)}>
              {targets.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
            </select>
          </label>
          <p className="cp-hint tl-step">Files at step {openStep.toLocaleString('en-US')}, the Compare slider when this panel was opened.</p>

          {opts.loading && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Looking at the files of {whereLabel(target)}.</p>}
          {opts.error && <p className="cp-err" role="alert">The options could not be read: {opts.error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={opts.reload}>Try again</button></p>}
          {data?.contact && !data.contact.ok && <p className="cp-err" role="alert">{data.contact.error}</p>}

          {ready && st && data && (
            <>
              <section className="tl-sec" aria-label="Files">
                <h3 className="tl-h">Files</h3>
                {groups.filter((g) => g.id !== DRIVE_GROUP).map((g) => {
                  const rows = st.rows.filter((r) => r.group === g.id)
                  const more = g.files.some((f) => !f.unavailable && !st.rows.some((r) => r.key === f.key))
                  return (
                    <div key={g.id} className="tl-group" data-off={!g.ok || undefined}>
                      <div className="tl-group__h"><Swatch slot={g.slot} /><b title={g.label}>{g.label}</b></div>
                      {!g.ok && !g.loading && <p className="tl-reason">{g.reason ?? 'No files to test.'}</p>}
                      {g.loading && <p className="tl-reason">Looking for the files.</p>}
                      {g.ok && rows.map((r) => (
                        <div key={r.uid} className="tl-pick">
                          <div className="tl-pick__row">
                            <select className="rz-select" aria-label={`File of ${g.label}`} value={r.key} onChange={(e) => update((s) => setFile(s, r.uid, e.target.value))}>
                              {g.files.map((f) => (
                                <option key={f.key} value={f.key} disabled={!!f.unavailable || (f.key !== r.key && st.rows.some((x) => x.key === f.key))}>{fileText(f)}</option>
                              ))}
                            </select>
                            <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove this file of ${g.label}`} title="Remove" onClick={() => update((s) => removeRow(s, r.uid))}><I.X className="rz-icon" aria-hidden /></button>
                          </div>
                          {r.key === firstKey && <span className="tl-drives"><I.Check className="rz-icon" aria-hidden />Drives the render: its model, render settings and references are used for every picture</span>}
                          {pickReasons.get(r.key) && <p className="tl-reason" role="note">{pickReasons.get(r.key)}</p>}
                        </div>
                      ))}
                      {g.ok && (
                        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={!more} title={more ? undefined : 'Every file of this run is in the test'} onClick={() => update((s) => addFile(s, g))}>
                          <I.Plus className="rz-icon" aria-hidden />{rows.length ? 'Add another file' : 'Add a file'}
                        </button>
                      )}
                    </div>
                  )
                })}
                {drive && (drive.loras.length > 0 || drive.error) && (() => {
                  const g = groups.find((x) => x.id === DRIVE_GROUP)
                  const rows = st.rows.filter((r) => isDriveKey(r.key))
                  const usable = drive.loras.filter((l) => !driveReason(l, drive))
                  const more = usable.some((l) => !st.rows.some((r) => r.key === l.key))
                  const off = drive.loras.filter((l) => !!driveReason(l, drive))
                  return (
                    <div className="tl-group" data-off={!!drive.error || undefined} data-drive="">
                      <div className="tl-group__h"><Swatch slot={null} /><b>Google Drive</b></div>
                      {drive.error && <p className="cp-err" role="alert">{drive.error}</p>}
                      {rows.map((r) => {
                        const lora = drive.loras.find((l) => l.key === r.key)
                        const why = pickReasons.get(r.key) || (lora ? driveReason(lora, drive) : null)
                        const hint = pickNotes.get(r.key) || lora?.note
                        return (
                          <div key={r.uid} className="tl-pick">
                            <div className="tl-pick__row">
                              <select className="rz-select" aria-label="LoRA from Google Drive" value={r.key} onChange={(e) => update((s) => setFile(s, r.uid, e.target.value))}>
                                {drive.loras.map((l) => (
                                  <option key={l.key} value={l.key} disabled={!!driveReason(l, drive) || (l.key !== r.key && st.rows.some((x) => x.key === l.key))}>{driveOptionText(l, drive)}</option>
                                ))}
                              </select>
                              <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove ${lora?.label ?? 'this LoRA'} of Google Drive`} title="Remove" onClick={() => update((s) => removeRow(s, r.uid))}><I.X className="rz-icon" aria-hidden /></button>
                            </div>
                            {r.key === firstKey && <span className="tl-drives"><I.Check className="rz-icon" aria-hidden />Drives the render: its model, render settings and references are used for every picture</span>}
                            {why && <p className="tl-reason" role="note">{why}</p>}
                            {hint && <p className="tl-reason" role="note">{hint}</p>}
                          </div>
                        )
                      })}
                      {g && (
                        <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={!more} onClick={() => update((s) => addFile(s, g))}>
                          <I.Plus className="rz-icon" aria-hidden />{rows.length ? 'Add another LoRA from Google Drive' : 'Add a LoRA from Google Drive'}
                        </button>
                      )}
                      {g && !more && !drive.error && <p className="tl-reason">{usable.length ? 'Every LoRA of Google Drive that can be tested is in the test.' : 'None of these can be tested on this instance.'}</p>}
                      {off.length > 0 && !drive.error && (
                        <ul className="tl-list" aria-label="LoRAs of Google Drive that cannot be tested">
                          {off.map((l) => <li key={l.key} className="tl-reason">{l.label}: {driveReason(l, drive)}</li>)}
                        </ul>
                      )}
                    </div>
                  )
                })()}
                {drive?.note && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />{drive.note}</p>}
                <label className="bc-field">
                  <span>{onInstance ? 'Add a file from this instance' : 'Add a file from another run'}</span>
                  <select className="rz-select" aria-label={onInstance ? 'Add a file from this instance' : 'Add a file from another run'} value="" disabled={!otherChoices.length} onChange={(e) => { if (e.target.value) addOther(e.target.value) }}>
                    <option value="">{otherChoices.length ? 'Choose a run' : 'None left'}</option>
                    {otherChoices.map((o) => <option key={o.key} value={o.key} disabled={!!o.reason}>{o.label}{o.reason ? ` (${o.reason})` : o.running ? ' (running)' : ''}</option>)}
                  </select>
                </label>
              </section>

              <section className="tl-sec" aria-label="Prompts">
                <h3 className="tl-h">Prompts</h3>
                {st.prompts.length === 0 && <p className="tl-reason">Add at least one prompt.</p>}
                {st.prompts.map((p, i) => (
                  <div key={p.uid} className="tl-prompt">
                    <div className="tl-prompt__row">
                      <span className="rz-faint rp-small">Prompt {i + 1}</span>
                      <select className="rz-select tl-kind" aria-label={`Kind of prompt ${i + 1}`} value={p.kind} onChange={(e) => update((s) => setPrompt(s, p.uid, { kind: e.target.value as Kind }))}>
                        {KINDS.map((k) => <option key={k} value={k}>{k}</option>)}
                      </select>
                      <span className="grow" />
                      <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove prompt ${i + 1}`} title="Remove" onClick={() => update((s) => removePrompt(s, p.uid))}><I.X className="rz-icon" aria-hidden /></button>
                    </div>
                    <textarea className="rz-input tl-text" aria-label={`Text of prompt ${i + 1}`} rows={3} value={p.text} onChange={(e) => update((s) => setPrompt(s, p.uid, { text: e.target.value }))} />
                  </div>
                ))}
                <div className="tl-addrow">
                  <select className="rz-select" aria-label="Add a preset prompt" value={presetPick} onChange={(e) => {
                    const p = data.presets.find((x) => x.key === e.target.value)
                    setPresetPick('')
                    if (p) update((s) => addPrompt(s, p.text, (KINDS as string[]).includes(p.kind) ? (p.kind as Kind) : 'both'))
                  }}>
                    <option value="">Add a preset</option>
                    {data.presets.map((p) => <option key={p.key} value={p.key}>{p.label}</option>)}
                  </select>
                  <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={() => update((s) => addPrompt(s, '', 'both'))}><I.Plus className="rz-icon" aria-hidden />Type a prompt</button>
                </div>
              </section>

              <section className="tl-sec tl-two" aria-label="Seeds and strengths">
                <label className="bc-field">
                  <span>Seeds</span>
                  <input className="rz-input" value={st.seeds} aria-label="Seeds" aria-invalid={!!built?.wrong.seeds || undefined} aria-describedby={`${uid}-sep${built?.wrong.seeds ? ` ${uid}-seeds` : ''}`} onChange={(e) => update((s) => setField(s, 'seeds', e.target.value))} />
                  {built?.wrong.seeds && <span id={`${uid}-seeds`} className="cp-err" role="alert">{built.wrong.seeds}</span>}
                </label>
                <label className="bc-field">
                  <span>Strengths</span>
                  <input className="rz-input" value={st.strengths} aria-label="Strengths" aria-invalid={!!built?.wrong.strengths || undefined} aria-describedby={`${uid}-sep${built?.wrong.strengths ? ` ${uid}-strengths` : ''}`} onChange={(e) => update((s) => setField(s, 'strengths', e.target.value))} />
                  {built?.wrong.strengths && <span id={`${uid}-strengths`} className="cp-err" role="alert">{built.wrong.strengths}</span>}
                </label>
                <p className="cp-hint tl-wide" id={`${uid}-sep`}>Separate the numbers with commas, semicolons or spaces.</p>
                <label className="tl-gpu tl-base tl-wide">
                  <input type="checkbox" checked={st.base} onChange={() => update(toggleBase)} />
                  <span>Also render without the LoRA</span>
                </label>
                <p className="cp-hint tl-wide">Adds one shared column with no LoRA (strength 0), one more picture per prompt and seed. Framing, softness and the suggestion are judged against it. Files under Also load are on in this column too.</p>
                {built?.problems.filter((p) => p !== built.wrong.seeds && p !== built.wrong.strengths).map((p) => <p key={p} className="cp-err tl-wide" role="alert">{p}</p>)}
              </section>

              <section className="tl-sec" aria-label="Also load">
                <h3 className="tl-h">Also load (optional)</h3>
                <p className="cp-hint">Up to {MAX_COMPANIONS} other LoRAs, each at a fixed strength, on in every picture of the test: a detail or style LoRA you will use together with yours.</p>
                {onInstance && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Also load works on this PC only for now.</p>}
                {st.companions.map((c, i) => (
                  <div key={c.uid} className="tl-group">
                    <div className="tl-group__h">
                      <b>Extra LoRA {i + 1}</b>
                      <span className="grow" />
                      <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove extra LoRA ${i + 1}`} title="Remove" onClick={() => update((s) => removeCompanion(s, c.uid))}><I.X className="rz-icon" aria-hidden /></button>
                    </div>
                    <div className="pb">
                      <input className="rz-input" aria-label={`File of extra LoRA ${i + 1}`} placeholder="A .safetensors file" value={c.path} onChange={(e) => update((s) => setCompanion(s, c.uid, { path: e.target.value }))} />
                      <BrowseButton kind="file" label={`extra LoRA ${i + 1}`} value={c.path} onPick={(v) => update((s) => setCompanion(s, c.uid, { path: v }))} />
                    </div>
                    <p className="cp-hint">The file: type its path or browse for it.</p>
                    <label className="bc-field">
                      <span>Strength</span>
                      <input className="rz-input" type="number" min={0} max={2} step={0.05} aria-label={`Strength of extra LoRA ${i + 1}`} value={c.strength} onChange={(e) => update((s) => setCompanion(s, c.uid, { strength: e.target.value }))} />
                    </label>
                    <p className="cp-hint">From 0 to 2; 1.0 is the file as it was trained.</p>
                  </div>
                ))}
                <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={st.companions.length >= MAX_COMPANIONS} onClick={() => update(addCompanion)}><I.Plus className="rz-icon" aria-hidden />Add an extra LoRA</button>
              </section>

              <details className="tl-sec tl-soups">
                <summary>Soups{st.soups.length ? ` (${st.soups.length})` : ''}</summary>
                <p className="cp-hint">A soup mixes two or more of the picked files into one LoRA, tested like a file.</p>
                {st.soups.map((x, i) => (
                  <div key={i} className="tl-soup">
                    <span>Soup {i + 1}: {x.map((u) => { const r = st.rows.find((y) => y.uid === u); return r ? pickLabel(groups, r.group, r.key) : '?' }).join(' + ')}</span>
                    <button type="button" className="rz-iconbtn rz-iconbtn--sm" aria-label={`Remove soup ${i + 1}`} title="Remove" onClick={() => update((s) => removeSoup(s, i))}><I.X className="rz-icon" aria-hidden /></button>
                  </div>
                ))}
                {st.rows.length >= 2 ? (
                  <div className="tl-soupadd">
                    {st.rows.map((r) => (
                      <label key={r.uid} className="tl-gpu">
                        <input type="checkbox" aria-label={`Mix ${pickLabel(groups, r.group, r.key)}`} checked={st.ticks.includes(r.uid)} onChange={() => update((s) => toggleTick(s, r.uid))} />
                        <span>{pickLabel(groups, r.group, r.key)}</span>
                      </label>
                    ))}
                    <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={st.ticks.length < 2} onClick={() => update((s) => addSoup(s))}>
                      <I.Plus className="rz-icon" aria-hidden />Add a soup
                    </button>
                  </div>
                ) : <p className="tl-reason">Pick two or more files to mix a soup.</p>}
              </details>

              <section className="tl-sec" aria-label="GPUs">
                <h3 className="tl-h">GPUs</h3>
                {data.gpus.length === 0 && <p className="tl-reason">No GPU was found.</p>}
                {data.gpus.map((g) => (
                  <label key={g.id} className="tl-gpu" data-off={!!g.busy || undefined}>
                    <input type="checkbox" checked={st.devices.includes(g.id)} disabled={!!g.busy} onChange={() => update((s) => toggleDevice(s, g.id))} />
                    <span>{g.label}{g.busy ? ` (busy: ${g.busy})` : ''}</span>
                  </label>
                ))}
              </section>

              <label className="bc-field">
                <span>Name</span>
                <input className="rz-input" aria-label="Name" value={st.name} onChange={(e) => update((s) => setField(s, 'name', e.target.value))} />
              </label>

              <section className="tl-check" aria-label="Check" aria-live="polite">
                {check.busy && !answer && !built?.problems.length && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Checking.</p>}
                {check.error && (
                  <p className="cp-err" role="alert">The check failed: {check.error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={check.retry}>Try again</button></p>
                )}
                {answer && (
                  <>
                    <p className="tl-count"><b>{answer.estimate || `${answer.pictures} picture${answer.pictures === 1 ? '' : 's'}`}</b></p>
                    {driverLines(answer.driver).map((l, i) => <p key={i} className="cp-hint tl-driver">{l}</p>)}
                  </>
                )}
              </section>
            </>
          )}

          <IntruderPanel target={target} preferKeys={st ? st.rows.map((r) => r.key) : []} note={handNote} onHandoff={onHandoff} />

          <section className="tl-sec tl-earlier" aria-label="Earlier tests">
            <h3 className="tl-h">Earlier tests</h3>
            {earlier.error && !earlier.tests.length && <p className="cp-err" role="alert">The tests could not be listed: {earlier.error}</p>}
            {earlier.loaded && !earlier.error && earlier.tests.length === 0 && <p className="tl-reason">No tests yet.</p>}
            <ul className="tl-list">
              {earlier.tests.map((t) => {
                const where = t.where
                return (
                  <li key={`${where}/${t.id}`}>
                    <a className="tl-test" href={testHref(where, t.id, search)} onClick={(e) => { if (e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey) { e.preventDefault(); if (onItsWay()) return; navigate(testHref(where, t.id, search)); onClose() } }}>
                      <span className="tl-test__name">{t.name}</span>
                      <StateBadge state={t.state} text={t.state_text} />
                      <span className="rz-faint rp-small">{whereLabel(where)}{t.created ? ` · ${whenText(t.created)}` : ''}</span>
                    </a>
                  </li>
                )
              })}
            </ul>
          </section>
        </div>

        <div className="tl-foot">
          <DriveStartCards starts={fetches.starts} search={search} onGo={onClose} />
          {note && (
            <p className={note.tone === 'error' ? 'cp-err' : 'bc-note'} role="alert">
              {note.text}
              {note.link && <> <a href={testHref(note.link.where, note.link.id, search)} onClick={(e) => { if (e.button === 0 && !e.ctrlKey && !e.metaKey && !e.shiftKey) { e.preventDefault(); navigate(testHref(note.link!.where, note.link!.id, search)); onClose() } }}>Look at test {note.link.id}</a></>}
            </p>
          )}
          {starting && <p className="bc-note" role="status">Starting the test. Wait for the answer: this panel stays open until it comes.</p>}
          {driveBusy && <p className="bc-note" role="status">A test is already on its way to this instance: wait until it has started, or cancel it.</p>}
          {/* why Start is off, beside it: the list above scrolls out of sight */}
          {whyOff && <p className="cp-err" id="tl-why" role={answer?.refusal ? 'alert' : undefined}>{whyOff}</p>}
          <button type="button" className="rz-btn rz-btn--primary" disabled={!canStart} aria-describedby={whyOff ? 'tl-why' : undefined} onClick={() => { void start() }}>
            <I.Play className="rz-icon" aria-hidden />{starting ? 'Starting...' : 'Start'}
          </button>
        </div>
      </section>
    </div>
  )
}
