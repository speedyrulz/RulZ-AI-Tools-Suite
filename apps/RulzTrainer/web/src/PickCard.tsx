// "Model card" and "Upload to Hugging Face" in Pick this file (phase 4, release 4d, slice 2). The card is the classic
// dialog's own (`rulztrainer.modelcard`): a form with defaults from the file, a privacy check that lists what it refuses,
// a README preview shown as plain text, and the files it would upload. The upload plans first (what exists, what is
// sent), asks again in a confirm dialog, and then follows the job. A typed token lives in the upload dialog's state only:
// never a store, never browser storage, gone when the dialog closes or the upload is accepted.
import { useEffect, useMemo, useState } from 'react'
import { runPath, sendJson } from './api'
import {
  CardAnswer, CardForm, CardWritten, PrivacyProblem, UPLOAD_LOST, UPLOAD_UNKNOWN, UploadBody, UploadJob, UploadPlan, cardBody, cardProblems, cardUrl, errMsg, formOfCard,
  interpretCardError, keyedError, Keyed, planLines, probeKeyOfUrl, repoLink, repoProblem, settleKind, uploadOutcome, uploadSig
} from './extrasModel'
import { setUploadJob, uploadAttempt, uploadJobOf } from './extrasStore'
import * as I from './icons'
import { toast } from './toast'
import { bytesText } from './testsModel'
import type { Pictures } from './runTypes'
import { Dialog } from './ui'
import { useJson, usePoll } from './useExtras'
import { useRunRoute } from './useRuns'

interface Candidate { key: string; step: number | null; url: string }

function Pics({ id, a, chosen, onToggle }: { id: string; a: CardAnswer; chosen: string[]; onToggle: (key: string) => void }) {
  const [all, setAll] = useState(false)
  const every = useRunRoute<Pictures>(id, '/pictures', all, false)
  const list: Candidate[] = useMemo(() => {
    if (!all) return a.pictures
    const out = new Map<string, Candidate>()
    for (const s of every.data?.probes ?? []) {
      for (const im of s.images) {
        const key = probeKeyOfUrl(im.url)
        if (key && !out.has(key)) out.set(key, { key, step: s.step, url: im.url })
      }
    }
    return [...out.values()]
  }, [all, a.pictures, every.data])
  return (
    <fieldset className="ex-fs" aria-label="Pictures for the card">
      <legend className="tl-h">Pictures</legend>
      <div className="ex-chartbar">
        <span className="cp-hint">{all ? 'Probe pictures of every step.' : a.pictures_at_step ? `Probe pictures of step ${a.step ?? ''}.` : 'This file has no pictures of its own step: every step is shown.'}</span>
        {a.pictures_at_step && <button type="button" className="rz-chip" aria-pressed={all} onClick={() => setAll(!all)}>All steps</button>}
      </div>
      {all && every.error && <p className="cp-err" role="alert">The pictures could not be read: {every.error}</p>}
      {list.length === 0 && <p className="tl-reason">No pictures to choose from.</p>}
      <div className="ex-pics">
        {list.map((p) => (
          <label key={p.key} className="ex-pic" data-on={chosen.includes(p.key) || undefined}>
            <input type="checkbox" className="rz-sr" checked={chosen.includes(p.key)} aria-label={`Picture ${p.key}`} onChange={() => onToggle(p.key)} />
            <img src={p.url} alt="" loading="lazy" />
            <span className="rz-faint rp-small">{p.step != null ? `step ${p.step}` : p.key}</span>
          </label>
        ))}
      </div>
    </fieldset>
  )
}

export function CardSection({ id, file }: { id: string; file: string }) {
  const [open, setOpen] = useState(false)
  // hidden and shown again, the form is as it was left: the card is asked for once (again when the run was still running)
  const [asked, setAsked] = useState(false)
  const got = useJson<CardAnswer>(asked ? cardUrl(id, file) : null)
  const a = got.data
  const [form, setForm] = useState<CardForm | null>(null)
  const [written, setWritten] = useState<CardWritten | null>(null)
  const [writing, setWriting] = useState(false)
  const [problems, setProblems] = useState<{ message: string; list: PrivacyProblem[]; onlyJobName: boolean } | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [replaceAsk, setReplaceAsk] = useState(false)
  const [upload, setUpload] = useState(false)
  const [exists, setExists] = useState(false)
  const [writtenFor, setWrittenFor] = useState<string | null>(null) // the file the card of this session was written for

  useEffect(() => {
    if (!a) return
    setForm(formOfCard(a))
    setExists(a.card.exists)
    setWrittenFor(null)
    setWritten(null)
    setProblems(null)
    setError(null)
  }, [a])
  useEffect(() => { setOpen(false); setAsked(false) }, [file])

  const set = (patch: Partial<CardForm>) => setForm((f) => (f ? { ...f, ...patch } : f))
  const local = form ? cardProblems(form) : []

  const write = async (replace: boolean) => {
    if (!form || !a || writing) return
    setWriting(true)
    setError(null)
    setProblems(null)
    let ask = false
    try {
      const w = await sendJson<CardWritten>('POST', runPath(id, '/card'), cardBody(a.file, form, replace))
      setWritten(w)
      setWrittenFor(a.file)
      setExists(true)
      toast('The model card was written.', 'ok')
    } catch (e) {
      const r = interpretCardError(e)
      if (r.kind === 'privacy') setProblems({ message: r.message, list: r.problems, onlyJobName: r.onlyJobName })
      else if (r.kind === 'exists') { setExists(true); ask = true } // our view was stale: a card is there, so ask before replacing it
      else setError(r.message)
    } finally {
      setWriting(false)
      setReplaceAsk(ask)
    }
  }

  return (
    <section className="ex-card" aria-label="Model card">
      <button type="button" className="rz-btn rz-btn--secondary" aria-expanded={open} onClick={() => { setAsked(!open || (!!a && !a.live)); setOpen(!open) }}><I.FileText className="rz-icon" aria-hidden />{open ? 'Hide the model card' : 'Model card'}</button>
      {open && got.loading && !a && <p className="cp-note"><I.Info className="rz-icon" aria-hidden />Reading the card's starting values.</p>}
      {open && got.error && !a && <p className="cp-err" role="alert">The card could not be prepared: {got.error} <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={got.reload}>Try again</button></p>}
      {open && a && form && (
        <div className="ex-cardform">
          {a.live && <p className="cp-err" role="alert">This run is running now: make its card when it has ended.</p>}
          <p className="cp-hint">Card for {a.file}{a.step != null ? ` (step ${a.step})` : ''}.{exists && writtenFor === a.file ? ' The card was just written for this file.' : ''}</p>
          {exists && writtenFor !== a.file && <p className="tr-warn">A card is already written for this run, and it may be for a different file than this one. Write the card again for this file before you upload.</p>}
          <label className="bc-field"><span>Title</span><input className="rz-input" aria-label="Title" value={form.title} onChange={(e) => set({ title: e.target.value })} /></label>
          <label className="bc-field"><span>File name in the repo</span><input className="rz-input" aria-label="File name in the repo" value={form.repo_file} onChange={(e) => set({ repo_file: e.target.value })} /></label>
          <label className="bc-field"><span>Trigger word</span><input className="rz-input" aria-label="Trigger word" value={form.trigger_word} onChange={(e) => set({ trigger_word: e.target.value })} /></label>
          <label className="bc-field"><span>Description</span><textarea className="rz-input tl-text" rows={3} aria-label="Description" value={form.description} onChange={(e) => set({ description: e.target.value })} /></label>
          <label className="bc-field"><span>Licence</span>
            <select className="rz-select" aria-label="Licence" value={form.license_id} onChange={(e) => set({ license_id: e.target.value })}>
              {a.licenses.map((l) => <option key={l.id} value={l.id}>{l.label}</option>)}
            </select>
          </label>
          {form.license_id === 'other' && (
            <div className="tl-two">
              <label className="bc-field"><span>Licence name</span><input className="rz-input" aria-label="Licence name" value={form.license_name} onChange={(e) => set({ license_name: e.target.value })} /></label>
              <label className="bc-field"><span>Licence link</span><input className="rz-input" aria-label="Licence link" value={form.license_link} onChange={(e) => set({ license_link: e.target.value })} /></label>
            </div>
          )}
          <label className="bc-field"><span>Widget prompt (the example prompt the repo page shows)</span><textarea className="rz-input tl-text" rows={2} aria-label="Widget prompt" value={form.widget_prompt} onChange={(e) => set({ widget_prompt: e.target.value })} /></label>
          <label className="tl-gpu" data-off={a.scores == null || undefined}>
            <input type="checkbox" checked={form.include_scores && a.scores != null} disabled={a.scores == null} aria-label="Include the scores" onChange={(e) => set({ include_scores: e.target.checked })} />
            <span>{a.scores == null ? 'Include the scores (none were recorded at this step)' : 'Include the scores recorded at this step'}</span>
          </label>
          <Pics id={id} a={a} chosen={form.images} onToggle={(k) => set({ images: form.images.includes(k) ? form.images.filter((x) => x !== k) : [...form.images, k] })} />
          {(a.job_name_warning || form.allow_job_name || problems?.onlyJobName) && (
            <label className="tl-gpu">
              <input type="checkbox" checked={form.allow_job_name} aria-label="Allow the job name" onChange={(e) => set({ allow_job_name: e.target.checked })} />
              <span>The job name shows in the card and may be private. Allow it anyway.</span>
            </label>
          )}
          {local.map((p) => <p key={p} className="cp-err" role="alert">{p}</p>)}
          {problems && (
            <div className="cp-err" role="alert">
              <p>{problems.message}</p>
              <ul className="cp-notes">{problems.list.map((p, i) => <li key={i}>{p.level === 'warn' ? 'Warning' : 'Problem'}{p.where ? ` (${p.where})` : ''}: {p.message}</li>)}</ul>
              {problems.onlyJobName && <p>Only the job name was found. Tick "Allow the job name" to go on.</p>}
            </div>
          )}
          {error && <p className="cp-err" role="alert">{error}</p>}
          <div className="cp-actions">
            <button type="button" className="rz-btn rz-btn--primary" disabled={!!local.length || writing || a.live} onClick={() => { if (exists) setReplaceAsk(true); else void write(false) }}>
              <I.Save className="rz-icon" aria-hidden />{writing ? 'Writing...' : 'Write the card'}
            </button>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={!exists || a.live} title={a.live ? 'The run is running now' : exists ? undefined : 'Write the card first'} onClick={() => setUpload(true)}>
              <I.Upload className="rz-icon" aria-hidden />Upload to Hugging Face
            </button>
          </div>
          {written && (
            <div className="ex-written" aria-label="The written card">
              <h4 className="tl-h">Files</h4>
              <ul className="cp-notes">{written.files.map((f) => <li key={f.name}>{f.name} ({bytesText(f.size)}){written.never_uploaded.includes(f.name) ? ' (never uploaded)' : ''}</li>)}</ul>
              <h4 className="tl-h">README</h4>
              <pre className="ex-readme" aria-label="README">{written.readme_body}</pre>
            </div>
          )}
        </div>
      )}
      {replaceAsk && (
        <Dialog title="Replace the card?" desc="A card is already written for this run. Writing again replaces its README and picture copies." onClose={() => { if (!writing) setReplaceAsk(false) }}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={writing} onClick={() => setReplaceAsk(false)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--primary" disabled={writing} onClick={() => { void write(true) }}>{writing ? 'Writing...' : 'Replace the card'}</button>
          </>} />
      )}
      {upload && a && <UploadDialog id={id} savedLogin={a.saved_login} allowJobName={!!form?.allow_job_name} onClose={() => setUpload(false)} />}
    </section>
  )
}

type Phase = 'form' | 'sending' | 'following'

export function UploadDialog({ id, savedLogin, allowJobName, onClose }: { id: string; savedLogin: boolean; allowJobName: boolean; onClose: () => void }) {
  // the token: this state and nothing else. It goes with the dialog.
  const [token, setToken] = useState('')
  const [repo, setRepo] = useState('')
  const [priv, setPriv] = useState(true)
  const [plan, setPlan] = useState<UploadPlan | null>(null)
  const [planning, setPlanning] = useState(false)
  const [planError, setPlanError] = useState<string | null>(null)
  const [ask, setAsk] = useState(false)
  // an upload of this run that was accepted earlier is picked up again (its job id is kept per run; never the token)
  const [jobId, setJobId] = useState<string | null>(() => uploadJobOf(id))
  const [phase, setPhase] = useState<Phase>(() => (uploadJobOf(id) ? 'following' : 'form'))
  const [note, setNote] = useState<Keyed | null>(null)

  const polled = usePoll<{ job: UploadJob }>(jobId ? runPath(id, `/card/upload/jobs/${encodeURIComponent(jobId)}`) : null, (d) => d.job.state !== 'uploading', 1500)
  const job = polled.data?.job ?? null
  const running = phase === 'following' && (!job || job.state === 'uploading') && !polled.stopped
  // only the moment the request is on its way blocks closing: once it is accepted the job goes on without this window
  const sending = phase === 'sending'
  const guard = () => { if (!sending) onClose() }

  const tokenField = !savedLogin
  const repoErr = repo.trim() ? repoProblem(repo) : null
  const can = !!repo.trim() && !repoErr && (savedLogin || token.trim() !== '') && !planning && phase === 'form'

  const reset = () => { setPlan(null); setPlanError(null); setNote(null) }

  const doPlan = async () => {
    setPlanning(true)
    setPlanError(null)
    setPlan(null)
    try {
      const body: Record<string, unknown> = { repo_id: repo.trim(), private: priv, allow_job_name: allowJobName }
      if (tokenField) body.token = token.trim()
      setPlan(await sendJson<UploadPlan>('POST', runPath(id, '/card/upload/plan'), body))
    } catch (e) {
      setPlanError(errMsg(e))
    } finally {
      setPlanning(false)
    }
  }

  const doUpload = async () => {
    if (!plan) return
    setPhase('sending')
    setNote(null)
    const sig = uploadSig(id, plan.repo_id, priv, allowJobName, plan.manifest_hash)
    const key = uploadAttempt.begin(sig)
    const body: UploadBody = { repo_id: plan.repo_id, private: priv, allow_job_name: allowJobName, manifest_hash: plan.manifest_hash, upload_key: key, confirm: true }
    if (tokenField) body.token = token.trim()
    let outcome: Keyed
    let accepted: string | null = null
    try {
      const r = await sendJson<{ job: { id: string }; repeat?: boolean }>('POST', runPath(id, '/card/upload'), body)
      accepted = r.job.id
      outcome = { kind: 'started', message: '', id: accepted }
    } catch (e) {
      outcome = keyedError(e, { lost: UPLOAD_LOST, unknown: UPLOAD_UNKNOWN })
    }
    uploadAttempt.settle(settleKind(outcome.kind))
    setAsk(false)
    if (accepted) {
      setToken('') // the server's thread holds it now
      setUploadJob(id, accepted)
      setJobId(accepted)
      setPhase('following')
    } else {
      if (outcome.kind === 'refused' || outcome.kind === 'error' || outcome.kind === 'unavailable') setPlan(null) // the plan no longer holds: plan again
      setNote(outcome)
      setPhase('form')
    }
  }
  const again = () => { setUploadJob(id, null); setJobId(null); setPlan(null); setNote(null); setPhase('form') }

  const out = job && job.state !== 'uploading' ? uploadOutcome(job) : null
  const link = job ? repoLink(job) : null
  const keyKept = !!plan && uploadAttempt.holds(uploadSig(id, plan.repo_id, priv, allowJobName, plan.manifest_hash))

  return (
    <>
      <Dialog title="Upload to Hugging Face" desc="Sends the card's files to a Hugging Face repo in one commit. Nothing is sent until you confirm." onClose={guard}
        foot={<>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={sending} onClick={guard}>{phase === 'following' ? 'Close' : 'Cancel'}</button>
          {phase === 'following' && !running && <button type="button" className="rz-btn rz-btn--secondary" onClick={again}>Upload again</button>}
          {phase === 'form' && <button type="button" className="rz-btn rz-btn--secondary" disabled={!can} onClick={() => { void doPlan() }}>{planning ? 'Looking...' : 'Plan'}</button>}
          {phase === 'form' && plan && <button type="button" className="rz-btn rz-btn--primary" disabled={planning} onClick={() => setAsk(true)}><I.Upload className="rz-icon" aria-hidden />Upload</button>}
        </>}>
        <div className="ex-upload">
          {phase === 'form' && (
            <>
              <label className="bc-field">
                <span>Repo (user/name)</span>
                <input className="rz-input" aria-label="Repo" spellCheck={false} autoComplete="off" value={repo} onChange={(e) => { setRepo(e.target.value); reset() }} data-autofocus />
              </label>
              {repoErr && <p className="cp-err" role="alert">{repoErr}</p>}
              <label className="tl-gpu">
                <input type="checkbox" checked={priv} aria-label="Private repo" onChange={(e) => { setPriv(e.target.checked); reset() }} />
                <span>Private. Only matters when the repo is new: an existing repo keeps its visibility.</span>
              </label>
              {tokenField ? (
                <label className="bc-field">
                  <span>Hugging Face token (a write token; there is no saved login on this PC)</span>
                  <input className="rz-input" type="password" aria-label="Hugging Face token" autoComplete="off" spellCheck={false} value={token} onChange={(e) => { setToken(e.target.value); reset() }} />
                  <small className="rz-faint">Used for this upload only. It is not saved and goes when this window closes.</small>
                </label>
              ) : <p className="cp-hint">The saved Hugging Face login on this PC is used.</p>}
              {planError && <p className="cp-err" role="alert">{planError}</p>}
              {note && <p className={note.kind === 'unknown' || note.kind === 'lost' || note.kind === 'busy' ? 'bc-note' : 'cp-err'} role="alert">{note.message}</p>}
              {plan && (
                <section className="tl-check" aria-label="The plan">
                  {planLines(plan).map((l) => <p key={l} className="tl-driver">{l}</p>)}
                  <ul className="cp-notes">{plan.files.map((f) => <li key={f.name}>{f.name} ({bytesText(f.size)})</li>)}</ul>
                  {plan.public_warning && <p className="tr-warn" role="alert">This repo is public: anyone can see these files.</p>}
                  {keyKept && <p className="cp-hint">An earlier press of Upload is waiting for its answer. Pressing it again repeats it safely.</p>}
                </section>
              )}
            </>
          )}
          {phase === 'sending' && <p className="cp-note" role="status"><I.Info className="rz-icon" aria-hidden />Sending the upload. Wait for the answer: this window stays open until it comes.</p>}
          {phase === 'following' && (
            <section className="tl-check" aria-label="Upload">
              <span className="rz-sr" role="status">{out ? 'The upload has ended' : 'Uploading'}</span>
              {(!job || job.state === 'uploading') && (
                <>
                  <p className="tl-count"><b>Uploading to {job?.repo_id ?? plan?.repo_id ?? repo}.</b></p>
                  <p className="cp-hint">You can close this window: the upload goes on. Open Upload to Hugging Face again to see how it ended.</p>
                  <div className="rz-progress" role="progressbar" aria-label="Uploading"><div className="rz-progress__fill rz-progress__fill--busy" style={{ width: '100%' }} /></div>
                </>
              )}
              {polled.error && <p className="cp-err" role="alert">{polled.error} {polled.stopped ? 'The upload may still be running or may have finished: check the repo before trying again.' : ''}</p>}
              {out && <p className={out.tone === 'ok' ? 'tl-count' : out.tone === 'warn' ? 'tr-warn' : 'cp-err'} role="alert">{out.text}</p>}
              {link && <p><a href={link} target="_blank" rel="noopener noreferrer">Open the repo on Hugging Face</a></p>}
            </section>
          )}
        </div>
      </Dialog>
      {ask && plan && (
        <Dialog title="Upload these files?" desc={`${plan.files.length} file${plan.files.length === 1 ? '' : 's'} to ${plan.repo_id}.`} onClose={() => { if (phase !== 'sending') setAsk(false) }}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={phase === 'sending'} onClick={() => setAsk(false)}>Cancel</button>
            <button type="button" className="rz-btn rz-btn--primary" disabled={phase === 'sending'} onClick={() => { void doUpload() }}>{phase === 'sending' ? 'Sending...' : 'Upload'}</button>
          </>}>
          {planLines(plan).map((l) => <p key={l} className="tl-driver">{l}</p>)}
          <ul className="cp-notes">{plan.files.map((f) => <li key={f.name}>{f.name} ({bytesText(f.size)})</li>)}</ul>
          {plan.public_warning && <p className="tr-warn">This repo is public: anyone can see these files.</p>}
          <p className="cp-hint">The upload happens once and is never retried by the page. If it fails, nothing is sent again until you press Upload.</p>
        </Dialog>
      )}
    </>
  )
}
