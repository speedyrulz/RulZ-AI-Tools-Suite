// The GPUs place (phase 6, plan section 3.5): this PC's GPUs, memory and disk; your vast.ai instances; renting; spend;
// the Fleet's automation. Parts that need vast.ai show only on a PC (a vast.ai instance has none of these routes).
import { useEffect, useState } from 'react'
import * as I from './icons'
import { useSnapshot } from './store'
import { useGpus as useLiveGpus, useRunStatus } from './useRuns'
import { oneDecimal } from './format'
import { gpuBarModel } from './GpuBar'
import { diskLines, errorText, hoursText, perHour, usd } from './gpusModel'
import type { AccountAnswer } from './gpusModel'
import { AppLink } from './components'
import { SETTINGS_HREF } from './route'
import { InstancesPanel } from './GpusInstances'
import { IntentsBar, RentPanel } from './GpusRent'
import { AutomationPanel, SpendPanel } from './GpusMore'
import { SaladPanel } from './SaladPanel'
import { useSaladOn } from './useSalad'
import { refreshAccount, useAccount, useCreditTopic } from './useGpus'
import type { Route } from './useGpus'
import { toast } from './toast'
import { useKept } from './kept'

type Tab = 'instances' | 'rent' | 'spend' | 'auto'
const TABS: { id: Tab; label: string }[] = [
  { id: 'instances', label: 'Your instances' },
  { id: 'rent', label: 'Rent' },
  { id: 'spend', label: 'Spend' },
  { id: 'auto', label: 'Automation' }
]

function SecondGpu({ id }: { id: string }) {
  const st = useRunStatus(id)
  const note = st.data?.notes?.second_gpu
  if (!note) return null
  return (
    <p className="gp-second" title={[note.title, note.value, note.detail, note.sub].filter(Boolean).join(' · ')}>
      <span className={`rz-dot ${note.dot}`.trim()} aria-hidden />
      <b>{note.title}</b>
      <span className="rz-muted">{[note.value, note.detail].filter(Boolean).join(' · ')}</span>
    </p>
  )
}

/**
 * This PC (or this instance, on one): the disk, a model download and the second-GPU job. Each GPU's memory and load and
 * the PC's memory are in the left rail on every page (Rail.tsx; a bar under the top bar on a phone), so they are not repeated here.
 */
export function ThisPc() {
  const snap = useSnapshot()
  const gpus = useLiveGpus(true)
  const disks = diskLines(snap.state?.machine?.rows)
  const run = snap.state?.run
  const here = snap.state?.instance ? 'This vast.ai instance' : 'This PC'
  const secondGpu = run?.state === 'running' && run.id
  return (
    <section className="rp-card gp-sec gp-pc" aria-label={here}>
      <div className="rp-card__h"><I.Pc className="rz-icon" aria-hidden /><h2>{here}</h2></div>
      {!gpus && <p className="gp-small rz-muted">Reading the GPUs.</p>}
      {gpus && gpuBarModel(gpus).empty && <p className="gp-small rz-muted">No GPU was found.</p>}
      {gpus && !gpuBarModel(gpus).empty && <p className="gp-small rz-muted">The GPUs and memory are in the left rail (under the top bar on a phone).</p>}
      {secondGpu && <SecondGpu id={run.id as string} />}
      <div className="gp-pcrow">
        {disks.map((d) => (
          <span key={d.label} className="gp-small gp-disk" title={d.text}>
            <span className="rz-faint">Disk ({d.label})</span> {d.text}
            <span className="rz-progress gp-disk__bar" role="progressbar" aria-label={`${d.label} used`} aria-valuenow={Math.round(d.usedFrac * 100)}><span className="rz-progress__fill" style={{ width: `${Math.round(d.usedFrac * 100)}%` }} /></span>
          </span>
        ))}
        {bucketNote(gpus?.bucket_download)}
      </div>
    </section>
  )
}

function bucketNote(b: { state: string; gb?: number | null } | null | undefined) {
  if (!b) return null
  return <span className="gp-small rz-muted">A model download is {b.state}{b.gb ? ` (${oneDecimal(b.gb)} GB)` : ''}.</span>
}

function AccountBar({ acct }: { acct: Route<AccountAnswer> }) {
  const credit = useCreditTopic(true)
  const a = acct.data
  const live = credit?.available ? credit : null
  const dollars = live?.dollars ?? a?.credit ?? null
  const hours = live?.hours_left ?? a?.hours_left ?? null
  const perH = live?.per_hour ?? a?.burn?.per_hour ?? null
  const [busy, setBusy] = useState(false)
  if (!a) return null
  return (
    <div className="gp-acct" role="status" aria-label="vast.ai account">
      <I.Cloud className="rz-icon" aria-hidden />
      <span><b>{usd(dollars)}</b> <span className="rz-muted">credit</span></span>
      {hours != null && <span className="rz-muted">lasts about {hoursText(hours)}</span>}
      {perH != null && <span className="rz-muted">billing {perHour(perH)}</span>}
      {(live?.error || a.error) && <span className="gp-bad gp-small">{live?.error || a.error}</span>}
      <span className="grow" />
      <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => {
        setBusy(true)
        refreshAccount().then(() => acct.reload(), (e: unknown) => toast(errorText(e), 'error')).finally(() => setBusy(false))
      }}><I.RotateCcw className="rz-icon" aria-hidden />Read the account</button>
    </div>
  )
}

export function GpusPage() {
  const snap = useSnapshot()
  const onInstance = !!snap.state?.instance
  const acct = useAccount(!onInstance)
  const [tab, setTab] = useKept<Tab>('gpus:tab', 'instances')
  const salad = useSaladOn()
  const [cloud, setCloud] = useKept<'vast' | 'salad'>('gpus:cloud', 'vast')
  const onSalad = salad && cloud === 'salad'
  useEffect(() => {
    document.title = 'GPUs - RulZ AI Trainer'
  }, [])
  const a = acct.data
  const local = a?.local ?? false
  const vast = !onInstance && !acct.missing && a?.available !== false && !onSalad
  const intents = a?.intents ?? []
  return (
    <div className="rz-page gp-page">
      <h1 className="rz-h1"><I.Cpu className="rz-icon rz-icon-lg" aria-hidden />GPUs</h1>
      <p className="rz-lede">This PC and your {salad ? 'cloud' : 'vast.ai'} machines: free memory and disk, renting, spend and what the Fleet does by itself.</p>
      <ThisPc />
      {onInstance && <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>Renting and the Fleet are managed from the PC that rents these instances.</span></p>}
      {salad && (
        <div className="gp-tabs rp-seg" role="group" aria-label="Cloud">
          <button type="button" className="rz-chip" aria-pressed={!onSalad} onClick={() => setCloud('vast')}>vast.ai</button>
          <button type="button" className="rz-chip" aria-pressed={onSalad} onClick={() => setCloud('salad')}>SaladCloud</button>
        </div>
      )}
      {onSalad && <SaladPanel />}
      {!onInstance && !onSalad && acct.loaded && !vast && (
        <p className="gp-note"><I.Info className="rz-icon" aria-hidden /><span>{a?.why || (acct.missing ? 'vast.ai is not available on this server.' : 'vast.ai is not set up here.')}</span></p>
      )}
      {vast && (
        <>
          {a && a.key === false && (
            <p className="gp-note gp-note--warn" data-testid="no-vast-key"><I.Warn className="rz-icon" aria-hidden />
              <span>This PC has no vast.ai key yet. {local
                ? <>Add it under <AppLink href={SETTINGS_HREF}>Settings, Keys</AppLink>.</>
                : <>Adding it needs a browser on this PC: open <AppLink href={SETTINGS_HREF}>Settings, Keys</AppLink> there.</>}</span>
            </p>
          )}
          <AccountBar acct={acct} />
          {tab !== 'rent' && <IntentsBar intents={intents} onChanged={acct.reload} />}
          <div className="gp-tabs rp-seg" role="group" aria-label="GPUs parts">
            {TABS.map((t) => <button key={t.id} type="button" className="rz-chip" aria-pressed={tab === t.id} onClick={() => setTab(t.id)}>{t.label}</button>)}
          </div>
          {tab === 'instances' && <InstancesPanel />}
          {tab === 'rent' && <RentPanel local={local} intents={intents} onChanged={acct.reload} onRented={(m) => { toast(m); acct.reload(); setTab('instances') }} />}
          {tab === 'spend' && <SpendPanel acct={a} onAcct={acct.reload} />}
          {tab === 'auto' && <AutomationPanel />}
        </>
      )}
    </div>
  )
}
