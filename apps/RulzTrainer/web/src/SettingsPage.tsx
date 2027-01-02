import { useCallback, useEffect, useRef, useState } from 'react'
import * as I from './icons'
import { getJson, sendJson } from './api'
import { onTopic } from './liveBus'
import { useLiveTopics } from './store'
import { toast } from './toast'
import { KeptCache, useKept } from './kept'
import { CheckBox, Dialog } from './ui'
import { sizeText } from './FilesView'
import { ModelsCard } from './ModelsPanel'
import { ComfyFolderForm, loadComfyFolder } from './ComfyFolder'
import { KeysSection } from './KeysSection'
import { SaladSettings } from './SaladSettings'
import { useSaladOn } from './useSalad'
import type { ComfyFolderState } from './ComfyFolder'
import type { AfterInfo, HistoryInfo, QueueInfo } from './runTypes'
import { applyZoom, cleanZoom, readZoom, writeZoom, ZOOM_DEFAULT, ZOOM_MAX, ZOOM_MIN, ZOOM_STEP } from './zoom'
import { readNumber } from './trainModel'

interface SettingsData {
  local: boolean
  history: HistoryInfo
  notify: { configured: boolean; channels: number }
  after: AfterInfo | null
  autostop: QueueInfo['autostop']
  pc?: { keep_awake: boolean; gpu_busy_warn_gb: number; windows: boolean; auto_test?: boolean | null; auto_test_last?: { note: string; state: string } }
  native_dialog?: boolean
}

interface Channel {
  id: string
  kind: string
  url_masked: string
  has_url: boolean
  enabled: boolean
  events: string[]
  send_pictures: boolean
  link: boolean
  url?: string
}

interface NotifyData {
  channels: Channel[]
  kinds: Record<string, string>
  events: { local: Record<string, string>; fleet: Record<string, string>; spend: Record<string, string> }
  defaults: string[]
  errors: Record<string, string>
}

interface Plan {
  path: string
  old: string
  files: number
  bytes: number
  has_old: boolean
  warnings: string[]
}

const errText = (e: unknown): string => (e instanceof Error ? e.message : 'The request failed')
const LOCAL_ONLY = 'Only from a browser on this PC'

export const AFTER_LABEL: Record<string, string> = {
  nothing: 'Do nothing', sleep: 'Sleep the PC', hibernate: 'Hibernate the PC', shutdown: 'Shut the PC down', command: 'Run a command'
}

/** The icon beside the last automatic test's line (the words say the same). */
const AUTO_TEST_ICON: Record<string, keyof typeof I> = { waiting: 'Clock', testing: 'Clock', done: 'Check', failed: 'Warn' }

function Card(props: { title: string; icon: keyof typeof I; note?: string; children: React.ReactNode; off?: boolean }) {
  const Icon = I[props.icon] as typeof I.Info
  return (
    <section className={`st-card${props.off ? ' st-card--off' : ''}`} aria-label={props.title}>
      <div className="st-card__h"><Icon className="rz-icon" aria-hidden /><h2>{props.title}</h2></div>
      {props.off && <p className="st-off"><I.Info className="rz-icon" aria-hidden />{LOCAL_ONLY}</p>}
      {props.note && <p className="cv-hint">{props.note}</p>}
      <div className={props.off ? 'st-body st-body--off' : 'st-body'} aria-disabled={props.off || undefined}>{props.children}</div>
    </section>
  )
}

const PICTURES_HINT = 'Adds a small copy of one picture from the run to the finished, failed and stopped messages. The picture leaves this PC: anyone who knows a public ntfy topic can see it, ntfy.sh keeps it for a few hours and Discord keeps it.'
const LINK_HINT = 'Adds a link that opens the run over Tailscale (start the WebUI with --tailscale). The address holds the names of this PC and of your tailnet.'

function NotifyDialog({ onClose, onSaved }: { onClose: () => void; onSaved: () => void }) {
  const [data, setData] = useState<NotifyData | null>(null)
  const [channels, setChannels] = useState<Channel[]>([])
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  useEffect(() => {
    getJson<NotifyData>('/api/v1/settings/notify').then((d) => { setData(d); setChannels(d.channels.map((c) => ({ ...c, url: '' }))) }, (e: unknown) => setError(errText(e)))
  }, [])
  const patch = (i: number, p: Partial<Channel>) => setChannels((l) => l.map((c, n) => (n === i ? { ...c, ...p } : c)))
  const toggleEvent = (i: number, ev: string) => setChannels((l) => l.map((c, n) => (n === i ? { ...c, events: c.events.includes(ev) ? c.events.filter((x) => x !== ev) : [...c.events, ev] } : c)))
  const add = () => setChannels((l) => [...l, { id: `new${Date.now()}`, kind: 'ntfy', url_masked: '', has_url: false, enabled: true, events: data?.defaults ?? [], send_pictures: false, link: false, url: '' }])
  const payload = (c: Channel) => ({ id: c.id.startsWith('new') ? undefined : c.id, kind: c.kind, url: c.url ?? '', enabled: c.enabled, events: c.events, send_pictures: c.send_pictures, link: c.link })
  const save = async () => {
    if (busy) return
    setBusy(true)
    try {
      await sendJson('PUT', '/api/v1/settings/notify', { channels: channels.map(payload) })
      toast('The notification settings are saved.')
      onSaved()
      onClose()
    } catch (e) {
      setError(errText(e))
    } finally {
      setBusy(false)
    }
  }
  const test = async (c: Channel) => {
    if (busy) return
    setBusy(true)
    try {
      const r = await sendJson<{ ok: boolean; error: string }>('POST', '/api/v1/settings/notify/test', { channel: c.id.startsWith('new') || c.url ? payload(c) : c.id })
      toast(r.ok ? 'The test message was sent.' : `The test message failed: ${r.error}`, r.ok ? 'ok' : 'error')
    } catch (e) {
      toast(errText(e), 'error')
    } finally {
      setBusy(false)
    }
  }
  const groups: [string, Record<string, string>][] = data ? [['This PC', data.events.local], ['vast.ai', data.events.fleet], ['Spending', data.events.spend]] : []
  return (
    <Dialog
      title="Notifications"
      desc="Where to send a message when a run finishes or fails. An address is kept on this PC and is never shown again; leave it empty to keep the saved one."
      onClose={onClose}
      foot={<>
        <button type="button" className="rz-btn rz-btn--secondary" onClick={onClose}>Cancel</button>
        <button type="button" className="rz-btn rz-btn--primary" disabled={!data} aria-disabled={busy || undefined} onClick={save}>Save</button>
      </>}
    >
      {error && <p className="st-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      {!data && !error && <p className="rz-muted">Loading the notification settings.</p>}
      {data && (
        <div className="st-chs">
          {channels.map((c, i) => (
            <fieldset key={c.id} className="st-ch">
              <legend className="rz-sr">{`Channel ${i + 1}`}</legend>
              <div className="st-ch__row">
                <select className="rz-select" aria-label="Kind" value={c.kind} onChange={(e) => patch(i, { kind: e.target.value })}>
                  {Object.entries(data.kinds).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
                </select>
                <input className="rz-input" type="url" aria-label="Address" placeholder={c.has_url ? `${c.url_masked} (saved)` : 'https://...'} value={c.url ?? ''} onChange={(e) => patch(i, { url: e.target.value })} />
              </div>
              <div className="st-ch__row">
                <label className="rz-check"><CheckBox checked={c.enabled} onChange={() => patch(i, { enabled: !c.enabled })} label="On" /><span className="rz-check__label">On</span></label>
                <span className="grow" />
                <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!c.url && !c.has_url} aria-disabled={busy || undefined} onClick={() => test(c)}><I.Send className="rz-icon" aria-hidden />Send a test</button>
                <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" onClick={() => setChannels((l) => l.filter((_, n) => n !== i))}><I.Trash className="rz-icon" aria-hidden />Remove</button>
              </div>
              <label className="rz-check">
                <CheckBox checked={c.send_pictures} onChange={() => patch(i, { send_pictures: !c.send_pictures })} label="Send pictures" />
                <span><span className="rz-check__label">Send pictures</span><span className="rz-check__hint">{PICTURES_HINT}</span></span>
              </label>
              <label className="rz-check">
                <CheckBox checked={c.link} onChange={() => patch(i, { link: !c.link })} label="Link to the run" />
                <span><span className="rz-check__label">Link to the run</span><span className="rz-check__hint">{LINK_HINT}</span></span>
              </label>
              {data.errors[c.id] && <p className="st-err"><I.Warn className="rz-icon" aria-hidden />Last problem: {data.errors[c.id]}</p>}
              <details className="st-ev">
                <summary>Tell it about ({c.events.length})</summary>
                {groups.map(([title, evs]) => (
                  <div key={title} className="st-evg">
                    <b>{title}</b>
                    {Object.entries(evs).map(([k, l]) => (
                      <label key={k} className="rz-check"><CheckBox checked={c.events.includes(k)} onChange={() => toggleEvent(i, k)} label={l} /><span className="rz-check__label">{l}</span></label>
                    ))}
                  </div>
                ))}
              </details>
            </fieldset>
          ))}
          <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" onClick={add}><I.Plus className="rz-icon" aria-hidden />Add a channel</button>
        </div>
      )}
    </Dialog>
  )
}

/** The Save toast names what the PC does. */
export function afterSaved(action: string): string {
  const what: Record<string, string> = { nothing: 'does nothing', sleep: 'sleeps', hibernate: 'hibernates', shutdown: 'shuts down', command: 'runs your command' }
  return `Saved: the PC ${what[action] ?? 'does what you chose'} when the queue ends.`
}

/** The last settings read: the page drawn again (back from another tab) shows it at once and reads it again. */
const settingsKeep = new KeptCache<SettingsData>()
const comfyKeep = new KeptCache<ComfyFolderState>()
/** Tests: forget the kept settings. */
export function forgetSettingsKeep(): void {
  settingsKeep.clear()
  comfyKeep.clear()
}

/**
 * The page size of the new UI in this browser (zoom.ts): 75 to 110 percent, 90 until one is chosen. The number follows the slider at once; the
 * page itself is redrawn when the slider is let go (or a moment after the last key), so the slider does not move away
 * from under the pointer while it is dragged.
 */
export function DisplayCard() {
  const [shown, setShown] = useState(() => readZoom())
  const [applied, setApplied] = useState(shown)
  const commit = useCallback((p: number) => {
    const v = cleanZoom(p)
    setShown(v)
    setApplied(v)
    applyZoom(v)
    writeZoom(v)
  }, [])
  useEffect(() => {
    if (shown === applied) return
    const t = setTimeout(() => commit(shown), 600)
    return () => clearTimeout(t)
  }, [shown, applied, commit])
  return (
    <Card title="Display" icon="Pc" note={`How large the whole page is drawn, in this browser only. Smaller shows more at once, which suits a large monitor; it works like the browser's own zoom. It is ${ZOOM_DEFAULT}% until you choose another size.`}>
      <label className="st-zoom">
        <span>Page size</span>
        <input type="range" min={ZOOM_MIN} max={ZOOM_MAX} step={ZOOM_STEP} value={shown} aria-label="Page size" aria-valuetext={`${shown} percent`}
          onChange={(e) => setShown(cleanZoom(e.target.value))}
          onPointerUp={(e) => commit(Number((e.target as HTMLInputElement).value))}
          onKeyUp={(e) => commit(Number((e.target as HTMLInputElement).value))}
          onBlur={(e) => commit(Number(e.target.value))} />
        <b className="rz-tnum st-zoom__v">{shown}%</b>
      </label>
      <div className="st-zoom__acts">
        <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={applied === ZOOM_DEFAULT && shown === ZOOM_DEFAULT} onClick={() => commit(ZOOM_DEFAULT)}>Back to {ZOOM_DEFAULT}%</button>
        {shown !== applied && <span className="rz-faint cv-hint" role="status">Let go to apply {shown}%.</span>}
      </div>
    </Card>
  )
}

export function SettingsPage() {
  const saladOn = useSaladOn()
  const [data, setData] = useState<SettingsData | null>(() => settingsKeep.get('s') ?? null)
  const [error, setError] = useState('')
  const [notify, setNotify] = useState(false)
  const [comfy, setComfy] = useState<ComfyFolderState | null>(() => comfyKeep.get('c') ?? null)
  const [comfyEdit, setComfyEdit] = useState(false)
  // what was typed or picked and not saved yet comes back with the page; null: the server's own value
  const [actionPick, setAction] = useKept<string | null>('settings:action', null)
  const [commandTyped, setCommand] = useKept<string | null>('settings:command', null)
  const [warn, setWarn] = useState<string | null>(null)
  const [folder, setFolder] = useKept('settings:folder', '')
  const action = actionPick ?? data?.after?.action ?? 'nothing'
  const command = commandTyped ?? data?.after?.command ?? ''
  const [plan, setPlan] = useState<Plan | null>(null)
  /** The folder as it is now: a plan that comes for another one is not shown (the buttons under it act on the folder now). */
  const folderNow = useRef(folder)
  folderNow.current = folder
  const [busy, setBusy] = useState(false)
  /** "Stop the instance now" was pressed: the question is open. */
  const [stopAsk, setStopAsk] = useState(false)
  useLiveTopics(['queue'])
  const loadComfy = useCallback(() => {
    const g = comfyKeep.begin('c')
    loadComfyFolder().then((c) => {
      comfyKeep.put('c', g, c)
      setComfy(c)
    }, () => setComfy(null))
  }, [])
  useEffect(() => { loadComfy() }, [loadComfy])
  const load = useCallback(() => {
    const g = settingsKeep.begin('s')
    getJson<SettingsData>('/api/v1/settings').then((d) => {
      // an answer older than a live queue event (or than a newer read) is not shown
      if (!settingsKeep.put('s', g, d)) return
      setData(d)
      setError('')
    }, (e: unknown) => { if (settingsKeep.current('s', g)) setError(errText(e)) })
  }, [])
  useEffect(() => {
    load()
    return onTopic('queue', (q) => {
      const o = q as Partial<QueueInfo> | null
      if (o) {
        setData((d) => {
          if (!d) return d
          const next = { ...d, after: o.after !== undefined ? o.after : d.after, autostop: o.autostop !== undefined ? o.autostop : d.autostop }
          settingsKeep.set('s', next)
          return next
        })
      }
    })
  }, [load])
  useEffect(() => {
    document.title = 'Settings - RulZ AI Trainer'
  }, [])
  if (!data) return <div className="rz-page"><h1 className="rz-h1">Settings</h1><p className="rz-lede">{error ? `The settings could not be read: ${error}` : 'Loading the settings.'}</p>{error && <button type="button" className="rz-btn rz-btn--secondary" onClick={load}>Try again</button>}</div>
  const local = data.local
  // a button that saves stays on while it works (aria-disabled), so it keeps the focus: a press meanwhile does nothing
  const guard = async (fn: () => Promise<void>) => {
    if (busy) return
    setBusy(true)
    try {
      await fn()
    } catch (e) {
      toast(errText(e), 'error')
    } finally {
      setBusy(false)
    }
  }
  const saveAfter = () => guard(async () => {
    await sendJson('PUT', '/api/v1/settings/after', { action, command })
    toast(afterSaved(action))
    setAction(null)
    setCommand(null)
    load()
  })
  const cancelAfter = () => guard(async () => {
    await sendJson('POST', '/api/v1/settings/after/cancel')
    toast('Cancelled: the PC will stay on.')
    load()
  })
  const showPlan = () => guard(async () => {
    const r = await sendJson<{ plan: Plan }>('PUT', '/api/v1/settings/history', { folder })
    if (folderNow.current === folder) setPlan(r.plan)
  })
  const applyPlan = (mode: 'move' | 'fresh') => guard(async () => {
    await sendJson('PUT', '/api/v1/settings/history', { folder, mode })
    toast(mode === 'move' ? 'The run records are moved.' : 'The run records folder is changed; the old records stay where they were.')
    setPlan(null)
    setFolder('')
    load()
  })
  const pick = () => guard(async () => {
    const r = await sendJson<{ path: string }>('POST', '/api/v1/settings/pick-folder', { initial: folder || data.history.folder })
    if (r.path) {
      setFolder(r.path)
      setPlan(null)
    }
  })
  const moveAction = (what: 'resume' | 'cancel') => guard(async () => {
    await sendJson('POST', `/api/v1/settings/history/${what}`)
    toast(what === 'resume' ? 'The move is finished.' : 'The move is cancelled.')
    load()
  })
  const keepAwake = (on: boolean) => guard(async () => {
    await sendJson('PUT', '/api/v1/settings/pc', { keep_awake: on })
    toast(on ? 'Saved: this PC stays awake while it works.' : 'Saved: this PC can go to sleep while it works.')
    load()
  })
  const autoTest = (on: boolean) => guard(async () => {
    await sendJson('PUT', '/api/v1/settings/pc', { auto_test: on })
    toast(on ? 'Saved: the LoRAs are tested when a run ends.' : 'Saved: the LoRAs are not tested when a run ends.')
    load()
  })
  const saveWarn = (gb: number) => guard(async () => {
    await sendJson('PUT', '/api/v1/settings/pc', { gpu_busy_warn_gb: gb })
    toast(gb ? `Saved: you are warned when other programs hold ${gb} GB of a GPU.` : 'Saved: the warning about a GPU in use is off.')
    setWarn(null)
    load()
  })
  // never behind guard(): switching a countdown off must not wait for another request
  const autostop = async (armed: boolean) => {
    try {
      await sendJson('PUT', '/api/v1/settings/autostop', { armed })
      toast(armed ? 'The instance stops itself when the runs are done.' : 'Autostop is off.')
      load()
    } catch (e) {
      toast(errText(e), 'error')
    }
  }
  const stopNow = () => guard(async () => {
    const r = await sendJson<{ ok: boolean; message: string }>('POST', '/api/v1/settings/autostop/stop-now')
    toast(r.message || (r.ok ? 'Stopping the instance.' : 'The instance did not stop.'), r.ok ? 'ok' : 'error')
    setStopAsk(false)
  })
  const a = data.after
  const stop = data.autostop
  const pc = data.pc
  const AutoTestIcon = I[AUTO_TEST_ICON[pc?.auto_test_last?.state ?? ''] ?? 'Info'] as typeof I.Info
  const noCommand = action === 'command' && !command.trim()
  const warnText = warn ?? String(pc?.gpu_busy_warn_gb ?? '')
  const warnRead = readNumber(warnText, { min: 0 })
  /** The number in the box, or null when it is none that is taken (an empty box is not 0, which would switch the warning off). */
  const warnGb = 'value' in warnRead && warnRead.value != null && warnRead.value <= 64 ? warnRead.value : null
  return (
    <div className="rz-page st">
      <h1 className="rz-h1">Settings</h1>
      <p className="rz-lede">The page size, notifications, what happens when the queue ends, and where the run records are kept.</p>
      {error && <p className="st-err" role="alert"><I.Error className="rz-icon" aria-hidden />{error}</p>}
      <div className="st-grid">
        <DisplayCard />
        <Card title="Notifications" icon="Bell" off={!local} note="Get a message on your phone or in a chat when a run finishes, fails or the queue empties.">
          <p className="cv-sum">{data.notify.configured ? `${data.notify.channels} ${data.notify.channels === 1 ? 'channel is' : 'channels are'} set up.` : 'No channel is set up yet.'}</p>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={!local} onClick={() => setNotify(true)}><I.Pencil className="rz-icon" aria-hidden />Edit notifications</button>
        </Card>
        {!stop && (
          <Card title="When the queue ends" icon="Power" off={!local} note="What this PC does once the last waiting run is done. A download from vast.ai that is still going is waited for.">
            {a?.counting && (
              <div className="st-count" role="status">
                <I.Clock className="rz-icon" aria-hidden />
                <span>{a.held ? `Waiting for a download from vast.ai to finish. Then a new countdown starts: ${AFTER_LABEL[a.action] ?? a.action}.` : `${AFTER_LABEL[a.action] ?? a.action} in ${a.seconds_left ?? 0} s.`}</span>
                <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={!local || busy} onClick={cancelAfter}>Cancel</button>
              </div>
            )}
            {a?.notice && !a.counting && <p className="cv-hint">{a.notice}</p>}
            <label className="mv-f"><span className="rz-faint">Action</span>
              <select className="rz-select" disabled={!local} value={action} onChange={(e) => setAction(e.target.value)}>
                {Object.entries(AFTER_LABEL).map(([k, l]) => <option key={k} value={k}>{l}</option>)}
              </select>
            </label>
            {action === 'command' && (
              <label className="mv-f"><span className="rz-faint">Command</span>
                <input className="rz-input" disabled={!local} value={command} onChange={(e) => setCommand(e.target.value)} placeholder="The command to run" aria-describedby={noCommand ? 'st-nocmd' : undefined} />
              </label>
            )}
            {noCommand && <p className="st-off" id="st-nocmd"><I.Info className="rz-icon" aria-hidden />Type the command first.</p>}
            <button type="button" className="rz-btn rz-btn--secondary" disabled={!local || noCommand} aria-disabled={busy || undefined} onClick={saveAfter}>Save</button>
          </Card>
        )}
        {stop && (
          <Card title="This vast.ai instance" icon="Cloud" note="The instance can stop itself when the runs are done, so it stops costing money.">
            <label className="rz-check"><CheckBox checked={stop.armed} onChange={() => autostop(!stop.armed)} label="Stop the instance when the runs are done" /><span className="rz-check__label">Stop the instance when the runs are done</span></label>
            {stop.text && <p className="cv-hint">{stop.text}</p>}
            {stop.armed && stop.seconds_left != null && <p className="cv-sum rz-tnum">Stopping in {stop.seconds_left} s.</p>}
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy || stop.can_stop === false} onClick={() => setStopAsk(true)}><I.Power className="rz-icon" aria-hidden />Stop the instance now</button>
          </Card>
        )}
        {pc && (
          <Card title="This PC" icon="Pc" off={!local}>
            {pc.windows && (
              <>
                <label className="rz-check"><CheckBox checked={pc.keep_awake} onChange={() => { if (local && !busy) keepAwake(!pc.keep_awake) }} label="Keep this PC awake while it works" /><span className="rz-check__label">Keep this PC awake while it works</span></label>
                <p className="cv-hint">Windows does not go to sleep by itself during a training run, a queue that is not paused, a LoRA test or vast.ai work, or while Render on this PC is switched on. The screen can still turn off.</p>
              </>
            )}
            {pc.auto_test != null && (
              <>
                <label className="rz-check"><CheckBox checked={pc.auto_test} onChange={() => { if (local && !busy) autoTest(!pc.auto_test) }} label="Test the LoRAs when a run ends" /><span className="rz-check__label">Test the LoRAs when a run ends</span></label>
                <p className="cv-hint">When a run on this PC finishes, its best, final and 2 newest saves are tested at strengths 0.8, 1.0 and 1.2, and once without a LoRA, before the next queued run starts (up to 52 pictures, about 17 to 52 min). Sleep or shutdown waits for it.</p>
                <p className="cv-hint">Not tested: runs you stopped, failed runs, video, races, fine-tunes, LoRA Isolation and per-person runs, and runs with block swap but no Sampling model. For a message with the winner, tick the two automatic test events under Notifications.</p>
                {pc.auto_test_last?.note && <p className="st-note" role="status"><AutoTestIcon className="rz-icon" aria-hidden />{pc.auto_test_last.note}</p>}
              </>
            )}
            <label className="mv-f"><span className="rz-faint">Warn when a GPU is already in use (GB)</span>
              <input className="rz-input" type="text" inputMode="decimal" disabled={!local} value={warnText} aria-invalid={(warn !== null && warnGb == null) || undefined} aria-describedby={warn !== null && warnGb == null ? 'st-warngb' : undefined} onChange={(e) => setWarn(e.target.value)} />
            </label>
            {warn !== null && warnGb == null && <p className="st-err" id="st-warngb" role="alert"><I.Error className="rz-icon" aria-hidden />A number from 0 to 64.</p>}
            <p className="cv-hint">Before a run starts, warns when a GPU it uses already has this much memory taken by other programs, such as ComfyUI or a game. The run still starts. 0 turns the warning off.</p>
            <button type="button" className="rz-btn rz-btn--secondary" disabled={!local || (warn !== null && warnGb == null)} aria-disabled={busy || warn === null || undefined} onClick={() => { if (warn !== null && warnGb != null) saveWarn(warnGb) }}>Save the warning</button>
          </Card>
        )}
        {comfy?.available && (
          <Card title="ComfyUI" icon="Folder" note="Where Copy to ComfyUI puts a finished LoRA.">
            <p className="cv-sum">{comfy.folder ? `${comfy.folder}${comfy.subfolders ? ' (each model family in its own subfolder)' : ''}` : 'No folder is set yet.'}</p>
            <p className="cv-hint">{comfy.card === false ? 'No info card is written beside a copy.' : 'Each copy gets an info card: trigger word, strength, steps, CFG and a preview picture.'}</p>
            <button type="button" className="rz-btn rz-btn--secondary" onClick={() => setComfyEdit(true)}><I.Pencil className="rz-icon" aria-hidden />Edit the folder</button>
          </Card>
        )}
        <ModelsCard />
        <KeysSection />
        {saladOn && <SaladSettings />}
        <Card title="Run records folder" icon="Folder" note="Where the records of finished runs (and their kept pictures) are saved.">
          <p className="cv-sum st-path">{data.history.folder}{data.history.missing ? ' (not found)' : ''}</p>
          {data.history.moving && (
            <div className="st-count" role="status">
              <I.Warn className="rz-icon" aria-hidden /><span>A move of this folder was cut off.</span>
              <button type="button" className="rz-btn rz-btn--secondary rz-btn--sm" disabled={busy} onClick={() => moveAction('resume')}>Finish the move</button>
              <button type="button" className="rz-btn rz-btn--ghost rz-btn--sm" disabled={busy} onClick={() => moveAction('cancel')}>Cancel it</button>
            </div>
          )}
          <label className="mv-f"><span className="rz-faint">New folder (full path on this PC)</span>
            <span className="st-pathrow">
              <input className="rz-input" value={folder} onChange={(e) => { setFolder(e.target.value); setPlan(null) }} placeholder="E:/runs/_history" />
              {local && data.native_dialog && <button type="button" className="rz-btn rz-btn--secondary" aria-disabled={busy || undefined} onClick={pick}><I.FolderOpen className="rz-icon" aria-hidden />Browse</button>}
            </span>
          </label>
          <button type="button" className="rz-btn rz-btn--secondary" disabled={!folder.trim()} aria-disabled={busy || undefined} onClick={showPlan}>Show the plan</button>
          {plan && (
            <div className="fv-plan" role="status">
              <p className="cv-sum">{plan.has_old ? `${plan.files} files (${sizeText(plan.bytes)}) are in ${plan.old}.` : `Nothing is saved in ${plan.old} yet.`} The new folder is {plan.path}.</p>
              {plan.warnings.map((w) => <p key={w} className="cv-sum"><I.Warn className="rz-icon" aria-hidden />{w}</p>)}
              <div className="fv-btns">
                {plan.has_old && <button type="button" className="rz-btn rz-btn--danger" disabled={busy} onClick={() => applyPlan('move')}>Move the records there</button>}
                <button type="button" className="rz-btn rz-btn--secondary" disabled={busy} onClick={() => applyPlan('fresh')}>{plan.has_old ? 'Start fresh there' : 'Use this folder'}</button>
                <button type="button" className="rz-btn rz-btn--ghost" onClick={() => setPlan(null)}>Cancel</button>
              </div>
            </div>
          )}
        </Card>
      </div>
      {comfyEdit && comfy && <ComfyFolderForm initial={comfy} onCancel={() => setComfyEdit(false)} onSaved={() => { setComfyEdit(false); loadComfy() }} />}
      {notify && <NotifyDialog onClose={() => setNotify(false)} onSaved={load} />}
      {stopAsk && stop && (
        <Dialog
          title="Stop this instance now?"
          desc="It stops billing for the GPU; its disk stays and still costs money. A run going now ends without a final save, and this page goes away with the instance. Start on vast.ai brings it back with every file."
          onClose={() => setStopAsk(false)}
          foot={<>
            <button type="button" className="rz-btn rz-btn--secondary" data-autofocus onClick={() => setStopAsk(false)}>Keep it running</button>
            <button type="button" className="rz-btn rz-btn--danger" disabled={busy || stop.can_stop === false} onClick={stopNow}>Stop it</button>
          </>}
        />
      )}
    </div>
  )
}
