// What the run page says about a run on a vast.ai instance: where it runs, how the connection stands, the notes the
// relay gives (an old Trainer, another run in the folder, a gone instance), a download in progress, and the history
// record once the run was imported. docs/new-ui-contract-p6-relay.md.
import { useEffect, useState } from 'react'
import { AppLink } from './components'
import * as I from './icons'
import { runHref } from './route'
import { placeHref } from './router'
import { etaText, groupInt, oneDecimal, durationText } from './format'
import { askLine, connectionLine, connectionLook, downloadLine, downloadPercent, machineText, onSalad, queuedLine, remoteNotes, SALAD_FILES_THEN_END, showsInstanceData, stopLine, worded } from './remoteModel'
import type { RemoteBlock } from './runTypes'
import { FoldCard } from './FoldCard'

/** The clock in seconds, moved on every `ms` so "last seen 3 min ago" stays true while the page is open. */
export function useNowSeconds(ms = 10_000): number {
  const [now, setNow] = useState(() => Date.now() / 1000)
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now() / 1000), ms)
    return () => clearInterval(t)
  }, [ms])
  return now
}

const LOOK_ICON = { play: I.Play, clock: I.Clock, error: I.Error, stop: I.Stop } as const

export function RemotePanel({ remote, since = null }: { remote: RemoteBlock; since?: number | null }) {
  const now = useNowSeconds()
  const salad = onSalad(remote)
  const say = (text: string) => worded(text, salad)
  const look = connectionLook(remote.connection, { stale_since: remote.stale_since, since }, now)
  const line = connectionLine({ connection: remote.connection, stale_since: remote.stale_since, since }, now)
  const Icon = LOOK_ICON[look.icon]
  const notes = remoteNotes(remote).map(say)
  const wait = say(queuedLine(remote))
  const dl = remote.download
  const stop = stopLine(remote.stop ?? null, now)
  const ask = askLine(remote.ask ?? null, now)
  const pct = dl ? downloadPercent(dl) : null
  const where = [machineText(remote), remote.gpu ?? '', remote.trainer ? `Trainer ${remote.trainer}` : ''].filter(Boolean).join(' · ')
  return (
    <div className="rm" aria-label={salad ? 'SaladCloud machine' : 'vast.ai instance'}>
      <div className="rm-line">
        <I.Cloud className="rz-icon" aria-hidden />
        <span className="rm-where">{where || 'vast.ai instance'}</span>
        <span className={`rz-badge rz-badge--sm ${look.cls}`}><Icon className="rz-icon" aria-hidden />{say(look.label)}</span>
        {remote.connection !== 'live' && line && !(salad && line === look.label) && <span className="rz-faint rm-seen">{say(line)}</span>}
      </div>
      {remote.alert && <p className="rm-note rm-note--err" role="alert"><I.Error className="rz-icon" aria-hidden /><span>{remote.alert}</span></p>}
      {notes.map((n) => <p key={n} className="rm-note" role="note"><I.Info className="rz-icon" aria-hidden /><span>{n}</span></p>)}
      {remote.connection === 'moving' && <p className="rm-note" role="note"><I.Info className="rz-icon" aria-hidden /><span>To end the run, open the <AppLink href={placeHref('gpus')} className="rz-link">GPUs page</AppLink> and press Stop the machine.</span></p>}
      {/* the next look comes and goes every few seconds: its line keeps its place while the instance can be looked at,
          empty between looks, so the page under it does not jump (one line: a long text ends in ... with the whole in
          its title) */}
      {(wait || remote.connection !== 'instance_gone') && (
        <p className="rm-note rz-faint rm-wait" role="status" data-empty={wait ? undefined : ''} title={wait || undefined}>
          <I.Clock className="rz-icon" aria-hidden />
          <span>{wait || '\u00a0'}</span>
        </p>
      )}
      {remote.error && remote.connection !== 'live' && <p className="rm-note rm-note--err" role="status"><I.Error className="rz-icon" aria-hidden /><span>{say(remote.error)}</span></p>}
      {stop && <p className={`rm-note${stop.tone === 'err' ? ' rm-note--err' : ''}`} role="status"><I.Stop className="rz-icon" aria-hidden /><span>{say(stop.text)}{salad && remote.machine === 'ours' && remote.stop?.state === 'sent' ? ` ${SALAD_FILES_THEN_END}` : ''}</span></p>}
      {ask && <p className={`rm-note${ask.tone === 'err' ? ' rm-note--err' : ''}`} role="status"><I.Info className="rz-icon" aria-hidden /><span>{say(ask.text)}</span></p>}
      {dl && (
        <div className="rm-dl" role="status">
          <span>{downloadLine(dl)}</span>
          {(dl.state === 'running' || dl.state === 'starting') && (
            <div className="rz-progress" role="progressbar" aria-label="Download progress" aria-valuenow={pct ?? undefined} aria-valuemin={0} aria-valuemax={100}>
              {pct == null ? <div className="rz-progress__fill rz-progress__fill--busy" /> : <div className="rz-progress__fill" style={{ width: `${Math.max(2, pct)}%` }} />}
            </div>
          )}
        </div>
      )}
      {remote.history && (
        <p className="rm-note">
          <I.FileText className="rz-icon" aria-hidden />
          <span>This run was saved to Runs. <AppLink href={runHref(remote.history)} className="rz-link">Open the history record</AppLink></span>
        </p>
      )}
    </div>
  )
}

/** The Fleet's own numbers for a run whose instance cannot show more (an old Trainer, or nothing fetched yet). */
export function RemoteSummary({ remote }: { remote: RemoteBlock }) {
  if (showsInstanceData(remote) || remote.identity === 'mismatch') return null
  const s = remote.summary
  const probe = s.last_probe
  const likeness = probe?.combined ?? null
  const cells: [string, string][] = [
    ['Step', s.step != null ? `${groupInt(s.step)}${s.total ? ` of ${groupInt(s.total)}` : ''}` : '-'],
    ['Loss', s.loss != null ? s.loss.toFixed(4) : '-'],
    ['Average loss', s.avg_loss != null ? s.avg_loss.toFixed(4) : '-'],
    ['Learning rate', s.lr != null ? String(Number(s.lr.toPrecision(3))) : '-'],
    ['Stage', s.stage ?? '-'],
    ['Time left', etaText(s.eta) || '-'],
    ['Running for', durationText(s.elapsed) || '-'],
    ['Cost so far', s.cost != null ? `$${s.cost.toFixed(2)}` : '-'],
    ['Likeness now', likeness != null ? oneDecimal(likeness) : '-'],
    ['Best likeness', s.best != null ? `${oneDecimal(s.best)}${s.best_step != null ? ` at step ${groupInt(s.best_step)}` : ''}` : '-']
  ]
  return (
    <FoldCard fold="overview:fleet-summary" title="The Fleet's summary" label="The Fleet's summary of this run" className="rm-sum" head={<span className="rz-muted rp-small">Taken by the Fleet on this PC</span>}>
      <dl className="rm-sum__grid">
        {cells.map(([k, v]) => <div key={k}><dt>{k}</dt><dd className="rz-tnum">{v}</dd></div>)}
      </dl>
      {s.error && <p className="rm-note rm-note--err"><I.Error className="rz-icon" aria-hidden /><span>{s.error}</span></p>}
    </FoldCard>
  )
}
