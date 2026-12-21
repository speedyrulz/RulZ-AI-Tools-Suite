// Screen 3: every run, in the groups Running, Waiting for you and Finished.
import { useState } from 'react'
import { groupOf, type RunGroup } from '@shared/flow/view'
import type { RunRow } from '@shared/flow/window'
import { useData } from '../data'
import { hrefOf } from '../route'
import { runBadge, runProgressText, startedText, type Badge as BadgeModel } from '../model'
import { Badge, Chip, PageHead, Ring, StatusLine, whole } from '../ui/parts'
import { badgeIcon } from '../badges'
import * as I from '../ui/icons'

const GROUPS: { id: RunGroup; title: string }[] = [
  { id: 'running', title: 'Running' },
  { id: 'waiting', title: 'Waiting for you' },
  { id: 'finished', title: 'Finished' }
]

export const rowBadge = (r: RunRow): BadgeModel => runBadge(r.shown, r.startedAt === null && r.shown === 'interrupted', false)

function Row({ r, now }: { r: RunRow; now: number }): React.JSX.Element {
  const b = rowBadge(r)
  const t = runProgressText(r)
  const frac = r.progress && r.progress.total ? Math.min(1, (r.progress.done ?? 0) / r.progress.total) : null
  // a run that waits for an answer opens the screen of that answer (the steps of the one workflow this window makes)
  const answer = r.shown === 'waiting-for-you' ? ({ 'look-pictures': 'review', 'look-captions': 'captions', check: 'captions' } as Record<string, 'review' | 'captions'>)[r.step] : undefined
  const to = answer ? hrefOf({ page: answer, id: r.id, step: r.step }) : r.shown === 'done' ? hrefOf({ page: 'result', id: r.id }) : hrefOf({ page: 'run', id: r.id })
  return (
    <a className="rz-row fl-runrow" href={to}>
      <div>
        <div className="rz-row__name">{r.name}</div>
        <div className="rz-row__meta">{startedText(r.startedAt, now)}</div>
      </div>
      <div><Badge tone={b.tone} dot={b.dot} icon={badgeIcon(b.icon)}>{b.label}</Badge></div>
      <div className="rz-row__prog">
        {(r.shown === 'working' || r.shown === 'checking') && frac !== null && <Ring bar={frac} size="sm" label={r.progress?.text ?? 'Progress'} />}
        <span>
          <b>{t.head}</b>
          {t.sub && <><br /><span className="rz-row__meta">{t.sub}</span></>}
          {frac !== null && <span className="fl-sr"> {whole(frac)} percent</span>}
        </span>
      </div>
    </a>
  )
}

export function Runs(): React.JSX.Element {
  const { overview } = useData()
  const [filter, setFilter] = useState<RunGroup | 'all'>('all')
  const now = Date.now()
  const runs = overview.state === 'ready' ? overview.data.runs : []
  const count = (g: RunGroup): number => runs.filter((r) => groupOf(r.shown) === g).length
  return (
    <>
      <PageHead
        title="Runs"
        hint="Every workflow you started. One runs at a time, and a new one waits until it is done."
        actions={<a className="rz-btn rz-btn--secondary" href="#/"><I.Plus className="rz-icon" aria-hidden />New workflow</a>}
      />
      {overview.state === 'error' && <StatusLine tone="error">{overview.message}</StatusLine>}
      {overview.state === 'loading' && <StatusLine tone="wait">Reading your runs…</StatusLine>}
      {overview.state === 'ready' && overview.data.unknownRunner && (
        <StatusLine tone="warn">A workflow is working that this list does not know, so no new one can start now.</StatusLine>
      )}
      {overview.state === 'ready' && runs.length === 0 && <StatusLine tone="wait">No workflow was started yet. <a href="#/">Set one up</a>.</StatusLine>}
      {runs.length > 0 && (
        <div className="fl-row" role="group" aria-label="Show">
          <Chip pressed={filter === 'all'} count={runs.length} onClick={() => setFilter('all')}>All</Chip>
          {GROUPS.map((g) => <Chip key={g.id} pressed={filter === g.id} count={count(g.id)} onClick={() => setFilter(g.id)}>{g.title}</Chip>)}
        </div>
      )}
      <div className="rz-rows">
        {GROUPS.filter((g) => (filter === 'all' || filter === g.id) && count(g.id) > 0).map((g) => (
          <section key={g.id} aria-labelledby={`g-${g.id}`} className="fl-group">
            <h2 className="rz-rows__h" id={`g-${g.id}`}>{g.title} <span>{count(g.id)}</span></h2>
            {runs.filter((r) => groupOf(r.shown) === g.id).map((r) => <Row key={r.id} r={r} now={now} />)}
          </section>
        ))}
      </div>
    </>
  )
}
