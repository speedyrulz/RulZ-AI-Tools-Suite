import { Cloud } from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { isBasalt } from '@shared/basalt'
import { multiModelProblem } from '@shared/batch'
import { isRemoteModelId, type BatchHost, type BatchTarget } from '@shared/remote'
import type { LoadConfig } from '@shared/types'
import {
  CONTEXT_PER_SESSION_PARALLEL,
  contextWarning,
  hostChoices,
  hostKey,
  knownReContext,
  maxSessionsFor,
  ramHint,
  targetFor,
  targetProblems,
  type HostChoice
} from '../../lib/remote'
import { invoke } from '../../lib/api'
import { batchCostHint, isCloudId } from '../../lib/cloud'
import { formatTokens } from '../../lib/format'
import { modesFor } from '../../lib/modes'
import { useApp } from '../../stores/app'
import { useMcp } from '../../stores/mcp'
import { useModels } from '../../stores/models'
import { useCloud } from '../../stores/cloud'
import { useRemote } from '../../stores/remote'
import { Button, NumberInput, Switch, Tooltip } from '../ui'

export interface TargetState {
  target: BatchTarget
  /** Sentences why this target cannot start; empty = it can. */
  problems: string[]
  choices: HostChoice[]
  /** The fields to show. */
  view: ReactNode
}

const keyToHost = (k: string): BatchHost => (k === 'local' ? { kind: 'local' } : k === 'cloud' ? { kind: 'cloud' } : { kind: 'vast', rentalId: Number(k.slice(5)) })

/**
 * Where a batch run goes: the hosts that can run the run's model (a model on vast.ai runs on rentals only, a model
 * from this PC on this PC only), tasks at once on each, the context of each session, and stopping the rentals at the end.
 */
export function useHostChoices(modelId: string | null): HostChoice[] {
  const rentals = useRemote((s) => s.state?.rentals)
  const servers = useMcp((s) => s.servers)
  const reStdio = servers.find((s) => s.name === 'rea')?.transport === 'stdio'
  const cloud = useModels((s) => isCloudId(modelId, s.models))
  return useMemo(() => hostChoices(modelId, rentals ?? [], reStdio, cloud), [modelId, rentals, reStdio, cloud])
}

/** `modelCount`: models of the run (several only on this PC); each gets the tasks at once, within the lane limit. */
export function useTargetState(modelId: string | null, initial?: BatchTarget, modelCount = 1): TargetState {
  const rentals = useRemote((s) => s.state?.rentals)
  const setPage = useApp((s) => s.setPage)
  const choices = useHostChoices(modelId)
  // The context the model is saved to load with: the Reverse engineering load settings, else the model's default ones.
  const reLoad = useModels((s) => modesFor(s.modeDefaults, modelId)?.re?.load)
  const [saved, setSaved] = useState<{ modelId: string; config: LoadConfig; custom: boolean } | null>(null)
  const savedSeq = useRef(0)
  useEffect(() => {
    const seq = ++savedSeq.current
    if (!modelId) return
    invoke('models:getDefaults', modelId)
      .then((d) => seq === savedSeq.current && setSaved({ modelId, config: d.config, custom: d.custom }))
      .catch(() => seq === savedSeq.current && setSaved(null))
  }, [modelId])
  // With llama.cpp the tasks at once share the context a model is loaded with; with Basalt each can use all of it.
  const whole = useModels((s) => s.models.some((m) => m.id === modelId && isBasalt(m)))
  const known = knownReContext(reLoad, saved && saved.modelId === modelId ? saved : null)
  const [sel, setSel] = useState<string[]>(initial ? initial.hosts.map(hostKey) : [])
  const [sessions, setSessions] = useState<number | undefined>(initial?.sessionsPerHost)
  const [ctx, setCtx] = useState<number | null | undefined>(initial ? initial.contextPerSession : undefined)
  const [stopAfter, setStopAfter] = useState(initial?.stopRentalsAfter ?? false)
  const remote = isRemoteModelId(modelId)
  const cloud = choices.some((c) => c.host.kind === 'cloud')
  const cloudState = useCloud((s) => s.state)

  const valid = choices.filter((c) => c.valid)
  const validKeys = valid.map((c) => hostKey(c.host))
  const chosen = sel.filter((k) => validKeys.includes(k))
  // Nothing chosen (or what was chosen is gone): the first usable host is the default.
  const keys = chosen.length ? chosen : validKeys.slice(0, 1)
  const hosts = keys.map(keyToHost)
  const models = Math.max(1, modelCount)
  // Capped by the hosts and by the models: adding a model lowers the most tasks at once, and the value follows.
  const base = targetFor(hosts, { sessionsPerHost: sessions, stopRentalsAfter: stopAfter }, known?.total, models, whole)
  const target: BatchTarget = { ...base, contextPerSession: ctx === undefined ? base.contextPerSession : ctx }
  const most = maxSessionsFor(hosts.length, cloud, models)
  const multiWhy = multiModelProblem(target.hosts, models, target.sessionsPerHost)
  const problems = [...targetProblems(target, choices), ...(multiWhy ? [multiWhy] : [])]
  const ctxWarning = contextWarning(target)
  const hasRental = hosts.some((h) => h.kind === 'vast')
  const whys = [...new Set(choices.filter((c) => !c.valid && c.host.kind !== 'local').map((c) => c.why))]

  const toggle = (k: string, on: boolean): void => setSel(on ? [...new Set([...keys, k])] : keys.filter((x) => x !== k))

  const view = (
    <div className="space-y-2 text-[12.5px]">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
        <span className="text-muted">Where it runs</span>
        {valid.map((c) => {
          const k = hostKey(c.host)
          return (
            <label key={k} className="flex items-center gap-1.5">
              <input type="checkbox" className="size-3.5 accent-[var(--accent)]" checked={keys.includes(k)} onChange={(e) => toggle(k, e.target.checked)} />
              {c.label}
            </label>
          )
        })}
        {valid.length === 0 && <span className="text-faint">No host can run this model yet.</span>}
      </div>
      <div className="text-[11.5px] text-faint">
        {cloud
          ? 'This model runs at OpenRouter, so the run goes there only. Every task sends its messages and tool results to OpenRouter.'
          : remote
            ? 'This model runs on vast.ai, so the run goes to rentals only. A run has one model; a model from this PC cannot join it.'
            : 'This model is on this PC, so the run goes here. A model on vast.ai runs on rentals only.'}
      </div>
      {cloud && <div className="text-[11.5px] text-warn tabular-nums">{batchCostHint(cloudState)}</div>}
      {remote && !(rentals ?? []).length && (
        <div className="flex items-center gap-2 text-[11.5px] text-muted">
          <Cloud size={13} /> No rented instance yet.
          <Button size="sm" variant="ghost" onClick={() => setPage('vast')}>
            Open the vast.ai page
          </Button>
        </div>
      )}
      {whys.length > 0 && (
        <ul className="space-y-0.5 text-[11.5px] text-muted">
          {whys.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      )}
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        <Tooltip content={`Tasks running side by side on each host. At most ${most} for ${hosts.length || 1} host${hosts.length === 1 ? '' : 's'}.`}>
          <span className="flex items-center gap-1.5">
            Tasks at once on each
            <NumberInput className="w-14" value={target.sessionsPerHost} min={1} max={most} onChange={(v) => setSessions(Math.min(most, Math.max(1, Math.round(v ?? 1))))} />
          </span>
        </Tooltip>
        {!cloud && (
        <Tooltip
          content={`The model is loaded with this context for each task at once, so it uses more memory the more tasks run. ${
            known
              ? `Default: the ${formatTokens(known.total)} saved in this model's ${known.from === 're' ? 'Reverse engineering' : 'default'} load settings${whole ? '' : ', shared out over the tasks at once'}.`
              : `Default ${formatTokens(CONTEXT_PER_SESSION_PARALLEL)} when more than one runs or a rental is used.`
          }`}
        >
          <span className="flex items-center gap-1.5">
            Context per session
            <NumberInput
              className="w-20"
              value={target.contextPerSession}
              placeholder="Model's"
              min={1024}
              step={1024}
              onChange={(v) => setCtx(v === null ? null : Math.max(1024, Math.round(v)))}
            />
            tokens
          </span>
        </Tooltip>
        )}
        {hasRental && (
          <Tooltip content="After the run ends, the rentals it used are stopped (with the usual countdown and a Keep running button). Their disks stay and are billed.">
            <label className="flex items-center gap-1.5">
              <Switch checked={target.stopRentalsAfter} onCheckedChange={setStopAfter} /> Stop the rentals when the run ends
            </label>
          </Tooltip>
        )}
      </div>
      {/* REA runs on this PC for every task, also when the model is on a rental. */}
      <div className="text-[11.5px] text-faint tabular-nums">{ramHint(target.sessionsPerHost * Math.max(1, hosts.length) * models)}</div>
      {ctxWarning && <div className="text-[11.5px] text-warn">{ctxWarning}</div>}
      {problems.length > 0 && (
        <ul className="space-y-0.5 text-[11.5px] text-warn">
          {problems.map((p) => (
            <li key={p}>{p}</li>
          ))}
        </ul>
      )}
    </div>
  )

  return { target, problems, choices, view }
}
