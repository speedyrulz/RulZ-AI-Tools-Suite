import { AlertTriangle, ChevronDown, ChevronRight, Info, Loader2, OctagonAlert } from 'lucide-react'
import { useEffect, useState } from 'react'
import type { GridTwoGpuCheck } from '@shared/grid'
import { twoGpuKeyOfForm } from '../../lib/grid'
import { measureJobIsActive } from '../../lib/quantMeasure'
import { verifyJobIsActive } from '../../lib/quantVerify'
import {
  TWO_GPUS_HELP,
  TWO_GPUS_LIFETIME,
  TWO_GPUS_NEEDS,
  TWO_GPUS_TIME,
  TWO_GPUS_TITLE,
  TWO_REFERENCES_HINT,
  TWO_REFERENCES_LABEL,
  cardText,
  isTicked,
  memoryText,
  splitText
} from '../../lib/twoGpu'
import { useApp } from '../../stores/app'
import { useGrid } from '../../stores/grid'
import { useMerge } from '../../stores/merge'
import { useMeasure } from '../../stores/quantMeasure'
import { useVerify } from '../../stores/quantVerify'
import { LogWell } from '../server/LogWell'
import { Card, CancelButton, Checkbox, Field, Switch } from '../ui'

const SELECT_CLASS =
  'h-9 w-full rounded-lg border border-border bg-panel px-3 text-[13px] focus:border-accent disabled:cursor-not-allowed disabled:opacity-45'

/** The check is asked again when the prompts, seeds, model files, mode or second card change (after a short wait), and when the
 *  server or its card changes, the second server comes or goes, or a Quantize run that may hold a card starts or ends. The
 *  newest answer wins. */
function useTwoGpuAutoCheck(nowKey: string): void {
  const serverKey = useApp((s) => JSON.stringify([s.status?.reachable ?? null, s.status?.own ?? null, s.status?.url ?? null, s.serverState?.status ?? null, s.settings?.ownServer?.device ?? null]))
  const phase = useGrid((s) => s.twoState?.phase ?? null)
  const measuring = useMeasure((s) => s.jobs.some((j) => measureJobIsActive(j.status)))
  const verifying = useVerify((s) => s.jobs.some((j) => verifyJobIsActive(j.status)))
  useEffect(() => {
    useGrid.getState().scheduleTwoCheck()
  }, [nowKey])
  useEffect(() => {
    useGrid.getState().scheduleTwoCheck(true)
  }, [serverKey, phase, measuring, verifying])
}

function IssueRows({ check }: { check: GridTwoGpuCheck }) {
  const ticks = useGrid((s) => s.twoTicks)
  const toggle = useGrid((s) => s.toggleTwoTick)
  const confirms = check.issues.filter((i) => i.level === 'confirm')
  const infos = check.issues.filter((i) => i.level === 'info')
  return (
    <>
      {confirms.length > 0 && (
        <div className="space-y-2.5 rounded-lg border border-warn/30 bg-warn/10 p-3">
          {confirms.map((i) => (
            <div key={`${i.code}|${i.message}`} className="space-y-1.5">
              <p className="flex items-start gap-2 text-[13px] text-warn-text">
                <AlertTriangle size={16} className="mt-px shrink-0" />
                <span>{i.message}</span>
              </p>
              <div className="pl-6">
                <Checkbox checked={isTicked(ticks, check, i)} onChange={(on) => toggle(i.code, on, i.message)}>
                  I understand
                </Checkbox>
              </div>
            </div>
          ))}
        </div>
      )}
      {infos.map((i) => (
        <p key={i.code} className="flex items-start gap-2 text-xs text-muted">
          <Info size={14} className="mt-px shrink-0" />
          <span>{i.message}</span>
        </p>
      ))}
    </>
  )
}

/** "Use both cards": off by default and remembered. When on it names both cards, says which prompts or seeds go where, and
 *  holds the ticks Start needs. When it is not possible it says why and Start stays off. */
export function TwoGpuCard() {
  const recipe = useMerge((s) => s.recipe)
  const nowKey = useGrid((s) => twoGpuKeyOfForm(s, recipe))
  useTwoGpuAutoCheck(nowKey)
  const on = useGrid((s) => s.twoGpus)
  const check = useGrid((s) => s.twoCheck)
  const checkedKey = useGrid((s) => s.twoCheckedKey)
  const error = useGrid((s) => s.twoCheckError)
  const refs = useGrid((s) => s.twoReferences)
  const rowKind = useGrid((s) => s.rowKind)
  const seeds = useGrid((s) => s.seeds)
  const modelFile = useGrid((s) => s.axisKey === 'modelFile')
  const setOn = useGrid((s) => s.setTwoGpus)
  const setRefs = useGrid((s) => s.setTwoReferences)
  const setSecond = useGrid((s) => s.setTwoSecond)

  const current = checkedKey === nowKey
  const known = current && !error && check !== null
  const impossible = known && !check.possible
  const failed = current && !!error
  const waiting = !current

  return (
    <Card
      title={TWO_GPUS_TITLE}
      description={TWO_GPUS_HELP}
      actions={<Switch label={TWO_GPUS_TITLE} checked={on} onCheckedChange={setOn} disabled={!on && (impossible || failed)} />}
    >
      <div className="space-y-3">
        {waiting && (
          <p className="flex items-center gap-1.5 text-[13px] text-muted" aria-live="polite">
            <Loader2 size={14} className="animate-spin" />
            Checking the two cards.
          </p>
        )}
        {failed && (
          <p className="flex items-start gap-1.5 text-[13px] text-danger-text" role="alert">
            <OctagonAlert size={16} className="mt-px shrink-0" />
            The two cards could not be checked: {error}
          </p>
        )}
        {impossible && (
          <p className={on ? 'flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] text-danger-text' : 'flex items-start gap-1.5 text-[13px] text-muted'} role={on ? 'alert' : undefined}>
            {on ? <OctagonAlert size={16} className="mt-px shrink-0" /> : <Info size={14} className="mt-px shrink-0" />}
            <span>{check.reason ?? 'This sweep cannot use both cards.'}</span>
          </p>
        )}
        {/* Also when the chosen card cannot be used now: another one may be free. */}
        {known && check.second && check.choices.length > 1 && (
          <Field label="Second card">
            <select aria-label="Second card" className={SELECT_CLASS} value={check.second.index} onChange={(e) => setSecond(Number(e.target.value))}>
              {check.choices.map((c) => (
                <option key={c.index} value={c.index}>
                  {cardText(c)}
                </option>
              ))}
            </select>
          </Field>
        )}
        {known && check.possible && check.first && check.second && (
          <>
            {!on ? (
              <p className="text-[13px] text-muted">
                Ready: {cardText(check.first)} and {cardText(check.second)}. Turn it on to share the prompts or seeds between them.
              </p>
            ) : (
              <>
                <p className="text-[13px]">
                  The own server stays on {cardText(check.first)}. The second server runs on {cardText(check.second)}.
                </p>
                {splitText(check, rowKind, seeds) && <p className="text-[13px]">{splitText(check, rowKind, seeds)}</p>}
                <p className="text-[13px] text-muted">Each prompt or seed stays on one card, so the images of a row all come from the same card and comparing them is fair.</p>
                {memoryText(check.memory) && <p className="text-[13px] text-muted">{memoryText(check.memory)}</p>}
                <IssueRows check={check} />
                {!modelFile && (
                  <div className="space-y-1">
                    <Checkbox checked={refs} onChange={setRefs}>
                      {TWO_REFERENCES_LABEL}
                    </Checkbox>
                    <p className="pl-[26px] text-xs text-muted">{TWO_REFERENCES_HINT}</p>
                  </div>
                )}
                <p className="text-xs text-faint">
                  {TWO_GPUS_LIFETIME} {TWO_GPUS_TIME}
                </p>
              </>
            )}
          </>
        )}
        {(impossible || failed) && <p className="text-xs text-faint">{TWO_GPUS_NEEDS}</p>}
      </div>
    </Card>
  )
}

/** What the second server is doing for a sweep (checking, starting, stopping), with Cancel while a start can still be stopped;
 *  its error; and its log, folded away. The log stays after the server stopped (while the option is on): a sweep that failed
 *  sends the user there. Nothing is drawn before the second server has run. */
export function TwoGpuStatus() {
  const state = useGrid((s) => s.twoState)
  const server = useGrid((s) => s.server2State)
  const cancel = useGrid((s) => s.cancelTwoGpuStart)
  const hasLog = useGrid((s) => s.server2Seen && s.twoGpus)
  const [open, setOpen] = useState(false)
  const alive = !!server && server.status !== 'stopped'
  const error = server?.status === 'error' && server.error ? server.error : null
  if (!state && !alive && !error && !hasLog) return null
  const cancellable = state !== null && (state.phase === 'checking' || state.phase === 'starting')
  const Chevron = open ? ChevronDown : ChevronRight
  return (
    <div className="space-y-3 rounded-lg border border-border bg-panel-2 p-3" aria-live="polite">
      {state && (
        <div className="flex flex-wrap items-center gap-3">
          <p className="flex items-center gap-1.5 text-[13px]">
            <Loader2 size={14} className="animate-spin" />
            {state.message}
          </p>
          {cancellable && <CancelButton onCancel={cancel} />}
        </div>
      )}
      {error && (
        <p className="flex items-start gap-1.5 rounded-lg border border-danger-border bg-danger-bg px-3 py-2 text-[13px] break-words text-danger-text" role="alert">
          <OctagonAlert size={16} className="mt-px shrink-0" />
          <span>The second server: {error}</span>
        </p>
      )}
      {(alive || error || hasLog) && (
        <div>
          <button type="button" aria-expanded={open} onClick={() => setOpen(!open)} className="inline-flex items-center gap-1 text-[13px] text-muted hover:text-text">
            <Chevron size={14} className="shrink-0" />
            Log of the second server
          </button>
          {open && (
            <div className="mt-2">
              <LogWell source="server2" />
            </div>
          )}
        </div>
      )}
    </div>
  )
}
