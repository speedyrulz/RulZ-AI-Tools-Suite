import type { GpuChoice, Job, LoraInfo, PromptSet, RecipeSummary, TestSpec } from '@shared/types'
import { FlaskConical, Loader2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { api } from '../../lib/api'
import { cardView, onlineServerIds } from '../../lib/create'
import { likenessBlocker } from '../../lib/likeness'
import { isRentalId } from '../../lib/rental'
import { cn } from '../../lib/format'
import { errorMessage } from '../../lib/notify'
import {
  buildSpec,
  effectiveCard,
  estimateSeconds,
  formatEstimate,
  measuredSecondsPerPicture,
  needsConfirm,
  picturesToRender,
  runBlocker,
  subjectFor,
  promptsFor,
  dateStamp,
  defaultTestName,
  type AxisDraft,
  type PreviewState,
  type SpecInput,
  type SpecResult
} from '../../lib/test-spec'
import { useCatalog } from '../../stores/catalog'
import { useJobs } from '../../stores/jobs'
import { useLikeness } from '../../stores/likeness'
import { useRental } from '../../stores/rental'
import { useServers } from '../../stores/servers'
import { useTests } from '../../stores/tests'
import { RentalCardLine } from '../rental/CardLine'
import { Button, Card, ConfirmDialog, Field, Input, Select } from '../ui'

/** What the spec is built from; the same values (by identity) give the same spec, so it is built once. */
export interface SpecDeps {
  mode: SpecInput['mode']
  base: SpecInput['base']
  strengthSlot: number
  strengthValues: number[]
  ckptSlot: number
  ckptFiles: string[]
  ckptNone: boolean
  x: AxisDraft | null
  y: AxisDraft | null
  promptSets: PromptSet[]
  promptSetId: string
  /** The prompts of the test being set up again. */
  testPrompts?: string[] | null
  seeds: number[]
  gpu: GpuChoice
  name: string | null
  loras: LoraInfo[]
  recipes: RecipeSummary[]
  /** The default name carries the date, so a new day is a new spec. */
  day: string
}

let specCache: { deps: SpecDeps; value: { input: SpecInput; result: SpecResult } } | null = null

/** buildSpec, run again only when one of its real inputs changed (a job event or a server ping does not change any). */
export function buildSpecCached(deps: SpecDeps): { input: SpecInput; result: SpecResult } {
  const prev = specCache
  if (prev && (Object.keys(deps) as (keyof SpecDeps)[]).every((k) => Object.is(prev.deps[k], deps[k]))) return prev.value
  const input: SpecInput = {
    mode: deps.mode,
    base: deps.base,
    strength: { slot: deps.strengthSlot, values: deps.strengthValues },
    checkpoints: { slot: deps.ckptSlot, files: deps.ckptFiles, includeNone: deps.ckptNone },
    xy: { x: deps.x, y: deps.y },
    prompts: promptsFor(deps.promptSets, deps.promptSetId, deps.testPrompts),
    seeds: deps.seeds,
    gpu: deps.gpu,
    name: deps.name,
    loras: deps.loras,
    recipes: deps.recipes
  }
  const value = { input, result: buildSpec(input) }
  specCache = { deps, value }
  return value
}

const specKeys = new WeakMap<object, string>()

/** The spec as text, to tell whether it changed; made once per spec object. */
export function specKeyOf(result: SpecResult): string | null {
  if (!('spec' in result)) return null
  let key = specKeys.get(result)
  if (key === undefined) {
    key = JSON.stringify(result.spec)
    specKeys.set(result, key)
  }
  return key
}

let speedCache: { key: string; value: number | null } | null = null

/** measuredSecondsPerPicture, sorted again only when a job finished or was removed: other job events do not change it. */
export function measuredSpeedCached(jobs: Job[]): number | null {
  let n = 0
  let latest = 0
  let sum = 0
  let ends = 0
  for (const j of jobs) {
    if (j.state !== 'done' || j.startedAt === undefined || j.finishedAt === undefined) continue
    n++
    sum += j.finishedAt - j.startedAt
    ends += j.finishedAt
    if (j.finishedAt > latest) latest = j.finishedAt
  }
  // which jobs are the newest 30 depends on their finish times: their sum is in the key too
  const key = `${n}:${latest}:${sum}:${ends}`
  if (speedCache?.key === key) return speedCache.value
  const value = measuredSecondsPerPicture(jobs)
  speedCache = { key, value }
  return value
}

/** The count of a test, or of what an extension of `extendId` reuses and renders. */
export async function askPreview(spec: TestSpec, extendId: string | null): Promise<PreviewState> {
  if (!extendId) return { status: 'ok', ...(await api().tests.preview(spec)) }
  const { cells, cols, rows, reused, render, why, unknownDates } = await api().tests.previewExtend(extendId, spec)
  return { status: 'ok', cells, cols, rows, extend: { reused, render, why, unknownDates } }
}

/** The spec the page's choices make, and its picture count from the main process (asked a moment after the last change). */
export function useTestSpec(): { input: SpecInput; result: SpecResult; preview: PreviewState; extendId: string | null; gpu: string; onlineCount: number; hasTarget: boolean } {
  // one field at a time: grid drawing and test progress change the tests store often and must not redraw this panel
  const mode = useTests((s) => s.mode)
  const base = useTests((s) => s.base)
  const strengthSlot = useTests((s) => s.strengthSlot)
  const strengthValues = useTests((s) => s.strengthValues)
  const ckptSlot = useTests((s) => s.ckptSlot)
  const ckptFiles = useTests((s) => s.ckptFiles)
  const ckptNone = useTests((s) => s.ckptNone)
  const x = useTests((s) => s.x)
  const y = useTests((s) => s.y)
  const promptSets = useTests((s) => s.promptSets)
  const promptSetId = useTests((s) => s.promptSetId)
  const testPrompts = useTests((s) => s.testPrompts)
  const seeds = useTests((s) => s.seeds)
  const card = useTests((s) => s.card)
  const name = useTests((s) => s.name)
  const recipes = useCatalog((s) => s.recipes)
  const loras = useCatalog((s) => s.loras)
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const rental = useRental((s) => s.state?.rental ?? null)
  const gpu = effectiveCard(card, servers, statuses, rental)
  // the user's own cards: a rental is never counted in "Both" nor in the parallel count
  const onlineCount = onlineServerIds(servers, statuses).length
  const hasTarget = onlineCount > 0 || isRentalId(gpu)

  const { input, result } = buildSpecCached({
    mode, base, strengthSlot, strengthValues, ckptSlot, ckptFiles, ckptNone, x, y, promptSets, promptSetId, testPrompts, seeds, gpu, name, loras, recipes,
    day: dateStamp(new Date())
  })
  const key = specKeyOf(result)
  const extendId = useTests((s) => s.extending?.testId ?? null)
  // what is reused also depends on the old test's pictures and on the dates of the LoRA files
  const oldCells = useTests((s) => {
    const old = extendId && s.tests.find((t) => t.run.id === extendId)
    return old ? old.cells.map((c) => `${c.state} ${c.itemId ?? ''}`).join() : ''
  })
  const again = useTests((s) => s.previewAgain)
  const dates = extendId ? loras : null
  /** What the numbers on the page are for: an answer to another question is never shown. */
  const question = useMemo(() => (key ? { key, extendId, oldCells, again, dates } : null), [key, extendId, oldCells, again, dates])
  const [answer, setAnswer] = useState<{ question: object; preview: PreviewState } | null>(null)
  const preview: PreviewState = !question ? { status: 'idle' } : answer?.question === question ? answer.preview : { status: 'loading' }

  useEffect(() => {
    if (!question || !('spec' in result)) return
    const spec = result.spec
    let stale = false
    const timer = setTimeout(() => {
      askPreview(spec, question.extendId)
        .catch((e: unknown): PreviewState => ({ status: 'error', message: errorMessage(e) }))
        .then((p) => {
          if (!stale) setAnswer({ question, preview: p })
        })
    }, 350)
    return () => {
      stale = true
      clearTimeout(timer)
    }
    // The spec is compared by its text: a new object with the same content must not ask again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [question])

  return { input, result, preview, extendId, gpu, onlineCount, hasTarget }
}

const pictures = (n: number): string => `${n} ${n === 1 ? 'picture' : 'pictures'}`

export function CountLine({ preview }: { preview: PreviewState }) {
  if (preview.status === 'idle') return <p className="text-[13px] text-muted">Choose what to test to see how many pictures it makes.</p>
  if (preview.status === 'loading') return <p className="text-[13px] text-muted">Counting the pictures</p>
  if (preview.status === 'error') return <p className="text-[13px] text-danger-text">{preview.message}</p>
  const showRows = preview.rows.length > 1 || preview.rows.some((r) => r !== '')
  return (
    <div className="space-y-1.5">
      {preview.extend && <ReuseLines extend={preview.extend} />}
      <p className={cn('text-[13px] tabular-nums', !preview.extend && 'font-medium')} aria-live={preview.extend ? undefined : 'polite'}>
        {preview.cells} {preview.cells === 1 ? 'picture' : 'pictures'} ({preview.cols.length} {preview.cols.length === 1 ? 'column' : 'columns'} x {preview.rows.length}{' '}
        {preview.rows.length === 1 ? 'row' : 'rows'})
      </p>
      <p className="text-xs text-muted">
        <span className="text-faint">Columns: </span>
        {preview.cols.join(', ')}
      </p>
      {showRows && (
        <p className="text-xs text-muted">
          <span className="text-faint">Rows: </span>
          {preview.rows.map((r) => r || '(base)').join('; ')}
        </p>
      )}
    </div>
  )
}

/** What an extension reuses and renders, and why. */
function ReuseLines({ extend }: { extend: NonNullable<Extract<PreviewState, { status: 'ok' }>['extend']> }) {
  const { reused, render, why, unknownDates } = extend
  return (
    <>
      <p className="text-[13px] font-medium tabular-nums" aria-live="polite">
        {`Reuses ${pictures(reused)}, renders ${render}`}
      </p>
      {render > 0 && (
        <ul className="list-disc space-y-0.5 pl-4 text-xs text-muted tabular-nums">
          {why.map((w) => (
            <li key={w.reason}>{`${w.count} ${w.reason}`}</li>
          ))}
        </ul>
      )}
      {render === 0 && <p className="text-xs text-muted">Nothing is rendered: the new test is made from the finished pictures.</p>}
      {unknownDates > 0 && (
        <p className="text-xs text-warn-text">
          {`For ${pictures(unknownDates)} the date of a LoRA file is not known. If you replaced that file since, ${unknownDates === 1 ? 'this picture is' : 'these pictures are'} from the old one.`}
        </p>
      )}
    </>
  )
}

/** Card, name, the count, and the Run button. */
export function RunPanel() {
  // only what this panel shows: the tests list and the grid state change a lot and are not needed here
  const t = {
    running: useTests((s) => s.running),
    base: useTests((s) => s.base),
    mode: useTests((s) => s.mode),
    name: useTests((s) => s.name),
    setCard: useTests((s) => s.setCard),
    setName: useTests((s) => s.setName),
    run: useTests((s) => s.run),
    runExtended: useTests((s) => s.runExtended)
  }
  const { input, result, preview, extendId, gpu, onlineCount, hasTarget } = useTestSpec()
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const rental = useRental((s) => s.state?.rental ?? null)
  // a number: a job event that does not change the speed does not draw this panel again
  const secondsPerPicture = useJobs((s) => measuredSpeedCached(s.jobs))
  // scoring is asked for only when the switch is on and the scorer can run
  const scoring = useLikeness((s) => s.enabled && s.scorer?.state === 'ready')
  const person = useLikeness((s) => s.people.find((p) => p.id === s.personId) ?? null)
  const [confirm, setConfirm] = useState(false)
  const options = useMemo(() => cardView(servers, statuses, gpu, rental).options, [servers, statuses, gpu, rental])
  const blocker = runBlocker({ result, preview, onlineServers: hasTarget ? Math.max(1, onlineCount) : 0, running: t.running }) ?? likenessBlocker({ on: scoring, person })
  /** The pictures that go to the queue: reused ones cost nothing. */
  const cells = picturesToRender(preview)
  const extend = preview.status === 'ok' ? preview.extend : undefined
  const parallel = gpu === 'both' ? Math.max(1, onlineCount) : 1
  const estimate = formatEstimate(estimateSeconds(cells, secondsPerPicture, parallel))
  const suggested = t.base ? defaultTestName(t.mode, subjectFor(input), new Date()) : ''

  const go = (): void => {
    if (!('spec' in result)) return
    const personId = scoring && person ? person.id : undefined
    // the count goes along: the test is refused when it would render more than the page says
    if (extendId) void (extend && t.runExtended(extendId, result.spec, extend.render, personId))
    else void (personId ? t.run(result.spec, personId) : t.run(result.spec))
  }

  return (
    <Card title="Run">
      <div className="space-y-4">
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Card" hint="Default: the RTX 50 card when it is online.">
            <Select aria-label="Card" value={gpu} onChange={(e) => t.setCard(e.target.value)}>
              {options.map((o) => (
                <option key={o.value} value={o.value}>
                  {/* a rental can still be chosen when no own card is online */}
                  {o.value === 'both' && !hasTarget ? 'No server is online' : o.label}
                </option>
              ))}
            </Select>
            <RentalCardLine gpu={gpu} />
          </Field>
          <Field
            label="Test name"
            hint={t.name !== null ? undefined : 'Shown on the grid picture. Change it if you like.'}
          >
            <div className="flex gap-2">
              <Input aria-label="Test name" maxLength={80} placeholder={suggested} value={t.name ?? suggested} onChange={(e) => t.setName(e.target.value)} />
              {t.name !== null && (
                <Button size="sm" variant="ghost" onClick={() => t.setName(null)}>
                  Reset
                </Button>
              )}
            </div>
          </Field>
        </div>
        <CountLine preview={preview} />
        <div className="space-y-2">
          <Button variant="primary" size="lg" disabled={blocker !== null} onClick={() => (needsConfirm(cells) ? setConfirm(true) : go())}>
            {t.running ? <Loader2 size={16} className="animate-spin" /> : <FlaskConical size={16} />}
            {extend?.render === 0 ? 'Make the test' : 'Run test'}
          </Button>
          {blocker && <p className="text-xs text-muted">{blocker.endsWith('.') ? blocker : `${blocker}.`}</p>}
        </div>
      </div>
      <ConfirmDialog open={confirm} onOpenChange={setConfirm} title="Run a big test?" confirmLabel={`Run ${cells} pictures`} onConfirm={go}>
        <p>
          This test {extend ? 'renders' : 'makes'} <strong className="tabular-nums">{cells}</strong> {extend ? `new pictures and reuses ${extend.reused}` : 'pictures'}. Estimated time: {estimate}.
        </p>
        <p className="mt-2 text-muted">They go to the Queue and run one after another on {gpu === 'both' ? 'every online card' : 'the chosen card'}. You can cancel the test any time.</p>
      </ConfirmDialog>
    </Card>
  )
}
