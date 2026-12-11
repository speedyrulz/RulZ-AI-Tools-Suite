import { FlaskConical, Loader2 } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { api } from '../../lib/api'
import { gpuOptions, onlineServerIds } from '../../lib/create'
import { errorMessage } from '../../lib/notify'
import {
  buildSpec,
  effectiveCard,
  estimateSeconds,
  formatEstimate,
  measuredSecondsPerPicture,
  needsConfirm,
  runBlocker,
  subjectFor,
  defaultTestName,
  type PreviewState,
  type SpecInput,
  type SpecResult
} from '../../lib/test-spec'
import { useCatalog } from '../../stores/catalog'
import { useJobs } from '../../stores/jobs'
import { useServers } from '../../stores/servers'
import { useTests } from '../../stores/tests'
import { Button, Card, ConfirmDialog, Field, Input, Select } from '../ui'

/** The spec the page's choices make, and its picture count from the main process (asked a moment after the last change). */
export function useTestSpec(): { input: SpecInput; result: SpecResult; preview: PreviewState; gpu: string; onlineCount: number } {
  const t = useTests()
  const recipes = useCatalog((s) => s.recipes)
  const loras = useCatalog((s) => s.loras)
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const gpu = effectiveCard(t.card, servers, statuses)
  const onlineCount = onlineServerIds(servers, statuses).length
  const prompts = t.promptSets.find((p) => p.id === t.promptSetId)?.prompts ?? []

  const input: SpecInput = {
    mode: t.mode,
    base: t.base,
    strength: { slot: t.strengthSlot, values: t.strengthValues },
    checkpoints: { slot: t.ckptSlot, files: t.ckptFiles, includeNone: t.ckptNone },
    xy: { x: t.x, y: t.y },
    prompts,
    seeds: t.seeds,
    gpu,
    name: t.name,
    loras,
    recipes
  }
  const result = buildSpec(input)
  const key = 'spec' in result ? JSON.stringify(result.spec) : null
  const [preview, setPreview] = useState<PreviewState>({ status: 'idle' })

  useEffect(() => {
    if (!key || !('spec' in result)) {
      setPreview({ status: 'idle' })
      return
    }
    const spec = result.spec
    let stale = false
    setPreview({ status: 'loading' })
    const timer = setTimeout(() => {
      api()
        .tests.preview(spec)
        .then((p) => {
          if (!stale) setPreview({ status: 'ok', ...p })
        })
        .catch((e: unknown) => {
          if (!stale) setPreview({ status: 'error', message: errorMessage(e) })
        })
    }, 350)
    return () => {
      stale = true
      clearTimeout(timer)
    }
    // The spec is compared by its text: a new object with the same content must not ask again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  return { input, result, preview, gpu, onlineCount }
}

function CountLine({ preview }: { preview: PreviewState }) {
  if (preview.status === 'idle') return <p className="text-[13px] text-muted">Choose what to test to see how many pictures it makes.</p>
  if (preview.status === 'loading') return <p className="text-[13px] text-muted">Counting the pictures</p>
  if (preview.status === 'error') return <p className="text-[13px] text-danger-text">{preview.message}</p>
  const showRows = preview.rows.length > 1 || preview.rows.some((r) => r !== '')
  return (
    <div className="space-y-1.5">
      <p className="text-[13px] font-medium tabular-nums" aria-live="polite">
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

/** Card, name, the count, and the Run button. */
export function RunPanel() {
  const t = useTests()
  const { input, result, preview, gpu, onlineCount } = useTestSpec()
  const servers = useServers((s) => s.servers)
  const statuses = useServers((s) => s.statuses)
  const jobs = useJobs((s) => s.jobs)
  const [confirm, setConfirm] = useState(false)
  const options = useMemo(() => gpuOptions(servers, statuses), [servers, statuses])
  const blocker = runBlocker({ result, preview, onlineServers: onlineCount, running: t.running })
  const cells = preview.status === 'ok' ? preview.cells : 0
  const parallel = gpu === 'both' ? Math.max(1, onlineCount) : 1
  const estimate = formatEstimate(estimateSeconds(cells, measuredSecondsPerPicture(jobs), parallel))
  const suggested = t.base ? defaultTestName(t.mode, subjectFor(input), new Date()) : ''

  const go = (): void => {
    if ('spec' in result) void t.run(result.spec)
  }

  return (
    <Card title="Run">
      <div className="space-y-4">
        <div className="grid gap-4 md:grid-cols-2">
          <Field label="Card" hint="Default: the RTX 50 card when it is online.">
            <Select aria-label="Card" value={gpu} onChange={(e) => t.setCard(e.target.value)}>
              {onlineCount === 0 ? (
                <option value="both">No server is online</option>
              ) : (
                options.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))
              )}
            </Select>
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
            Run test
          </Button>
          {blocker && <p className="text-xs text-muted">{blocker.endsWith('.') ? blocker : `${blocker}.`}</p>}
        </div>
      </div>
      <ConfirmDialog open={confirm} onOpenChange={setConfirm} title="Run a big test?" confirmLabel={`Run ${cells} pictures`} onConfirm={go}>
        <p>
          This test makes <strong className="tabular-nums">{cells}</strong> pictures. Estimated time: {estimate}.
        </p>
        <p className="mt-2 text-muted">They go to the Queue and run one after another on {gpu === 'both' ? 'every online card' : 'the chosen card'}. You can cancel the test any time.</p>
      </ConfirmDialog>
    </Card>
  )
}
