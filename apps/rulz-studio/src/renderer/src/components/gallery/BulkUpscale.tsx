import type { WindowItem } from '@shared/ipc'
import type { GpuChoice } from '@shared/types'
import { AlertTriangle, Maximize2 } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../../lib/api'
import {
  BULK_UPSCALE_MAX,
  TOO_MANY_MESSAGE,
  carriesInstruction,
  oneAtATime,
  planBulkUpscale,
  sendBulkUpscale,
  type BulkPicture,
  type BulkPlan,
  type BulkResult,
  type ReadyPlan
} from '../../lib/bulkUpscale'
import {
  DEFAULT_UPSCALE_DENOISE,
  DEFAULT_UPSCALE_FACTOR,
  DENOISE_FALLBACK,
  UPSCALE_FACTORS,
  effectiveSecondPass,
  recipesForTab,
  secondPassChoices
} from '../../lib/edit'
import { notifyError, notifyInfo } from '../../lib/notify'
import { isRentalId } from '../../lib/rental'
import { useApp } from '../../stores/app'
import { currentCardView, fallbackCard, lostRental, rentalLost, useCardView } from '../../stores/cards'
import { useCatalog } from '../../stores/catalog'
import { RentalCardLine } from '../rental/CardLine'
import { Button, Chip, Dialog, Field, Segmented, Spinner, Switch } from '../ui'

interface Props {
  ids: string[]
  open: boolean
  onOpenChange: (open: boolean) => void
}

/** Mounted only while open, so every opening starts fresh. */
export function BulkUpscaleDialog({ ids, open, onOpenChange }: Props) {
  return open ? <BulkUpscale ids={ids} onOpenChange={onOpenChange} /> : null
}

interface Lists {
  /** The servers these were read from. */
  key: string
  files: Record<string, string[]>
  loras: string[]
}

const pictures = (n: number): string => `${n} ${n === 1 ? 'picture' : 'pictures'}`

export function resultLine(r: BulkResult): string {
  const failed = r.failed.length ? ` ${r.failed.length} failed.` : ''
  return `${pictures(r.sent)} added to the queue.${failed}`
}

/**
 * The files of the servers a job could go to; "Both" takes what any of them has. A list that could not be read is left
 * out, which skips nothing. A rented card gets the models it lacks when a job needs them, so its model lists say nothing.
 */
async function readLists(targets: string[], folders: string[]): Promise<Omit<Lists, 'key'>> {
  const union = async (read: (id: string) => Promise<string[]>): Promise<string[]> => {
    try {
      return [...new Set((await Promise.all(targets.map(read))).flat())]
    } catch {
      return []
    }
  }
  const files: Record<string, string[]> = {}
  await Promise.all(folders.map(async (f) => {
    files[f] = await union((id) => (isRentalId(id) ? Promise.resolve([]) : api().models.list(f, id)))
  }))
  return { files, loras: await union(async (id) => (await api().models.loras(id)).map((l) => l.file)) }
}

export function BulkList({ plans }: { plans: BulkPlan[] }) {
  return (
    <ul className="max-h-[32vh] space-y-2 overflow-y-auto rounded-lg border border-border p-2">
      {plans.map((p, i) => (
        <li key={p.id} className="flex items-center gap-3 text-[13px]">
          {p.item ? (
            <img src={api().library.mediaUrl(p.id, true)} alt={`Picture ${i + 1}`} className="size-10 shrink-0 rounded-md bg-media object-contain" />
          ) : (
            <span aria-hidden className="size-10 shrink-0 rounded-md bg-media" />
          )}
          {p.ok ? (
            <span className="min-w-0">
              <span className="block tabular-nums">
                {p.width} x {p.height}
              </span>
              <span className="block truncate text-xs text-muted">{p.label}</span>
            </span>
          ) : (
            <span className="flex min-w-0 items-start gap-1.5 text-xs text-warn-text">
              <AlertTriangle size={14} className="mt-px shrink-0" />
              <span className="min-w-0 break-words">Skipped. {p.reason}</span>
            </span>
          )}
        </li>
      ))}
    </ul>
  )
}

function BulkUpscale({ ids, onOpenChange }: Omit<Props, 'open'>) {
  const recipes = useCatalog((s) => s.recipes)
  // The selection is taken when the window opens.
  const [wanted] = useState(() => [...ids])
  const tooMany = wanted.length > BULK_UPSCALE_MAX
  const [loaded, setLoaded] = useState<BulkPicture[] | null>(null)
  const [lists, setLists] = useState<Lists | null>(null)
  const [factor, setFactor] = useState(DEFAULT_UPSCALE_FACTOR)
  const [detail, setDetail] = useState(true)
  const [denoise, setDenoise] = useState(DEFAULT_UPSCALE_DENOISE)
  // A rental costs money: the default card is never one.
  const [gpu, setGpu] = useState<GpuChoice>(fallbackCard)
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null)
  const [result, setResult] = useState<BulkResult | null>(null)
  const [once] = useState(oneAtATime)
  const sending = useRef(false)
  const mounted = useRef(true)

  useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
    }
  }, [])

  useEffect(() => {
    if (tooMany) return
    let live = true
    const get = (id: string): Promise<WindowItem | null> => api().library.get(id).catch((): WindowItem | null => null)
    const read = async (id: string): Promise<BulkPicture> => {
      const item = await get(id)
      return { id, item, instruction: !!item && (await carriesInstruction(item, useCatalog.getState().recipes, get)) }
    }
    void Promise.all(wanted.map(read)).then((all) => {
      if (live) setLoaded(all)
    })
    return () => {
      live = false
    }
  }, [wanted, tooMany])

  const view = useCardView(gpu)
  const targets = view.effective === 'both' ? view.online : [view.effective]
  const folders = [...new Set(recipesForTab(recipes, 'upscale', true).concat(recipesForTab(recipes, 'upscale', false)).flatMap((r) => r.modelSlots.map((s) => s.folder)))]
  const listKey = JSON.stringify([targets, folders])
  useEffect(() => {
    let live = true
    const [from, wantedFolders] = JSON.parse(listKey) as [string[], string[]]
    void readLists(from, wantedFolders).then((read) => {
      if (live) setLists({ key: listKey, ...read })
    })
    return () => {
      live = false
    }
  }, [listKey])

  const choices = secondPassChoices(recipes)
  const secondPass = effectiveSecondPass(recipes, detail)
  const plans = useMemo(
    () => (loaded && lists?.key === listKey ? planBulkUpscale(loaded, { recipes, files: lists.files, loras: lists.loras, factor, secondPass, denoise }) : null),
    [loaded, lists, listKey, recipes, factor, secondPass, denoise]
  )
  const ready = plans?.filter((p): p is ReadyPlan => p.ok) ?? []
  const busy = progress !== null

  const send = (): void => {
    void once(async () => {
      if (result || ready.length === 0) return
      if (lostRental(gpu, currentCardView(gpu))) {
        rentalLost(setGpu)
        return
      }
      const card = currentCardView(gpu).effective
      sending.current = true
      setProgress({ done: 0, total: ready.length })
      try {
        const res = await sendBulkUpscale(ready, { factor, gpu: card }, {
          fromItem: (id) => api().inputs.fromItem(id),
          submit: (req) => api().queue.submit(req),
          stop: () => (lostRental(card, currentCardView(card)) ? 'Your rental does not run any more, so this picture was not sent.' : null),
          progress: (done) => setProgress({ done, total: ready.length })
        })
        // The window can be taken away from outside (the page changed): the result must still be told.
        if (mounted.current) setResult(res)
        else if (res.failed.length) notifyError(new Error(`${resultLine(res)} ${res.failed[0].reason}`))
        else notifyInfo(resultLine(res))
      } catch (e) {
        notifyError(e)
      } finally {
        sending.current = false
        if (mounted.current) setProgress(null)
      }
    })
  }

  const close = (open: boolean): void => {
    // Stays open while sending, so the result is seen here.
    if (!open && sending.current) return
    onOpenChange(open)
  }

  const skipped = (plans?.length ?? 0) - ready.length
  const numberOf = (id: string): number => wanted.indexOf(id) + 1

  return (
    <Dialog
      open
      onOpenChange={close}
      title="Upscale pictures"
      footer={
        result ? (
          <>
            <Button onClick={() => close(false)}>Close</Button>
            <Button
              variant="primary"
              onClick={() => {
                useApp.getState().setPage('queue')
                close(false)
              }}
            >
              Go to the Queue
            </Button>
          </>
        ) : (
          <>
            <Button disabled={busy} onClick={() => close(false)}>
              Cancel
            </Button>
            <Button variant="primary" disabled={busy || tooMany || ready.length === 0 || !view.hasTarget} onClick={send}>
              {busy ? <Spinner /> : <Maximize2 size={16} />}
              Upscale {pictures(ready.length)}
            </Button>
          </>
        )
      }
    >
      {result ? (
        <div role="status" className="space-y-2 text-[13px]">
          <p>{resultLine(result)}</p>
          {result.failed.length > 0 && (
            <ul className="space-y-1 text-xs text-danger-text">
              {result.failed.map((f) => (
                <li key={f.id}>
                  Picture {numberOf(f.id)}: {f.reason}
                </li>
              ))}
            </ul>
          )}
        </div>
      ) : tooMany ? (
        <p className="text-[13px] text-warn-text">{TOO_MANY_MESSAGE(wanted.length)}</p>
      ) : (
        <div className="space-y-4">
          <fieldset disabled={busy} className="m-0 min-w-0 space-y-4 border-0 p-0">
            <Field label="Make them">
              <div role="group" aria-label="Upscale factor" className="flex flex-wrap gap-2">
                {UPSCALE_FACTORS.map((f) => (
                  <Chip key={f} active={f === factor} onClick={() => setFactor(f)}>
                    {f}x
                  </Chip>
                ))}
              </div>
            </Field>
            <label className="flex items-center justify-between gap-3 text-[13px]">
              <span>Detail pass with each picture&apos;s model</span>
              <Switch label="Detail pass with each picture's model" checked={secondPass} disabled={!(choices.on && choices.off)} onCheckedChange={setDetail} />
            </label>
            {secondPass ? (
              <Field label="Denoise" hint="Low keeps more of the picture, high redraws more.">
                <div className="flex items-center gap-3">
                  <input
                    type="range"
                    aria-label="Denoise"
                    className="min-w-0 flex-1"
                    min={DENOISE_FALLBACK.min}
                    max={DENOISE_FALLBACK.max}
                    step={DENOISE_FALLBACK.step}
                    value={denoise}
                    onChange={(e) => setDenoise(Number(e.target.value))}
                  />
                  <span className="w-14 text-right text-[13px] tabular-nums">{denoise.toFixed(2)}</span>
                </div>
              </Field>
            ) : (
              <p className="text-xs text-faint">Only the upscale model scales the pictures; nothing is redrawn.</p>
            )}
            <Field label="Card">
              <Segmented label="Card" stack={view.options.length > 3} value={view.effective} options={view.options} onChange={setGpu} />
              <RentalCardLine gpu={view.effective} />
            </Field>
          </fieldset>
          {plans ? (
            <>
              <p className="text-[13px] text-muted tabular-nums">
                {pictures(ready.length)} to upscale, {skipped} skipped
              </p>
              <BulkList plans={plans} />
            </>
          ) : (
            <p className="text-[13px] text-muted">Reading the pictures and models</p>
          )}
          {!view.hasTarget && (
            <p className="flex items-center gap-1.5 text-xs text-danger-text">
              <AlertTriangle size={14} />
              No server is running. Start one with RulZ ComfyUI Launcher.
            </p>
          )}
          {progress && (
            <p role="status" className="text-xs text-muted tabular-nums">
              Sending {progress.done} of {progress.total}. This window stays open until all are sent.
            </p>
          )}
        </div>
      )}
    </Dialog>
  )
}
