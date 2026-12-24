import type { DatasetFolder, DatasetPicture, DatasetPreview, DatasetResult } from '@shared/datasetExport'
import { Download, FolderOpen } from 'lucide-react'
import { useEffect, useState } from 'react'
import { createStore, useStore, type StoreApi } from 'zustand'
import { api } from '../../lib/api'
import { errorMessage, guard, notifyInfo } from '../../lib/notify'
import { Badge, Button, Dialog, Field, Input, Spinner, Switch } from '../ui'

/** How many captions the preview shows. */
const SHOWN = 5

export interface ExportState {
  ids: string[]
  removeWord: string
  keepText: boolean
  /** null while the first preview is read. */
  preview: DatasetPreview | null
  folder: DatasetFolder | null
  running: boolean
  result: DatasetResult | null
  error: string | null
  /** The dialog was closed: a run still under way reports by a note instead. */
  closed: boolean
  refresh: () => Promise<void>
  setRemoveWord: (word: string) => void
  setKeepText: (keep: boolean) => void
  chooseFolder: () => Promise<void>
  run: () => Promise<void>
}

const count = (n: number, noun = 'picture'): string => `${n} ${noun}${n === 1 ? '' : 's'}`

/** The state of one opening of the dialog; a new one each time, so nothing is left over from the last. */
export function createExportStore(ids: string[]): StoreApi<ExportState> {
  let asked = 0
  return createStore<ExportState>()((set, get) => ({
    ids: [...ids],
    removeWord: '',
    keepText: false,
    preview: null,
    folder: null,
    running: false,
    result: null,
    error: null,
    closed: false,
    async refresh() {
      const mine = ++asked
      try {
        const preview = await api().datasets.preview(get().ids, { removeWord: get().removeWord })
        // an answer for a word that has been typed over since is dropped
        if (mine === asked) set({ preview, error: null })
      } catch (e) {
        if (mine === asked) set({ preview: null, error: errorMessage(e) })
      }
    },
    setRemoveWord(removeWord) {
      set({ removeWord })
      void get().refresh()
    },
    setKeepText: (keepText) => set({ keepText }),
    async chooseFolder() {
      try {
        const folder = await api().datasets.chooseFolder()
        if (folder) set({ folder, error: null })
      } catch (e) {
        set({ error: errorMessage(e) })
      }
    },
    async run() {
      const { running, folder, removeWord, keepText } = get()
      if (running || !folder) return
      set({ running: true, error: null })
      try {
        const result = await api().datasets.run({ ids: get().ids, removeWord, keepText })
        set({ running: false, result })
        if (get().closed) notifyInfo(`Exported ${count(result.written.length)}${result.failed.length ? `, ${result.failed.length} failed` : ''}.`)
      } catch (e) {
        set({ running: false, error: errorMessage(e) })
        if (get().closed) notifyInfo(`The export did not finish: ${errorMessage(e)}`)
      }
    }
  }))
}

function Thumb({ id }: { id: string }) {
  return <img src={api().library.mediaUrl(id, true)} alt="" className="size-10 shrink-0 rounded-md border border-border object-cover" />
}

const SKIP_TEXT: Record<DatasetPreview['skipped'][number]['reason'], [string, string]> = {
  clip: ['clip is left out', 'clips are left out'],
  grid: ['test grid is left out', 'test grids are left out'],
  missing: ['picture is left out because its file is gone', 'pictures are left out because their files are gone']
}

function Skipped({ skipped }: { skipped: DatasetPreview['skipped'] }) {
  return (
    <>
      {(['clip', 'grid', 'missing'] as const).map((reason) => {
        const n = skipped.filter((s) => s.reason === reason).length
        return n ? <p key={reason}>{`${n} ${SKIP_TEXT[reason][n === 1 ? 0 : 1]}.`}</p> : null
      })}
    </>
  )
}

function NoCaption({ pictures, why }: { pictures: DatasetPicture[]; why: string }) {
  if (pictures.length === 0) return null
  return (
    <div className="space-y-1.5">
      <p>{`${count(pictures.length)} without a caption: ${why}`}</p>
      <div className="flex flex-wrap gap-1.5">
        {pictures.slice(0, 20).map((p) => (
          <Thumb key={p.id} id={p.id} />
        ))}
        {pictures.length > 20 && <span className="self-center text-faint">and {pictures.length - 20} more</span>}
      </div>
    </div>
  )
}

function Preview({ preview }: { preview: DatasetPreview }) {
  const { pictures, skipped } = preview
  const captioned = pictures.filter((p) => p.caption !== null)
  const inpaint = captioned.filter((p) => p.inpaint).length
  const gone = captioned.filter((p) => p.sourceGone).length
  const keeps = pictures.filter((p) => p.keepsText).length
  return (
    <div className="space-y-3 text-[13px] text-body">
      <p className="font-medium text-text">{`${count(pictures.length)}, ${count(captioned.length, 'caption')}`}</p>
      {captioned.length > 0 && (
        <ul aria-label="First captions" className="space-y-2">
          {captioned.slice(0, SHOWN).map((p) => (
            <li key={p.id} className="flex items-start gap-2">
              <Thumb id={p.id} />
              <span className="line-clamp-2 min-w-0 flex-1 break-words">{p.caption}</span>
              {p.inpaint && <Badge tone="warn">Inpaint</Badge>}
              {p.sourceGone && <Badge tone="warn">Source gone</Badge>}
            </li>
          ))}
        </ul>
      )}
      <NoCaption pictures={pictures.filter((p) => p.noCaption === 'instruction')} why="the prompt is, or may be, an instruction and not a description." />
      <NoCaption pictures={pictures.filter((p) => p.noCaption === 'no-prompt')} why="there is no prompt, or nothing is left of it." />
      {inpaint > 0 && (
        <p className="text-warn-text">
          {`${count(inpaint, 'caption')} ${inpaint === 1 ? 'comes' : 'come'} from inpaint and may describe only the painted part. Check before you train.`}
        </p>
      )}
      {gone > 0 && (
        <p className="text-warn-text">
          {`${count(gone, 'caption')} ${gone === 1 ? 'belongs to a picture' : 'belong to pictures'} made from one that is no longer in the library, and may be an edit instruction. Check before you train.`}
        </p>
      )}
      <Skipped skipped={skipped} />
      {keeps > 0 && (
        <p>{`${count(keeps, 'JPEG or WebP picture')} ${keeps === 1 ? 'keeps its' : 'keep their'} embedded text, which may hold the prompt and model names.`}</p>
      )}
    </div>
  )
}

function Result({ result }: { result: DatasetResult }) {
  return (
    <div className="space-y-2 text-[13px] text-body" role="status">
      <p className="font-medium text-text">{`${count(result.written.length)} and ${count(result.captions, 'caption')} written.`}</p>
      <p className="font-mono text-xs break-all">{result.path}</p>
      {result.written.length > 0 && (
        <p>{result.written.length === 1 ? result.written[0] : `${result.written[0]} to ${result.written[result.written.length - 1]}`}</p>
      )}
      <Skipped skipped={result.skipped} />
      {result.failed.length > 0 && (
        <div className="space-y-1.5">
          <p className="text-danger-text">{`${count(result.failed.length)} could not be exported.`}</p>
          <ul className="space-y-1.5">
            {result.failed.map((f) => (
              <li key={f.id} className="flex items-center gap-2">
                <Thumb id={f.id} />
                <span>{f.error}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

export function ExportDatasetBody({ state }: { state: ExportState }) {
  const { preview, folder, result, error, running } = state
  const problem = error && (
    <p role="alert" className="text-[13px] text-danger-text">
      {error}
    </p>
  )
  if (result) return <Result result={result} />
  return (
    <div className="space-y-4">
      {preview ? (
        <Preview preview={preview} />
      ) : (
        !error && (
          <p className="flex items-center gap-2 text-[13px] text-muted">
            <Spinner />
            Reading the pictures
          </p>
        )
      )}
      <Field label="Word to remove from every caption" hint="For example a trigger word you typed in the prompt. The Trainer adds its own.">
        <Input
          aria-label="Word to remove from every caption"
          value={state.removeWord}
          maxLength={200}
          disabled={running}
          onChange={(e) => state.setRemoveWord(e.target.value)}
        />
      </Field>
      <div className="flex items-start gap-3">
        <Switch label="Keep the settings inside the PNG files" checked={state.keepText} disabled={running} onCheckedChange={state.setKeepText} />
        <div>
          <div className="text-[13px] font-medium">Keep the settings inside the PNG files</div>
          <div className="text-xs text-faint">Off leaves the prompt, model and LoRA names out of the copies. The pixels are the same.</div>
        </div>
      </div>
      <Field label="Folder">
        <div className="flex flex-wrap items-center gap-2">
          <Button size="sm" disabled={running} onClick={() => void state.chooseFolder()}>
            <FolderOpen size={14} />
            Choose folder
          </Button>
          <span className="min-w-0 font-mono text-xs break-all text-muted">{folder ? folder.path : 'No folder chosen yet'}</span>
        </div>
        {folder && <p className="text-xs text-faint">{`The first picture gets number ${String(folder.firstNumber).padStart(3, '0')}. Nothing in the folder is replaced.`}</p>}
      </Field>
      {problem}
    </div>
  )
}

export function ExportDatasetFooter({ state, onClose }: { state: ExportState; onClose: () => void }) {
  if (state.result) {
    return (
      <>
        <Button onClick={() => void guard(() => api().datasets.openFolder())}>
          <FolderOpen size={14} />
          Open folder
        </Button>
        <Button onClick={onClose}>Close</Button>
      </>
    )
  }
  return (
    <>
      {state.running && <span className="mr-auto self-center text-xs text-faint">Goes on when you close this window.</span>}
      <Button onClick={onClose}>{state.running ? 'Close' : 'Cancel'}</Button>
      <Button variant="primary" disabled={state.running || !state.folder || !state.preview?.pictures.length} onClick={() => void state.run()}>
        {state.running ? <Spinner size={14} /> : <Download size={14} />}
        {state.running ? 'Exporting' : 'Export'}
      </Button>
    </>
  )
}

function Opened({ store, onOpenChange }: { store: StoreApi<ExportState>; onOpenChange: (open: boolean) => void }) {
  const state = useStore(store)
  return (
    <Dialog
      open
      onOpenChange={onOpenChange}
      title="Export for training"
      footer={<ExportDatasetFooter state={state} onClose={() => onOpenChange(false)} />}
    >
      <ExportDatasetBody state={state} />
    </Dialog>
  )
}

export function ExportDatasetDialog({ ids, open, onOpenChange }: { ids: string[]; open: boolean; onOpenChange: (open: boolean) => void }) {
  const [store, setStore] = useState<StoreApi<ExportState> | null>(null)
  useEffect(() => {
    if (!open) return
    // the pictures selected when the dialog opened: a later change of the selection does not change the export
    const next = createExportStore(ids)
    setStore(next)
    void next.getState().refresh()
    return () => {
      next.setState({ closed: true })
      setStore(null)
    }
  }, [open])
  return open && store ? <Opened store={store} onOpenChange={onOpenChange} /> : null
}
