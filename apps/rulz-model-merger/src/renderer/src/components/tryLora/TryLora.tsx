import { AlertTriangle, FlaskConical } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { MergeSourceKind } from '@shared/merge'
import { cn } from '../../lib/format'
import {
  CHECKING_TEXT,
  CLIP_PART_TEXT,
  NOT_CONNECTED_TEXT,
  NO_BASE_TEXT,
  NO_LORA_FILE_TEXT,
  findListed,
  replaceSentence,
  tryLoraPrefill,
  tryLoraSource,
  type TryLoraEntry,
  type TryLoraSource
} from '../../lib/tryLora'
import { useApp } from '../../stores/app'
import { useMerge } from '../../stores/merge'
import { isComfyConnected, setUpLoraSweep } from '../../stores/tryLora'
import { ModelSelect } from '../merge/controls'
import { Button, Dialog, Field, Segmented } from '../ui'

/** Mounted only while open, so every opening starts from the job and the Merge page as they are then. */
function TryLoraDialog({ entry, lora, warning, onClose }: { entry: TryLoraEntry; lora: string; warning: TryLoraSource['warning']; onClose: () => void }) {
  const caps = useApp((s) => s.capabilities)
  const connected = useApp((s) => isComfyConnected(s.status))
  const [first] = useState(() => tryLoraPrefill(entry, useMerge.getState().recipe))
  const [kind, setKind] = useState<MergeSourceKind>(first.kind)
  const [base, setBase] = useState(first.base)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // False once the dialog is gone: a setup still reading the lists then does nothing.
  const open = useRef(true)
  useEffect(() => {
    open.current = true
    return () => {
      open.current = false
    }
  }, [])
  const list = (kind === 'checkpoint' ? caps?.checkpoints : caps?.diffusionModels) ?? []
  const reason = !connected ? NOT_CONNECTED_TEXT : !base ? NO_BASE_TEXT : busy ? CHECKING_TEXT : null

  const close = (): void => {
    open.current = false
    onClose()
  }
  const setUp = async (): Promise<void> => {
    setBusy(true)
    setError(null)
    const why = await setUpLoraSweep({ lora, kind, base }, () => open.current)
    if (!open.current) return
    setBusy(false)
    if (why) setError(why)
    else close()
  }
  return (
    <Dialog
      open
      onOpenChange={(o) => {
        // Escape in the model search closes its list, not the dialog.
        if (!o && document.activeElement?.getAttribute('role') !== 'combobox') close()
      }}
      title="Try this LoRA"
      footer={
        <>
          <Button onClick={close}>Cancel</Button>
          {/* aria-disabled, not disabled: the keyboard keeps its focus while the lists are read. The reason is written above. */}
          <Button
            variant="primary"
            aria-disabled={reason !== null || undefined}
            title={reason ?? undefined}
            className="aria-disabled:cursor-not-allowed aria-disabled:opacity-45 aria-disabled:hover:bg-accent aria-disabled:[box-shadow:none]"
            onClick={() => {
              if (reason === null) void setUp()
            }}
          >
            Set up sweep
          </Button>
        </>
      }
    >
      <div className="space-y-4">
        <code className="block rounded-md border border-border bg-panel-2 px-2 py-1 font-mono text-xs break-all select-text">{lora}</code>
        {warning && (
          <p className={cn('flex items-start gap-2 text-[13px] break-words', warning.tone === 'danger' ? 'text-danger-text' : 'text-warn-text')}>
            <AlertTriangle size={14} className="mt-0.5 shrink-0" />
            {warning.text}
          </p>
        )}
        <Field label="Type of file">
          <Segmented<MergeSourceKind>
            label="Type of file"
            value={kind}
            onChange={(k) => {
              if (k === kind) return
              setKind(k)
              setBase('')
              setError(null)
            }}
            options={[
              { value: 'diffusion', label: 'Diffusion model' },
              { value: 'checkpoint', label: 'Full checkpoint' }
            ]}
          />
        </Field>
        <Field label="Base model">
          <ModelSelect
            label="Base model"
            value={findListed(base, list) ?? base}
            options={list}
            placeholder="Choose a base model"
            onChange={(b) => {
              setBase(b)
              setError(null)
            }}
          />
        </Field>
        <p className="text-[13px] break-words">{replaceSentence(base, lora)}</p>
        <p className="text-[13px] text-muted">The sweep tries the LoRA at strength 0, 0.25, 0.5, 0.75 and 1. Nothing renders until you press Start sweep.</p>
        {kind === 'checkpoint' && entry.kind === 'loraMerge' && <p className="text-[13px] text-muted">{CLIP_PART_TEXT}</p>}
        {error && (
          <p role="alert" className="text-[13px] break-words text-danger-text">
            {error}
          </p>
        )}
        {reason && <p className="text-[13px] text-muted">{reason}</p>}
      </div>
    </Dialog>
  )
}

/** "Try this LoRA" on a finished LoRA merge or extract, on its job card and in History. */
export function TryLoraButton({ entry }: { entry: TryLoraEntry }) {
  const connected = useApp((s) => isComfyConnected(s.status))
  const [open, setOpen] = useState(false)
  const source = tryLoraSource(entry)
  if (!source) return null
  const reason = !source.loraName ? NO_LORA_FILE_TEXT : !connected ? NOT_CONNECTED_TEXT : null
  return (
    <div className="flex flex-wrap items-center gap-2">
      <Button size="sm" disabled={reason !== null} onClick={() => setOpen(true)}>
        <FlaskConical size={14} />
        Try this LoRA
      </Button>
      {reason && <span className="text-xs text-muted">{reason}</span>}
      {open && source.loraName && <TryLoraDialog entry={entry} lora={source.loraName} warning={source.warning} onClose={() => setOpen(false)} />}
    </div>
  )
}
