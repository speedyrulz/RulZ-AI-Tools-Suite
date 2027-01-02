import { CircleAlert, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import { isBasalt } from '@shared/basalt'
import type { PromptCacheStatus } from '@shared/types'
import { errorMessage, invoke } from '../../lib/api'
import { useApp } from '../../stores/app'
import { useModels } from '../../stores/models'
import { Button, Field, NumberInput, Switch } from '../ui'
import { ConfirmDialog } from '../writing/common'

const GB = 1024 ** 3

/** "3.4 GB in 5 files" */
export function usageLine(s: Pick<PromptCacheStatus, 'bytes' | 'files'> | null): string {
  if (!s) return 'Reading…'
  if (!s.files && !s.bytes) return 'No saved chats.'
  return `${(s.bytes / GB).toFixed(1)} GB in ${s.files} ${s.files === 1 ? 'file' : 'files'}`
}

/** Fast resume: the switch, the size limit, what is used now and Clear saved chats. */
export function FastResumeSection() {
  const cache = useApp((s) => s.settings?.promptCache)
  const enginePath = useApp((s) => s.engine?.exePath)
  const engineVersion = useApp((s) => s.engine?.version)
  const update = useApp((s) => s.updateSettings)
  // Files are written when a model goes, so the numbers are read again then.
  const loaded = useModels((s) => s.instances.length)
  const hasBasalt = useModels((s) => s.models.some(isBasalt))
  const [status, setStatus] = useState<PromptCacheStatus | null>(null)
  const [confirmClear, setConfirmClear] = useState(false)

  const refresh = (): Promise<void> => invoke('promptCache:status').then(setStatus, () => undefined)
  useEffect(() => void refresh(), [enginePath, engineVersion, loaded])

  if (!cache) return null

  // A lower limit deletes files, so the numbers are read after it is saved.
  const setLimit = (maxGB: number): Promise<void> => update({ promptCache: { ...cache, maxGB } }).then(refresh)

  const clear = async (): Promise<void> => {
    try {
      await invoke('promptCache:clear')
      toast.success('Saved chats cleared.')
    } catch (e) {
      toast.error(`Could not clear the saved chats: ${errorMessage(e)}`)
    }
    await refresh()
  }

  return (
    <>
      {cache.enabled && status?.engine === 'no' && (
        <div className="flex items-start gap-2 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-warn-text">
          <CircleAlert size={14} className="mt-px shrink-0" />
          This llama.cpp build is too old for fast resume. Update it to b13375 or newer under Engine, at the top of this page.
        </div>
      )}
      <Field
        inline
        label="Save long chats to disk"
        hint="Chats of 8,000 tokens or more are saved when a model on this PC is unloaded or the app closes. Unloading can then take longer, up to a minute. Chats with LoRA adapters are saved only at strength 1."
      >
        <Switch checked={cache.enabled} onCheckedChange={(v) => void update({ promptCache: { ...cache, enabled: v } })} />
      </Field>
      {hasBasalt && <p className="text-xs text-muted">This is for models that run on llama.cpp. Chats with a Basalt model are not saved.</p>}
      <p className="text-xs text-muted">
        The files hold the text of your chats, unencrypted. Prompts that other apps send through the API server are saved too. Deleting a chat or a Writing project also deletes every file that may hold its text. That can include the saved files of other chats that used the same model; those chats stay and are only processed again.
      </p>
      <Field inline label="Size limit (GB)" hint="The files used longest ago are deleted first. 10 GB of the drive are always left free.">
        <NumberInput value={cache.maxGB} min={1} max={10000} step={1} onChange={(v) => v !== null && void setLimit(v)} />
      </Field>
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="text-[13px] text-muted tabular-nums">{usageLine(status)}</div>
          {status && <div className="mt-1 font-mono text-xs break-all text-muted">{status.folder}</div>}
        </div>
        <Button className="shrink-0" disabled={!status || (!status.files && !status.bytes)} onClick={() => setConfirmClear(true)}>
          <Trash2 size={14} /> Clear saved chats
        </Button>
      </div>
      <ConfirmDialog
        open={confirmClear}
        onOpenChange={setConfirmClear}
        title="Clear saved chats?"
        body={
          <p>
            Every saved file is deleted from disk. Your chats stay; the next reply in each one processes the whole chat again. Chats in a model that is still loaded are saved again when it is unloaded.
          </p>
        }
        confirm="Clear saved chats"
        onConfirm={() => void clear()}
      />
    </>
  )
}
