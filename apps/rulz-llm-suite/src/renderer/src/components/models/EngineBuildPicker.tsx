// A llama.cpp build per model (0.73.0): which llama-server a model loads with. Empty = the app's engine (Settings).
import { FolderSearch } from 'lucide-react'
import { useEffect, useState } from 'react'
import { toast } from 'sonner'
import type { EngineBuildChoice } from '@shared/types'
import { errorMessage, invoke } from '../../lib/api'
import { choiceLabel, shortVersion } from '../../lib/engineBuilds'
import { Field, IconButton, Select } from '../ui'

export function EngineBuildPicker({ value, onChange }: { value: string; onChange: (dir: string) => void }) {
  const [choices, setChoices] = useState<EngineBuildChoice[] | null>(null)
  useEffect(() => {
    let live = true
    invoke('engine:builds').then(
      (c) => live && setChoices(c),
      () => live && setChoices([])
    )
    return () => {
      live = false
    }
  }, [])
  const listed = choices ?? []
  const current = value.trim()
  // A pinned folder that is not among the known builds (picked by hand) is still shown.
  const options = current && !listed.some((c) => c.dir.toLowerCase() === current.toLowerCase()) ? [...listed, { dir: current, source: 'updater' as const, ok: true, version: undefined }] : listed
  const chosen = options.find((c) => c.dir.toLowerCase() === current.toLowerCase())
  const browse = async (): Promise<void> => {
    const dir = await invoke('dialog:pickFolder', { title: 'Choose the folder with llama-server.exe' })
    if (!dir) return
    try {
      const info = await invoke('engine:probeDir', dir)
      if (!info.ok) {
        toast.error(info.error ?? 'llama-server did not start from that folder.')
        return
      }
      setChoices((c) => [...(c ?? []).filter((x) => x.dir.toLowerCase() !== dir.toLowerCase()), { dir, source: 'updater', ok: true, version: info.version }])
      onChange(dir)
    } catch (e) {
      toast.error(errorMessage(e))
    }
  }
  return (
    <Field
      label="llama.cpp build"
      hint={
        current
          ? `This model loads with ${chosen?.version ? shortVersion(chosen.version) : 'the build'} in ${current}, whatever build the app uses. An engine update leaves it alone.`
          : 'Loads with the build set in Settings. Pin one here to keep a model on a build that works for it.'
      }
    >
      <div className="flex gap-1.5">
        <Select value={chosen ? chosen.dir : current} onChange={(e) => onChange(e.target.value)} aria-label="llama.cpp build">
          {choices === null && <option value={current}>Reading the builds…</option>}
          {options.map((c) => (
            <option key={c.dir || 'app'} value={c.dir} disabled={!c.ok && c.dir !== current}>
              {choiceLabel(c)}
            </option>
          ))}
        </Select>
        <IconButton label="Another folder…" onClick={() => void browse()}>
          <FolderSearch size={15} />
        </IconButton>
      </div>
    </Field>
  )
}
