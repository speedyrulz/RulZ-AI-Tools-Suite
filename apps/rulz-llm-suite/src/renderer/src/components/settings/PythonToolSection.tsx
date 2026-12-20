import { useState } from 'react'
import { PYTHON_TIMEOUT_MAX, PYTHON_TIMEOUT_MIN, type PythonToolSettings } from '@shared/python'
import { useApp } from '../../stores/app'
import { Field, Input, Switch } from '../ui'

/** Settings for the built-in run_python tool (0.78.0). */
export function PythonToolSection() {
  const settings = useApp((s) => s.settings)
  const update = useApp((s) => s.updateSettings)
  const [limit, setLimit] = useState<string | null>(null)
  if (!settings) return null
  const python = settings.python
  const set = (patch: Partial<PythonToolSettings>): void => void update({ python: { ...python, ...patch } })
  const commitLimit = (): void => {
    if (limit === null) return
    const n = Math.round(Number(limit))
    if (Number.isFinite(n)) set({ timeoutSeconds: Math.min(PYTHON_TIMEOUT_MAX, Math.max(PYTHON_TIMEOUT_MIN, n)) })
    setLimit(null)
  }
  return (
    <>
      <Field
        inline
        label="Let models run Python"
        hint="Adds run_python to the chat's tools (Let the model use tools must be on too). The code runs in a sandbox: standard library only, no files of this PC, no programs, no internet. Each call asks first unless you allowed the tool."
      >
        <Switch checked={python.enabled} onCheckedChange={(v) => set({ enabled: v })} />
      </Field>
      {python.enabled && (
        <Field label="Time limit (seconds)" hint={`A run that takes longer is stopped. ${PYTHON_TIMEOUT_MIN} to ${PYTHON_TIMEOUT_MAX}.`}>
          <Input
            type="number"
            min={PYTHON_TIMEOUT_MIN}
            max={PYTHON_TIMEOUT_MAX}
            value={limit ?? String(python.timeoutSeconds)}
            onChange={(e) => setLimit(e.target.value)}
            onBlur={commitLimit}
            onKeyDown={(e) => e.key === 'Enter' && commitLimit()}
          />
        </Field>
      )}
    </>
  )
}
